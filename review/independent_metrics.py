"""Independently recount outcomes from saved v2 predictions, without model reruns.

This module does not call the experiment's metric functions. It writes only
review artifacts and can be rerun as frozen v2 cases become available.
"""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "research/PROTOCOL.json").read_text())
DATASETS = PROTOCOL["primary_datasets"]
SEEDS = PROTOCOL["primary_mask_seeds"]


def recount(y, prediction, probabilities):
    c = probabilities.shape[1]
    confusion = np.bincount(y * c + prediction, minlength=c*c).reshape(c, c)
    true_counts = confusion.sum(axis=1)
    predicted_counts = confusion.sum(axis=0)
    correct = np.diag(confusion)
    f1 = np.divide(2*correct, true_counts+predicted_counts,
                   out=np.zeros(c, float), where=(true_counts+predicted_counts)>0)
    recall = np.divide(correct, true_counts, out=np.zeros(c, float), where=true_counts>0)
    chosen = probabilities[np.arange(len(y)), y].astype(np.float64)
    eps = np.finfo(np.float64).eps
    return {
        "n": int(len(y)),
        "correct": int(correct.sum()),
        "accuracy": float(correct.sum()/len(y)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[true_counts>0].mean()),
        "log_loss": float(-np.log(np.clip(chosen, eps, 1-eps)).mean()),
    }


def exact_classes(bundle, method):
    for key in ("predicted__"+method, "predicted_"+method, "pred_"+method):
        if key in bundle.files:
            return bundle[key].astype(np.int64), key
    return bundle[method].argmax(axis=1), "probability_argmax"


def feature_keys(array):
    return set(row.tobytes() for row in np.ascontiguousarray(array))


def check_numeric_pairs(case):
    """One compact direct-loop cross-check of optimized pairwise moments."""
    folder = ROOT / case["folder"]
    data = np.load(ROOT/"data"/(case["dataset"]+".npz"), allow_pickle=False)
    saved = np.load(folder/"split_and_masks.npz", allow_pickle=False)
    low, high = saved["scale_low"], saved["scale_high"]
    scale = np.maximum(high-low, 1e-6)
    train = np.clip((data["X"][saved["train_ids"]]-low)/scale, 0, 1).astype(float)
    test = np.clip((data["X"][saved["test_ids"]]-low)/scale, 0, 1).astype(float)
    train[~saved["mask_train"]] = np.nan
    test[~saved["mask_test"]] = np.nan
    # Fixed row subset, not selected by predictive outcome.
    a, b = test[:13], train[:17]
    sys.path.insert(0, str(ROOT/"code"))
    from retrieval import pair_stats
    mean, standard_error, count = pair_stats(a, b)
    errors = []
    max_mean_error = max_se_error = 0.
    for i in range(len(a)):
        for j in range(len(b)):
            common = np.isfinite(a[i]) & np.isfinite(b[j])
            s = int(common.sum())
            if int(count[i,j]) != s:
                errors.append([i,j,"overlap_count"])
            if s == 0:
                if not np.isinf(mean[i,j]) or standard_error[i,j] != 0:
                    errors.append([i,j,"zero_overlap"])
                continue
            z = (a[i,common]-b[j,common])**2
            expected_mean = float(z.mean())
            d = a.shape[1]
            variance = float(z.var(ddof=1)) if s>1 else d/(4*max(d-1,1))
            expected_se = float(np.sqrt((1-s/d)*variance/s))
            max_mean_error = max(max_mean_error, abs(float(mean[i,j])-expected_mean))
            max_se_error = max(max_se_error, abs(float(standard_error[i,j])-expected_se))
    return {"pairs": len(a)*len(b), "count_or_zero_overlap_errors": errors,
            "max_mean_absolute_error": max_mean_error,
            "max_standard_error_absolute_error": max_se_error,
            "passed": not errors and max_mean_error<2e-7 and max_se_error<2e-7}


def main():
    pending, cases, problems, datasets = [], [], [], {}
    arrays = {}
    for name in DATASETS:
        arrays[name] = np.load(ROOT/"data"/(name+".npz"), allow_pickle=False)
        for seed in SEEDS:
            folder = ROOT/"results/frozen"/name/("hetero_"+str(seed))
            summary_file = folder/"summary.json"
            if not summary_file.exists():
                pending.append({"dataset":name,"seed":seed,"reason":"summary_absent"})
                continue
            try:
                summary = json.loads(summary_file.read_text())
            except json.JSONDecodeError:
                pending.append({"dataset":name,"seed":seed,"reason":"summary_write_in_progress"})
                continue
            if summary.get("format_version") != 2:
                pending.append({"dataset":name,"seed":seed,"reason":"not_format_version_2"})
                continue
            bundle = np.load(folder/"predictions.npz", allow_pickle=False)
            masks = np.load(folder/"split_and_masks.npz", allow_pickle=False)
            y = bundle["truth"].astype(np.int64)
            ids = {key:masks[key] for key in ["train_ids","validation_ids","test_ids","scaler_ids"]}
            overlap_ids, overlap_features = {}, {}
            for left,right in itertools.combinations(ids,2):
                tag=left+"__"+right
                overlap_ids[tag] = int(len(set(ids[left]) & set(ids[right])))
                overlap_features[tag] = int(len(feature_keys(arrays[name]["X"][ids[left]]) &
                                               feature_keys(arrays[name]["X"][ids[right]])))
            if any(overlap_ids.values()) or any(overlap_features.values()):
                problems.append({"dataset":name,"seed":seed,"problem":"partition_overlap"})
            labels_match = bool(np.array_equal(y,arrays[name]["y"][ids["test_ids"]]))
            if not labels_match:
                problems.append({"dataset":name,"seed":seed,"problem":"saved_truth_mismatch"})
            split = arrays[name]["official_split"]
            official_ok = True
            if (split==2).any():
                official_ok = bool((split[ids["test_ids"]]==2).all() and
                    all((split[ids[k]]==0).all() for k in ["train_ids","validation_ids","scaler_ids"]))
            if not official_ok:
                problems.append({"dataset":name,"seed":seed,"problem":"official_split_violation"})
            nonempty=masks["mask_test"].any(axis=1)
            methods, correct_vectors, discrepancies = {}, {}, []
            for method in bundle.files:
                p=bundle[method]
                if p.ndim != 2 or p.shape[0] != len(y):
                    continue
                pred,class_source=exact_classes(bundle,method)
                argmax_mismatch=int((pred!=p.argmax(axis=1)).sum())
                invalid=bool(not np.isfinite(p).all() or (p<0).any() or (p>1+1e-12).any())
                normalization_error=float(np.max(np.abs(p.sum(axis=1)-1)))
                values=recount(y,pred,p)
                values["class_source"]=class_source
                values["probability_dtype"]=str(p.dtype)
                values["argmax_vs_exact_class_mismatches"]=argmax_mismatch
                values["probability_invalid"]=invalid
                values["max_row_sum_error"]=normalization_error
                values["nonempty_accuracy"]=float((pred[nonempty]==y[nonempty]).mean())
                values["empty_queries_correct"]=int((pred[~nonempty]==y[~nonempty]).sum())
                methods[method]=values
                correct_vectors[method]=(pred==y).astype(np.int8)
                for metric in ["accuracy","macro_f1","balanced_accuracy"]:
                    reported=summary["test_metrics"][method][metric]
                    delta=values[metric]-reported
                    if abs(delta)>1e-12:
                        discrepancies.append({"method":method,"metric":metric,"recomputed":values[metric],
                                              "reported":reported,"difference":delta})
                if argmax_mismatch or invalid or normalization_error>1e-10:
                    problems.append({"dataset":name,"seed":seed,"method":method,
                                     "problem":"probability_or_class_consistency"})
            pairs={}
            for method in methods:
                if method=="crest":continue
                difference=correct_vectors["crest"]-correct_vectors[method]
                pairs[method]={"mean_accuracy_difference":float(difference.mean()),
                    "crest_only_correct":int((difference==1).sum()),
                    "comparator_only_correct":int((difference==-1).sum()),
                    "equal_correctness":int((difference==0).sum()),
                    "nonempty_accuracy_difference":float(difference[nonempty].mean())}
            record={"dataset":name,"seed":seed,"folder":str(folder.relative_to(ROOT)),
                "n_test":len(y),"empty_queries":int((~nonempty).sum()),"methods":methods,
                "crest_paired_comparisons":pairs,"reported_metric_discrepancies":discrepancies,
                "id_overlap_counts":overlap_ids,"raw_feature_overlap_counts":overlap_features,
                "saved_truth_matches_raw_labels":labels_match,"official_split_preserved":official_ok,
                "prediction_file_sha256":hashlib.sha256((folder/"predictions.npz").read_bytes()).hexdigest()}
            if discrepancies:
                problems.append({"dataset":name,"seed":seed,"problem":"reported_metric_mismatch",
                                 "count":len(discrepancies)})
            cases.append(record)
    for name in DATASETS:
        group=[r for r in cases if r["dataset"]==name]
        if not group:continue
        common=set.intersection(*(set(r["methods"]) for r in group))
        per_method={}
        for method in sorted(common):
            scores=[r["methods"][method]["accuracy"] for r in group]
            per_method[method]={"mean_accuracy":float(np.mean(scores)),
                "mask_seed_sample_sd":float(np.std(scores,ddof=1)) if len(scores)>1 else None,
                "mean_macro_f1":float(np.mean([r["methods"][method]["macro_f1"] for r in group])),
                "mean_balanced_accuracy":float(np.mean([r["methods"][method]["balanced_accuracy"] for r in group])),
                "mean_nonempty_accuracy":float(np.mean([r["methods"][method]["nonempty_accuracy"] for r in group]))}
        datasets[name]={"completed_seeds":[r["seed"] for r in group],"methods":per_method}
    macro={}
    if datasets:
        common=set.intersection(*(set(r["methods"]) for r in datasets.values()))
        for method in sorted(common):
            values=[r["methods"][method]["mean_accuracy"] for r in datasets.values()]
            diffs=[r["methods"]["crest"]["mean_accuracy"]-r["methods"][method]["mean_accuracy"]
                   for r in datasets.values()]
            macro[method]={"equal_dataset_weight_mean_accuracy":float(np.mean(values)),
                "crest_minus_method_pp":float(100*np.mean(diffs)),
                "crest_dataset_wins":int(sum(d>1e-12 for d in diffs)),
                "crest_dataset_ties":int(sum(abs(d)<=1e-12 for d in diffs)),
                "crest_dataset_losses":int(sum(d < -1e-12 for d in diffs)),
                "equal_dataset_weight_nonempty_accuracy":float(np.mean([
                    r["methods"][method]["mean_nonempty_accuracy"] for r in datasets.values()]))}
    result={"format_version":1,"review_scope":"Recount predictions from study format_version=2 only",
        "complete_primary":len(cases)==len(DATASETS)*len(SEEDS),"expected_cases":len(DATASETS)*len(SEEDS),
        "completed_cases":len(cases),"pending":pending,"problems":problems,
        "aggregation":"Average mask-seed accuracies within each dataset, then weight datasets equally.",
        "statistical_scope":"Five seeds reuse fixed raw train/validation/test row identities and vary artificial masks and scaler-cell masks; these are not independent dataset splits.",
        "datasets":datasets,"macro":macro,"cases":cases,
        "direct_pair_moment_check":check_numeric_pairs(cases[0]) if cases else None}
    (ROOT/"review/independent_metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"completed_cases":len(cases),"complete_primary":result["complete_primary"],
                      "problems":problems,"macro":macro,"direct_pair_moment_check":result["direct_pair_moment_check"]},indent=2))


if __name__=="__main__":
    main()
