"""Independent metric recount for the 90 frozen secondary cases.

This reads saved exact labels and probabilities; it neither reruns models nor
calls the experiment's metric functions. Raw partition and pair-moment checks
are covered by the primary audit and are intentionally not repeated here.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "research/PROTOCOL.json").read_text())
DATASETS = PROTOCOL["primary_datasets"]
REGIMES = PROTOCOL["secondary_regimes"]
SEEDS = PROTOCOL["secondary_mask_seeds"]


def recount(truth, prediction, classes):
    confusion = np.bincount(truth * classes + prediction,
                            minlength=classes*classes).reshape(classes, classes)
    diagonal = np.diag(confusion)
    truth_count = confusion.sum(1)
    predicted_count = confusion.sum(0)
    f1 = np.divide(2*diagonal, truth_count+predicted_count,
                   out=np.zeros(classes, float), where=truth_count+predicted_count>0)
    recall = np.divide(diagonal, truth_count, out=np.zeros(classes, float),
                       where=truth_count>0)
    return {"n": int(len(truth)), "correct": int(diagonal.sum()),
            "accuracy": float(diagonal.sum()/len(truth)),
            "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall[truth_count>0].mean())}


def main():
    cases, pending, problems = [], [], []
    for regime in REGIMES:
        for dataset in DATASETS:
            for seed in SEEDS:
                folder = ROOT/"results/frozen"/dataset/(regime+"_"+str(seed))
                summary_path = folder/"summary.json"
                identity = {"regime": regime, "dataset": dataset, "seed": seed}
                if not summary_path.exists():
                    pending.append({**identity, "reason": "summary_absent"})
                    continue
                try:
                    summary = json.loads(summary_path.read_text())
                except json.JSONDecodeError:
                    pending.append({**identity, "reason": "summary_write_in_progress"})
                    continue
                if summary.get("format_version") != 2:
                    pending.append({**identity, "reason": "not_format_version_2"})
                    continue
                bundle = np.load(folder/"predictions.npz", allow_pickle=False)
                truth = bundle["truth"].astype(np.int64)
                methods, correctness, discrepancies = {}, {}, []
                for method in summary["test_metrics"]:
                    probability = bundle[method]
                    key = "predicted__"+method
                    if key not in bundle.files:
                        problems.append({**identity, "method": method,
                                         "problem": "exact_predicted_classes_absent"})
                        continue
                    predicted = bundle[key].astype(np.int64)
                    argmax_mismatches = int((predicted != probability.argmax(1)).sum())
                    invalid_probability = bool(not np.isfinite(probability).all() or
                                               (probability < 0).any() or
                                               (probability > 1+1e-12).any())
                    row_sum_error = float(np.max(np.abs(probability.sum(1)-1)))
                    values = recount(truth, predicted, probability.shape[1])
                    values.update({"class_source": key,
                                   "probability_dtype": str(probability.dtype),
                                   "argmax_vs_exact_class_mismatches": argmax_mismatches,
                                   "invalid_probability": invalid_probability,
                                   "max_probability_row_sum_error": row_sum_error})
                    methods[method] = values
                    correctness[method] = (predicted == truth).astype(np.int8)
                    for metric in ["accuracy", "macro_f1", "balanced_accuracy"]:
                        reported = summary["test_metrics"][method][metric]
                        if abs(values[metric]-reported) > 1e-12:
                            discrepancies.append({"method": method, "metric": metric,
                                                  "recomputed": values[metric],
                                                  "reported": reported})
                    if argmax_mismatches or invalid_probability or row_sum_error > 1e-10:
                        problems.append({**identity, "method": method,
                                         "problem": "probability_or_class_consistency"})
                if discrepancies:
                    problems.append({**identity, "problem": "reported_metric_mismatch",
                                     "count": len(discrepancies)})
                pairs = {}
                if "crest" in correctness:
                    for method in correctness:
                        if method == "crest":
                            continue
                        difference = correctness["crest"]-correctness[method]
                        pairs[method] = {"mean_accuracy_difference": float(difference.mean()),
                                         "crest_only_correct": int((difference == 1).sum()),
                                         "comparator_only_correct": int((difference == -1).sum())}
                cases.append({**identity, "folder": str(folder.relative_to(ROOT)),
                              "n_test": len(truth), "methods": methods,
                              "crest_paired_comparisons": pairs,
                              "reported_metric_discrepancies": discrepancies})
    regimes = {}
    for regime in REGIMES:
        matching = [case for case in cases if case["regime"] == regime]
        datasets = {}
        for dataset in DATASETS:
            group = [case for case in matching if case["dataset"] == dataset]
            if not group:
                continue
            common = set.intersection(*(set(case["methods"]) for case in group))
            methods = {}
            for method in sorted(common):
                accuracy = [case["methods"][method]["accuracy"] for case in group]
                methods[method] = {
                    "mean_accuracy": float(np.mean(accuracy)),
                    "mask_seed_sample_sd": float(np.std(accuracy, ddof=1)) if len(group)>1 else None,
                    "mean_macro_f1": float(np.mean([case["methods"][method]["macro_f1"]
                                                   for case in group])),
                    "mean_balanced_accuracy": float(np.mean([
                        case["methods"][method]["balanced_accuracy"] for case in group]))}
            datasets[dataset] = {"completed_seeds": [case["seed"] for case in group],
                                 "methods": methods}
        macro = {}
        if datasets:
            common = set.intersection(*(set(row["methods"]) for row in datasets.values()))
            for method in sorted(common):
                differences = [row["methods"]["crest"]["mean_accuracy"]-
                               row["methods"][method]["mean_accuracy"]
                               for row in datasets.values()]
                macro[method] = {
                    "equal_dataset_weight_mean_accuracy": float(np.mean([
                        row["methods"][method]["mean_accuracy"] for row in datasets.values()])),
                    "equal_dataset_weight_mean_macro_f1": float(np.mean([
                        row["methods"][method]["mean_macro_f1"] for row in datasets.values()])),
                    "equal_dataset_weight_mean_balanced_accuracy": float(np.mean([
                        row["methods"][method]["mean_balanced_accuracy"] for row in datasets.values()])),
                    "crest_minus_method_pp": float(100*np.mean(differences)),
                    "crest_dataset_wins": int(sum(x>1e-12 for x in differences)),
                    "crest_dataset_ties": int(sum(abs(x)<=1e-12 for x in differences)),
                    "crest_dataset_losses": int(sum(x < -1e-12 for x in differences))}
        regimes[regime] = {"completed_cases": len(matching),
                           "expected_cases": len(DATASETS)*len(SEEDS),
                           "datasets": datasets, "macro": macro}
    expected = len(REGIMES)*len(DATASETS)*len(SEEDS)
    result = {"format_version": 1,
              "scope": "Independent confusion-matrix recount of saved exact predictions in v2 secondary cases.",
              "complete_secondary": len(cases) == expected,
              "expected_cases": expected, "completed_cases": len(cases),
              "pending": pending, "problems": problems,
              "aggregation": "Within each regime, average three mask seeds per dataset, then weight six datasets equally.",
              "statistical_scope": "Mask/scaler repeats retain fixed raw row partitions; block masking is outside the uniform-subset theorem.",
              "regimes": regimes, "cases": cases}
    (ROOT/"review/independent_secondary_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"complete_secondary": result["complete_secondary"],
                      "completed_cases": len(cases), "problems": problems,
                      "regime_accuracy_percent": {
                          regime: {method: 100*row["equal_dataset_weight_mean_accuracy"]
                                   for method,row in data["macro"].items()}
                          for regime,data in regimes.items()}}, indent=2))


if __name__ == "__main__":
    main()
