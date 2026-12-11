"""Small independent checks of retrieval.py; writes diagnostics, never edits it.

Run with the project's scientific Python interpreter.  This is an audit, not a
benchmark and not an attempt to certify research novelty or empirical validity.
"""
from pathlib import Path
import hashlib
import importlib.util
import itertools
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "code" / "retrieval.py"
spec = importlib.util.spec_from_file_location("reviewed_retrieval", SOURCE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def direct_pair_stats(Q, T):
    """Coordinate loop, float64, no fourth-moment expansion."""
    d = T.shape[1]
    D = np.full((len(Q), len(T)), np.inf)
    E = np.zeros_like(D)
    S = np.zeros_like(D)
    for i, q in enumerate(Q):
        for j, t in enumerate(T):
            shared = np.isfinite(q) & np.isfinite(t)
            z = (q[shared].astype(float) - t[shared].astype(float)) ** 2
            s = len(z)
            S[i, j] = s
            if s:
                D[i, j] = z.mean()
                if s > 1:
                    E[i, j] = np.sqrt((1 - s / d) * z.var(ddof=1) / s)
                elif d > 1:
                    E[i, j] = .5
    return D, E, S


out = {"reviewed_source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
       "checks": {}}

# 1. Exhaustive sampling establishes exact finite-population identities.
z = np.array([0.0, .03, .12, .4, .7, .9, 1.0])
d = len(z)
rows = []
for s in range(2, d + 1):
    subs = np.array([z[list(k)] for k in itertools.combinations(range(d), s)])
    means = subs.mean(1)
    sample_vars = subs.var(axis=1, ddof=1)
    rows.append({"s": s,
                 "mean_error": float(abs(means.mean() - z.mean())),
                 "sample_variance_expectation_error": float(abs(sample_vars.mean() - z.var(ddof=1))),
                 "mean_variance_error": float(abs(means.var() - (1 - s/d)*z.var(ddof=1)/s))})
out["checks"]["finite_population_exhaustive"] = rows

# 2. Vectorized expressions versus independent direct coordinate operations.
rng = np.random.default_rng(6128)
Q = rng.uniform(size=(19, 16)).astype(np.float32)
T = rng.uniform(size=(23, 16)).astype(np.float32)
Q[rng.random(Q.shape) < .55] = np.nan
T[rng.random(T.shape) < .55] = np.nan
a = r.pair_stats(Q, T, batch=7)
b = direct_pair_stats(Q, T)
finite = np.isfinite(b[0])
out["checks"]["direct_coordinate_comparison"] = {
    "overlap_exact": bool(np.array_equal(a[2], b[2])),
    "infinite_distance_exact": bool(np.array_equal(np.isinf(a[0]), np.isinf(b[0]))),
    "max_distance_error": float(np.max(np.abs(a[0][finite] - b[0][finite]))),
    "max_se_error": float(np.max(np.abs(a[1] - b[1]))),
}

# 3. Full-observation reduction: zero penalty and ordinary squared distance / d.
Q = rng.uniform(size=(6, 9)).astype(np.float32)
T = rng.uniform(size=(8, 9)).astype(np.float32)
D, E, S = r.pair_stats(Q, T)
truth = ((Q[:, None].astype(float) - T[None].astype(float))**2).mean(2)
out["checks"]["complete_observation"] = {
    "max_distance_error": float(np.max(np.abs(D-truth))),
    "penalty_all_zero": bool(np.all(E == 0)),
    "all_s_equals_d": bool(np.all(S == 9)),
}

# 4. All-zero overlap must use the training prior, not arbitrary tied labels.
Q = np.array([[np.nan, 0.0]])
T = np.array([[0.0, np.nan], [0.5, np.nan], [1.0, np.nan]])
D, E, S = r.pair_stats(Q, T)
p, ix = r.probabilities(D+E, np.array([0, 0, 1]), k=3, classes=2)
out["checks"]["no_overlap_fallback"] = {
    "all_distance_infinite": bool(np.isinf(D).all()),
    "all_se_zero": bool(np.all(E == 0)),
    "probability": p.tolist(),
    "equals_training_prior": bool(np.allclose(p, [[2/3, 1/3]])),
}

# 5. s=1 fallback: d=2, population z=(0,1), true Var(mean)=1/4.
Q = np.array([[0.0, np.nan]])
T = np.array([[0.0, 1.0]])
D, E, S = r.pair_stats(Q, T)
out["checks"]["one_overlap_variance_bound"] = {
    "d": 2, "s": 1, "true_max_variance": .25,
    "implemented_se_squared": float(E[0,0]**2),
    "is_valid_worst_case_bound": bool(E[0,0]**2 >= .25-1e-8),
    "recommended_se": .5,
}

# 6. A variance-only term is not a distribution-free upper confidence bound.
z = np.array([0.0, 0.0, 1.0, 1.0])
samples = [z[list(k)] for k in itertools.combinations(range(4), 2)]
failures = sum(x.mean()+100*np.sqrt((1-.5)*x.var(ddof=1)/2)<z.mean() for x in samples)
out["checks"]["empirical_variance_is_not_coverage"] = {
    "population": z.tolist(), "s": 2, "lambda": 100,
    "undercoverage_probability": failures/len(samples),
    "reason": "sample (0,0) has zero variance, zero mean, but population mean .5",
}

# 7. A count penalty normalized by S.max changes for an unchanged pair when
# unrelated rows with more overlap are included.  This is an analytic audit of
# the source expression, not invocation of a separate implementation.
s = 4.0
out["checks"]["count_denominator_should_be_dimension"] = {
    "same_pair_overlap": s, "true_dimension": 16,
    "penalty_when_Smax_is_8": float(np.sqrt((1-s/8)/s)),
    "penalty_when_Smax_is_16": float(np.sqrt((1-s/16)/s)),
    "source_uses_Smax": "S/S.max()" in SOURCE.read_text(),
}

# 8. Cancellation stress, including identical and nearly identical vectors.
Q = rng.uniform(.8,1,size=(8,64)).astype(np.float32)
T = (Q + rng.normal(0,1e-4,Q.shape)).clip(0,1).astype(np.float32)
M = rng.random(Q.shape) < .25
Q[M] = np.nan
T[M] = np.nan
a = r.pair_stats(Q,T)
b = direct_pair_stats(Q,T)
out["checks"]["small_distance_cancellation"] = {
    "maximum_distance_error": float(np.max(np.abs(a[0]-b[0]))),
    "maximum_se_error": float(np.max(np.abs(a[1]-b[1]))),
    "diagonal_direct_mean": np.diag(b[0]).tolist(),
    "diagonal_implementation_mean": np.diag(a[0]).tolist(),
    "diagonal_direct_se": np.diag(b[1]).tolist(),
    "diagonal_implementation_se": np.diag(a[1]).tolist(),
}

target = Path(__file__).with_name("independent_check_results.json")
out["checks_passed"] = {
    "population_identities": all(max(v for k,v in row.items() if k != "s") < 1e-12 for row in rows),
    "pair_distance_direct": out["checks"]["direct_coordinate_comparison"]["max_distance_error"] < 1e-7,
    "pair_se_direct": out["checks"]["direct_coordinate_comparison"]["max_se_error"] < 1e-7,
    "complete_observation": out["checks"]["complete_observation"]["penalty_all_zero"],
    "prior_fallback": out["checks"]["no_overlap_fallback"]["equals_training_prior"],
    "s1_bound": out["checks"]["one_overlap_variance_bound"]["is_valid_worst_case_bound"],
    "variance_counterexample_confirmed": out["checks"]["empirical_variance_is_not_coverage"]["undercoverage_probability"] == 1/6,
    "count_normalizer_corrected": not out["checks"]["count_denominator_should_be_dimension"]["source_uses_Smax"],
    "small_distance_numerics": out["checks"]["small_distance_cancellation"]["maximum_se_error"] < 1e-7,
}
out["checks_passed"] = {k: bool(v) for k,v in out["checks_passed"].items()}
target.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
assert all(out["checks_passed"].values()), "Review diagnostics found a remaining implementation failure"
