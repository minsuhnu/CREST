# Global CREST: theorem scope and memory-expansion experiment

## Full-dimensional target

Fix bounded, transformed complete vectors and let the coordinatewise squared discrepancy for candidate i be z_ij in [0,B]. The target is the fixed full-dimensional mean d_i = sum_j z_ij / d. Query and memory masks are independent of vector values and exchangeable across coordinates. Row-specific observation probabilities are allowed. The shared coordinate subset is then uniform conditional on its size s_i. Shared-query dependence between candidates does not invalidate a union bound.

For every candidate with s_i > 0, let a_i be its mean shared discrepancy and h_i = sqrt((d-s_i)/(d*s_i)). Bardenet and Maillard (2015), Corollary 2.5, implies the simultaneous conservative event |a_i-d_i| <= B sqrt(log(2N/delta)) h_i with probability at least 1-delta. This uses their finite-population factor rho <= 2(1-s_i/d). Set the radius to zero when s_i=d. Candidates with s_i=0 are ineligible, so the comparison is against the best eligible candidate; this distinction must appear in a nearest-selection claim.

Selecting the smallest a_i+r_i on this event yields d_selected <= d_best_eligible + 2*r_best_eligible. A coefficient tau tuned on validation data in a_i + tau sqrt(log(2N)) h_i is a regularizer informed by this shape. It is not automatically the stated 1-delta certificate. The probability is joint over MCAR query and memory masks, not conditional on the realized incomplete query mask. The theorem does not cover value-dependent missingness, and does not promise classification correctness.

The exact finite-population identity is Var(a_i | s_i) = ((d-s_i)/(d*s_i))*S_i^2, where S_i^2 uses denominator d-1. It explains the support shape. The empirical variance from very few shared coordinates can equal zero despite unreliable similarity, motivating the sample-variance ablation.

## Prespecified expansion experiment

1. Use the already fixed data split. Neither validation nor test rows may enter the memory.
2. Independently of labels and outcomes, draw one random ordering of training rows and partition it into a fixed high-coverage core and a candidate low-coverage addition pool. For example use 512 core rows and nested addition counts 0, 256, 512, 1024, 2048, and 4096 where available. Smaller datasets use the largest feasible preregistered prefix without resampling the core.
3. Generate and freeze a core mask at 90% observed probability, addition masks at 20% observed probability, and query masks at 70% observed probability. These are suggested design settings, not claimed real-world prevalence. Preserve each row's mask across all prefixes. Use all six datasets and all fixed seeds, or declare dataset eligibility by size before examining test curves.
4. Select every method's hyperparameters on validation once, aggregating a prespecified validation metric over all prefix sizes. Freeze them for the entire test sweep. If testing sqrt(log N) specifically, compare a fixed tuned tau multiplying sqrt(log(2N)) with a fixed tuned lambda without that factor; tune both on the same validation sweep and grid budget.
5. All methods see exactly the same row identities, labels, observed coordinates, query masks, and query cases at each memory size. Use the same k grid and the same vote rule for distance-based methods. Freeze feature scaling and FWPD global frequency weights/dmax using the same training information protocol before the test sweep. Clearly distinguish fixed preprocessing from recalculating preprocessing at each prefix.
6. Primary outcomes are test accuracy or macro-F1 change relative to that method's core-only value, mean true full-space distance of selected neighbors, fraction of selected neighbors originating from the low-coverage pool, and selected shared-coordinate count. True full features are evaluator-only and cannot enter selection or tuning.
7. Report paired seed-level differences and the complete curves. The sweep investigates whether mixed-quality expansion harms evidence selection; it does not establish that more training data generally harms learning. A normalized integration of the degradation curve can be a prespecified summary, but avoid selecting the worst point after examining the test curve.

The fixed-core expansion is a controlled mixture intervention. It is a mechanism experiment, not a representative deployment distribution or an assertion of natural missingness.
