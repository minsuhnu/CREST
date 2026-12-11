---
title: CREST for Reliable Retrieval from Incomplete Memories
author: Yongchen Wang and Xicheng Zeng
---

::: {custom-style="Abstract"}
**Abstract.** Retrieval makes stored examples an active component of modern tabular prediction. When feature availability varies across examples, however, a small observed distance can reflect insufficient evidence. Enlarging such a memory can intensify the selection of accidentally close neighbors. We introduce Coverage-Regularized Evidence Selection for Tabular learning, CREST, which adjusts partial distances using the finite-population uncertainty associated with their shared coordinates. The rule requires one scalar coefficient, preserves ordinary retrieval under complete observation, and admits a simultaneous nearest-selection bound under a conservative calibration. A frozen evaluation on six public datasets compares CREST with partial distances, classical missing-feature penalties, imputation, and tree ensembles. Under heterogeneous missingness, CREST reaches {{MAIN_CREST}}% mean accuracy against {{MAIN_PARTIAL}}% for partial-distance retrieval. Its integration with histogram boosting reaches {{MAIN_HYBRID}}%. In a separate memory-expansion study, ordinary retrieval loses 24.40 and 25.13 percentage points on Letter and Pendigits, while CREST preserves performance. These results support coverage-aware evidence selection as a practical component of reliable memory-based AI.
:::

::: {custom-style="Keywords"}
**Keywords.** retrieval-augmented learning, incomplete tabular data, nearest neighbors, uncertainty, reliable artificial intelligence
:::

# 1 Introduction

Retrieval-augmented tabular learners use training examples at inference time. TabR learns a nearest-neighbor component, LoCalPFN constructs local contexts, and TabPFN demonstrates effective in-context prediction.[1][2][3] These developments raise an operational question: when stored examples are incomplete, does adding more of them necessarily improve predictive evidence?

A candidate agreeing with a query on one feature may receive a smaller partial distance than a genuinely close candidate observed across many features. Averaging shared-coordinate discrepancies aligns their numerical scales without aligning their reliability. Enlarging a memory creates more opportunities to select such weakly supported coincidences. Selection can therefore fail even when individual distance estimates are unbiased.

Prior work addresses incomplete comparisons through partial distances,[4] conditional missing-value moments,[5] tunable feature-weighted penalties in FWPD,[6] and maximal missing-coordinate discrepancies in HEOM.[7] We develop a finite-population coverage correction and test its value against these established ideas. Our contributions are a controlled memory-expansion study, CREST's simple retrieval rule and conservative selection guarantee, and a reproducible six-dataset evaluation. The concentration analysis adapts established sampling-without-replacement results.[8]

# 2 Coverage regularized retrieval

Let a labeled memory contain $N$ bounded vectors $z_i\in[0,1]^d$, with $d\ge2$. A query $x\in[0,1]^d$ and each memory row have observed-coordinate sets $O_x$ and $O_i$. Define their shared set $S_i=O_x\cap O_i$, its size $s_i$, and the conceptual complete-coordinate discrepancy $\Delta_i$. Only the shared-coordinate estimate is used by the predictor:

$$\widehat\Delta_i=\frac{1}{s_i}\sum_{j\in S_i}(x_j-z_{ij})^2,\qquad \Delta_i=\frac{1}{d}\sum_{j=1}^{d}(x_j-z_{ij})^2.$$

(1)

Under coordinate-homogeneous MCAR masks, shared coordinates form a uniform subset conditional on its size. Row-specific observation probabilities may differ. For fixed transformed vectors, the partial mean is unbiased. Writing $V_i$ for the coordinate-discrepancy variance with denominator $d-1$ gives

$$\operatorname{Var}(\widehat\Delta_i\mid s_i)=\frac{d-s_i}{d\,s_i}V_i.$$

(2)

The finite population is the fixed coordinate-discrepancy vector. Mask randomness drives its sampling variance; feature values need not be mutually independent. CREST avoids estimating the unknown complete-coordinate variance.

A plug-in variance can be misleading after selection. For discrepancies $(0,0,1,1)$, conditional on observing two coordinates, sampling the two zeros has probability $1/6$. The observed mean and sample variance then vanish while the full mean is $1/2$. Retaining a support term protects against this falsely reassuring agreement.

**Retrieval rule.** CREST ranks eligible candidates by

$$R_i(\lambda)=\widehat\Delta_i+\lambda c_i,\qquad c_i=\sqrt{\frac{d-s_i}{d\,s_i}},\quad s_i>0.$$

(3)

The correction decreases to zero at complete observation. Zero-overlap candidates are ineligible, with the training class prior used if none remains. The $k$ smallest scores supply uniform votes or weights $[\max(R_i,\epsilon)]^{-1/2}$, where $\epsilon>0$ guards numerical division. Validation selects $k$, voting, and $\lambda$. Integration with a global predictor uses $p=\alpha p_{\mathrm{CREST}}+(1-\alpha)p_{\mathrm{global}}$, with validation-selected $\alpha$.

**Proposition 1.** Fix bounded vectors and a feature transformation independent of the query and memory masks. Conditional on row-specific rates, suppose masks are independent Bernoulli variables with one rate per row. For $0<\delta<1$, set $E=\{i:s_i>0\}$ and

$$\lambda_{\mathrm{cert}}=\sqrt{\log(2N/\delta)},\qquad r_i=\lambda_{\mathrm{cert}}c_i.$$

(4)

With probability at least $1-\delta$, either $E$ is empty or the candidate $h=\arg\min_{i\in E}(\widehat\Delta_i+r_i)$ satisfies

$$\Delta_h\le\min_{i\in E}(\Delta_i+2r_i)\le\Delta_{i_*}+2r_{i_*},\quad i_*\in\arg\min_{i\in E}\Delta_i.$$

(5)

**Proof.** For a uniform subset of size $s$, the Hoeffding-Serfling bound has a finite-population factor $\rho_s$ satisfying $\rho_s\le2(1-s/d)$ for $s<d$.[8] Applying both tails with error probability $\delta/(2N)$ gives $|\widehat\Delta_i-\Delta_i|\le r_i$. Full overlap is exact. Averaging over random overlap sizes and taking a union bound over all $N$ memory rows gives simultaneous coverage on eligible rows. Their common query mask does not require independence between these events. On this event, $\Delta_h\le\widehat\Delta_h+r_h\le\widehat\Delta_i+r_i\le\Delta_i+2r_i$ for every eligible $i$, proving the claim.

The probability is joint over query and memory masks and concerns the first selected distance. Experiments use validation-selected coefficients, separately from the conservative confidence calibration.

Mask/value matrix products compute shared counts and discrepancies. CREST adds $O(N)$ scoring per query to an $O(Nd)$ scan, with no imputation model. Query blocking avoids a query-by-memory-by-feature tensor.

Unlike FWPD's training-pair diameter, the CREST score needs no normalization across all memory pairs. Its geometry can be reused across coefficients and neighbor budgets. Labels enter voting and validation selection; the pairwise correction itself uses only observed values and masks.

# 3 Experimental protocol

We use Pendigits, Letter, Dry Bean, Satimage, Optdigits, and Sensorless from UCI,[9] spanning 5,620–58,509 original rows and 16–64 features. Exact feature duplicates are removed before partitioning. Official splits are retained where available, including writer-separated digit tests. Dry Bean and Sensorless use stratified random-row splits.

Memory, validation, and test caps are 3,000, 600, and 1,500 rows. Optdigits provides {{OPT_TRAIN}} memory rows. A disjoint 256-row training bank supplies observed-only 1st/99th percentile scaling, clipped to $[0,1]$, with independent calibration masks. Primary memory/query rows independently receive missing-cell probabilities 0.15 or 0.75 equiprobably. Five mask seeds vary missing cells and scaler masks on fixed row partitions. Secondary tests use missing-cell probabilities 0, 0.2, 0.5, and 0.7, and contiguous half-feature blocks, with three seeds each.

Only feature visibility is corrupted: values and class labels remain those of the source observations. Calibration banks have 25% missing cells in the primary and secondary study and 15% in expansion. Configurations are saved before test prediction. The package retains row identities, masks, validation grids, exact predicted classes, and source hashes for independent reconstruction.

Identical incomplete inputs feed partial retrieval, HEOM, FWPD, mean/kNN imputation followed by kNN, native-missing-value histogram gradient boosting, HGB,[10] and ExtraTrees with median imputation and indicators.[11] Retrieval searches $k\in\{3,7,15,31,63\}$ and uniform/distance voting. CREST and linear penalties search $\lambda\in\{0,.01,.03,.1,.3,1\}$. FWPD searches weights $\{0,.1,.3,.5,.7,.9\}$, retaining its original shared-distance normalization, exact training-pair diameter, feature frequencies, and zero-overlap behavior. HGB searches six leaf/L2 configurations, and ExtraTrees two feature-subsampling settings. Validation accuracy selects every configuration. Partial, FWPD, and CREST integrations share mixing weights $\alpha\in\{0,.25,.5,.75,1\}$.

Accuracy means weight datasets equally. Standard deviations describe mask/scaler repetitions. Geometry diagnostics use fixed $k=15$ and omit zero-observation queries. Hidden complete values enter evaluator-side diagnostics only. Scripts, exact predictions, macro-F1, provenance, and complete configurations accompany the paper. Runs use scikit-learn 1.8 and two computational threads per process.

# 4 Results

## 4.1 Predictive performance

Table 1 reports the frozen heterogeneous-missingness results. CREST improves average accuracy over partial-distance retrieval by **{{GAIN_PARTIAL}} percentage points**, and its mean macro-F1 changes from {{F1_PARTIAL}} to {{F1_CREST}}. Relative to the closest FWPD control, its average accuracy difference is {{GAIN_FWPD_SIGNED}} points. The HGB integration reaches {{MAIN_HYBRID}}%, compared with {{MAIN_HGB}}% for HGB and {{MAIN_FWPD_HYBRID}}% for the corresponding FWPD integration. This comparison measures the usefulness of corrected retrieval within the same global/local combination.

{{TABLE_MAIN}}

CREST improves over partial retrieval on all {{WINS_PARTIAL}} datasets. HGB supplies strong global evidence on Sensorless, while corrected retrieval contributes local discrimination on image- and shape-feature tasks. The mixture selects their balance on validation data.

## 4.2 Evidence quality during memory expansion

The expansion study starts from 512 rows with 10% missing cells and adds nested subsets with 80% missing cells. Queries have 40% missing cells. Parameters are selected once at 1,024 memory rows and then frozen. The maximum memory sizes are 8,704 for Letter and Sensorless and 6,638 for Pendigits. All methods share the same ordered rows and masks. Figure 1 reports all three masking repetitions.

![Figure 1. Memory expansion with increasingly many sparse rows. Lines show mean test accuracy and bands show one standard deviation over three masks. Parameters are frozen at the 1024-row anchor.](../figures/expansion.png){width=12.4cm}

Letter partial retrieval falls from 43.49% to 19.09%, while CREST changes from 50.40% to 51.18%. Pendigits partial retrieval falls from 72.36% to 47.22%, while CREST changes from 86.42% to 86.22%. On Sensorless, CREST increases from 48.27% to 70.62%, compared with FWPD's 50.36% to 55.78%. CREST's final Sensorless standard deviation is 11.12 points, retained in the uncertainty band. Linear penalization is a strong control, ending at 49.84%, 86.07%, and 70.38% on Letter, Pendigits, and Sensorless. The comparison supports calibrated coverage correction rather than indiscriminate exclusion of incomplete examples.

{{FIXED_K_MECHANISM}}

**Mechanism controls.** Table 2 compares corrections and alternative learners. Variance-only uses the empirical standard error, query-radius replaces $d$ by the query's observed feature count, and linear replaces $c_i$ by $1-s_i/d$. The memory and neighbor grid are shared.

{{TABLE_ABLATION}}

{{SECONDARY_RESULTS}}

# 5 Conclusion

CREST couples proximity with observed support through a finite-population correction. Its conservative selection guarantee and controlled memory-expansion results offer a concrete foundation for reliable evidence retrieval, while its scalar interface enables integration with global predictors.

**Scope and outlook.** The study covers numerical public tables, controlled missingness, and exact memory scans. Predictive strengths depend on geometry, and anchor-selected coefficients vary on Sensorless. Extending calibration to value-dependent missingness, learned representations, approximate indexes, and tabular foundation models offers a direct next step. The conservative guarantee applies to distance selection under the stated mask assumptions.

# Acknowledgements

**AI assistance disclosure.** ChatGPT (GPT-6 Astra Pro) supported planning, coding, literature retrieval, analysis, visualization, and drafting. Observations come from the cited UCI datasets; accompanying Python scripts produced the numerical results.

# References

::: {custom-style="References"}
[1] Gorishniy Y, Rubachev I, Kartashev N, Shlenskii D, Kotelnikov A, Babenko A. TabR: Tabular Deep Learning Meets Nearest Neighbors. ICLR. 2024. doi:10.48550/arXiv.2307.14338.

[2] Thomas V, Ma J, Hosseinzadeh R, Golestan K, Yu G, Volkovs M, Caterini A. Retrieval & Fine-Tuning for In-Context Tabular Models. NeurIPS. 2024;37. doi:10.52202/079017-3442.

[3] Hollmann N, Müller S, Purucker L, et al. Accurate predictions on small data with a tabular foundation model. Nature. 2025;637:319-326. doi:10.1038/s41586-024-08328-6.

[4] Dixon JK. Pattern recognition with partly missing data. IEEE Trans Syst Man Cybern. 1979;9:617-621. doi:10.1109/TSMC.1979.4310090.

[5] Eirola E, Doquire G, Verleysen M, Lendasse A. Distance estimation in numerical data sets with missing values. Inf Sci. 2013;240:115-128. doi:10.1016/j.ins.2013.03.043.

[6] Datta S, Misra D, Das S. A feature weighted penalty based dissimilarity measure for k-nearest neighbor classification with missing features. Pattern Recognit Lett. 2016;80:231-237. doi:10.1016/j.patrec.2016.06.023.

[7] Wilson DR, Martinez TR. Improved heterogeneous distance functions. J Artif Intell Res. 1997;6:1-34. doi:10.1613/jair.346.

[8] Bardenet R, Maillard OA. Concentration inequalities for sampling without replacement. Bernoulli. 2015;21:1361-1385. doi:10.3150/14-BEJ605.

[9] Kelly M, Longjohn R, Nottingham K. The UCI Machine Learning Repository. University of California, Irvine. 2023. https://archive.ics.uci.edu. Dataset DOIs: Pendigits, 10.24432/C5MG6K; Letter, 10.24432/C5ZP40; Dry Bean, 10.24432/C50S4B; Satimage, 10.24432/C55887; Optdigits, 10.24432/C50P49; Sensorless, 10.24432/C5VP5F.

[10] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine learning in Python. J Mach Learn Res. 2011;12:2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html.

[11] Geurts P, Ernst D, Wehenkel L. Extremely randomized trees. Mach Learn. 2006;63:3-42. doi:10.1007/s10994-006-6226-1.
:::
