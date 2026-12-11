# CREST for Reliable Retrieval from Incomplete Memories

[Yongchen Wang](https://github.com/minsuhnu) · [Xicheng Zeng](https://github.com/Helio-Gleamfield)

[Read the paper](paper/CREST.pdf) · [LaTeX source](latex/main.tex) · [Reproduce the experiments](REPRODUCE.md) · [Cite this work](CITATION.cff)

When a query and a memory row share only a few observed features, a small partial distance can be a coincidence. As more sparse rows enter the memory, such matches can displace better-supported neighbors. **CREST** tracks the support behind each partial distance and uses it when ranking candidates.

![CREST method overview. Panels A and B show how a candidate with five shared coordinates outranks a candidate with one shared coordinate after the coverage correction. Panel C shows aggregate test accuracy on six UCI datasets.](figures/crest_overview.png)

## How CREST works

For candidate $i$, let $s_i$ be the number of coordinates observed in both the query and the candidate, $d$ the total feature count, and $\widehat{\Delta}_i$ the mean squared discrepancy over those $s_i$ coordinates. CREST ranks candidates with $s_i>0$ by

$$
R_i(\lambda)=\widehat{\Delta}_i+\lambda\sqrt{\frac{d-s_i}{d\,s_i}}.
$$

The correction decreases as overlap grows and vanishes at full overlap. The eligible candidates with the smallest scores vote for a label. If none is eligible, the model uses the training class prior. CREST can also mix its class probabilities with those of a global predictor. The [retrieval implementation](code/run_study.py) reuses shared counts and partial distances across validation settings.

Proposition 1 in the [manuscript](paper/CREST.pdf) bounds the selected candidate’s complete-coordinate discrepancy under coordinate-homogeneous missing-completely-at-random (MCAR) masks and a conservative coefficient. The experiments select the coefficient, neighbor count, voting rule, and mixture weight on validation data.

## Evidence

### Heterogeneous missingness

Rows receive a missing-cell probability of 15% or 75% with equal probability. Results average five mask/scaler repetitions per dataset and weight all six UCI datasets equally.

| Method | Mean test accuracy |
| --- | ---: |
| Partial distance | 61.56% |
| FWPD | 73.17% |
| CREST | **74.02%** |
| Histogram gradient boosting (HGB) | 74.67% |
| FWPD + HGB | 77.89% |
| CREST + HGB | **78.04%** |

CREST improves on partial-distance retrieval by **12.46 percentage points** and on FWPD by **0.85 points**. CREST + HGB improves on HGB by **3.37 points** and on FWPD + HGB by **0.15 points**. The [frozen summary](results/summary_for_paper.json) includes per-dataset metrics, ablations, and the uniform and block missingness tests. HGB is stronger on Sensorless and under contiguous block missingness.

### Memory expansion

The study starts with 512 high-coverage rows and adds nested batches of sparse rows. Parameters are selected once at 1,024 rows. Partial-distance retrieval falls from 43.49% to 19.09% on Letter and from 72.36% to 47.22% on Pendigits. CREST changes from 50.40% to 51.18% and from 86.42% to 86.22%, respectively. On Sensorless, the final CREST accuracy is 70.62% with a sample standard deviation of 11.12 points across three masks. The figure shows the corresponding uncertainty bands and the FWPD and linear-penalty controls.

![Three panels show test accuracy over nested memory sizes for Letter, Pendigits, and Sensorless. Each line is a three-mask mean with a one-standard-deviation band.](figures/expansion.png)

The evaluation uses numerical tables, controlled missingness, and exact memory scans. The manuscript discusses the limits of the selection guarantee and the scope of the empirical results.

## Reproducibility

| What you want to inspect | Where to start |
| --- | --- |
| Environment, quick checks, and full experiment commands | [Reproduction guide](REPRODUCE.md) |
| Frozen protocol and original runtime | [Protocol](research/PROTOCOL.json) · [Runtime versions](research/runtime_versions.json) |
| Data provenance, train/test partitions, and dataset attribution | [Data documentation](data/DATA_README.md) |
| Exact predictions, masks, validation selections, and neighbor indices | [Frozen study artifacts](results/frozen/) · [Expansion summary](results/expansion_summary.json) |
| Independent metric-recount scripts and reports | [Verification scripts](review/) |
| Figure and manuscript sources | [Overview generator](code/make_overview_figure.py) · [Expansion generator](code/make_expansion_figure.py) · [LaTeX source](latex/main.tex) |

The manuscript includes the original AI assistance disclosure. The six prepared datasets retain their UCI attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [data documentation](data/DATA_README.md) for sources and preparation details.
