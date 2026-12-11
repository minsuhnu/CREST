# CREST

**Coverage-Regularized Evidence Selection for Tabular Learning**

[Yongchen Wang](https://github.com/minsuhnu) · [Xicheng Zeng](https://github.com/Helio-Gleamfield)

[Paper](paper/CREST.pdf) · [Reproduction guide](REPRODUCE.md) · [Frozen results](results/summary_for_paper.json) · [Citation](CITATION.cff)

When a query and a memory row share only a few observed features, a small distance can be a coincidence. CREST adjusts each partial distance for the number of shared coordinates. The adjustment matters as increasingly sparse records compete to become nearest neighbors.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/crest-readme-dark.svg">
  <img alt="CREST ranks the illustrative 5-of-8 overlap candidate ahead of the 1-of-8 candidate after correcting partial distance. At the final Letter memory size, CREST reaches 51.18% accuracy versus 19.09% for partial distance." src="figures/crest-readme.svg">
</picture>

## How CREST works

For candidate $i$, let $s_i$ be the number of coordinates observed in both the query and the candidate, $d$ the total feature count, and $\widehat{\Delta}_i$ the mean squared discrepancy over those $s_i$ coordinates. CREST ranks candidates with $s_i>0$ by

$$
R_i(\lambda)=\widehat{\Delta}_i+\lambda\sqrt{\frac{d-s_i}{d\,s_i}}.
$$

The correction decreases as overlap grows and vanishes at full overlap. The eligible candidates with the smallest scores vote for a label. If none is eligible, the model uses the training class prior. CREST can also mix its class probabilities with those of a global predictor. The [retrieval implementation](code/run_study.py) reuses shared counts and partial distances across validation settings.

Proposition 1 in the [manuscript](paper/CREST.pdf) bounds the selected candidate’s complete-coordinate discrepancy under coordinate-homogeneous missing-completely-at-random (MCAR) masks and a conservative coefficient. The experiments select the coefficient, neighbor count, voting rule, and mixture weight on validation data.

## Results

### What happens when the memory grows?

The experiment starts with 512 rows at 10% missingness and adds nested batches at 80% missingness. Parameters are selected once at 1,024 rows. The README figure shows the Letter sweep; lines and bands represent the mean and one sample standard deviation across three masks. The full plot below includes Pendigits, Sensorless, and the other retrieval baselines.

| Dataset | Partial distance, first → last | CREST, first → last |
| --- | ---: | ---: |
| Letter | 43.49% → 19.09% | 50.40% → 51.18% |
| Pendigits | 72.36% → 47.22% | 86.42% → 86.22% |
| Sensorless | 43.71% → 41.42% | 48.27% → 70.62% |

The final Sensorless CREST accuracy has a sample standard deviation of 11.12 percentage points. The full comparison includes FWPD and linear coverage penalties.

<details>
<summary>View all four memory-expansion curves</summary>

![Test accuracy over nested memory sizes for Letter, Pendigits, and Sensorless. Each line is a three-mask mean with a one-standard-deviation band.](figures/expansion.png)

</details>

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

CREST improves on partial-distance retrieval by **12.46 percentage points** and on FWPD by **0.85 points**. CREST + HGB improves on HGB by **3.37 points** and on FWPD + HGB by **0.15 points**. HGB outperforms standalone CREST on Sensorless and under contiguous block missingness. The [frozen summary](results/summary_for_paper.json) includes the per-dataset metrics and ablations.

The evaluation uses numerical tables, controlled missingness, and exact memory scans. The manuscript discusses the limits of the selection guarantee and the scope of the empirical results.

## Reproducibility

| What you want to inspect | Where to start |
| --- | --- |
| Environment, quick checks, and full experiment commands | [Reproduction guide](REPRODUCE.md) |
| Frozen protocol and original runtime | [Protocol](research/PROTOCOL.json) · [Runtime versions](research/runtime_versions.json) |
| Data provenance, train/test partitions, and dataset attribution | [Data documentation](data/DATA_README.md) |
| Exact predictions, masks, validation selections, and neighbor indices | [Frozen study artifacts](results/frozen/) · [Expansion summary](results/expansion_summary.json) |
| Independent metric-recount scripts and reports | [Verification scripts](review/) |
| Figure and manuscript sources | [README SVG generator](code/make_readme_hero.py) · [Manuscript overview generator](code/make_overview_figure.py) · [Expansion generator](code/make_expansion_figure.py) · [LaTeX source](latex/main.tex) |

The manuscript includes the original AI assistance disclosure. The six prepared datasets retain their UCI attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [data documentation](data/DATA_README.md) for sources and preparation details.
