# Reproducing CREST

The repository includes prepared UCI arrays, frozen predictions, row IDs, masks, validation selections, and the scripts used to compute the manuscript results. The [protocol](research/PROTOCOL.json) records the fixed splits, selection rules, and seed grids. The [runtime record](research/runtime_versions.json) lists the original environment. Use Python 3.12 and run the commands below at the repository root.

```sh
git clone https://github.com/minsuhnu/CREST.git
cd CREST
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. You can also call `.\.venv\Scripts\python.exe` directly.

## Check the archived results

```sh
python review/check_retrieval_independent.py
python review/independent_metrics.py
python review/independent_secondary_metrics.py
python code/summarize_expansion.py --check --verify-predictions
```

The first script checks the finite-population identities and edge cases, including full observation and the zero-overlap fallback. The next two regenerate reports from exact saved predictions for 30 primary and 90 secondary cases. Check the report completeness flags and the `problems` arrays in `review/`. The final command compares 1,533 numeric fields in the expansion summary and checks 630 saved prediction outputs against their source labels and reported metrics.

The original expansion archives retain exact class IDs alongside float32 probabilities. The audit found 34 individual class discrepancies when taking `argmax` again on those rounded probabilities. Use the archived class IDs when reconstructing the published metrics.

`python code/analyze_results.py` regenerates the aggregate tables and CSV from the per-case summaries. Run these commands in a scratch clone if you want to keep the archived reports and summaries byte-for-byte identical.

The [SHA-256 manifest](research/artifact_sha256.txt) covers the 826 archived data and results files. In a POSIX shell with GNU coreutils, run `sha256sum -c research/artifact_sha256.txt` from the repository root before regenerating any outputs.

## Run the experiments from scratch

Create a clean working copy with just the source and data directories so the primary study runner starts with no existing per-case summaries. Its outputs are relative to the script location. For example, in a POSIX shell or Git Bash, run this from the repository root after activating the Python environment.

```sh
mkdir ../crest-rerun
cp -r code data ../crest-rerun/
cd ../crest-rerun
python code/run_study.py --datasets optdigits --regimes hetero --seeds 1701
```

Compare that run with `results/frozen/optdigits/hetero_1701/` in the published checkout. To run the full study in the scratch directory, use the following commands. A completed format-v2 case is skipped when the runner resumes. The study uses two computational threads per process.

```sh
python code/run_study.py --datasets pendigits letter drybean satimage optdigits sensorless --regimes hetero --seeds 1701 1702 1703 1704 1705
python code/run_study.py --datasets pendigits letter drybean satimage optdigits sensorless --regimes 0.0 0.2 0.5 0.7 block --seeds 1701 1702 1703
python code/analyze_results.py
python code/expansion.py --datasets letter pendigits sensorless --seeds 1801 1802 1803
python code/expansion_fixedk15.py
python code/summarize_expansion.py --verify-predictions
```

The original runtime used Python 3.12.14. In the release check on Windows with Python 3.12.8 and the pinned scientific packages, the Optdigits `hetero` seed `1701` run matched all archived split IDs, masks, and scaling arrays. CREST predicted 1 of 1,500 rows differently (84.60% rerun accuracy versus 84.67% archived). Across the 14 methods, the largest absolute accuracy difference in that run was 0.27 percentage points. Exact class predictions differed for several methods. The frozen-evidence checks reproduce the published metrics, and cross-environment training reruns can differ. The release check ran one training case end to end.

## Rebuild figures and the manuscript

From the published checkout, use the archived summaries to render both figures. The overview combines a synthetic ranking example with the partial-distance and CREST series from the frozen expansion summary.

```sh
python code/make_overview_figure.py
python code/make_expansion_figure.py
cd latex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The repository includes the resulting six-page manuscript at [paper/CREST.pdf](paper/CREST.pdf). The overview generator produces a light vector PDF for the manuscript and a dark PNG for GitHub using the same example and experimental curves.

## Rebuild the source data

The prepared NumPy arrays ship with the repository. To verify the acquisition and parsing path, download into a separate directory. The downloader checks each original UCI archive against its pinned SHA-256 before parsing it.

```sh
python data/prepare_datasets.py --output ../crest-data-rebuilt --datasets pendigits letter drybean satimage optdigits sensorless
```

See the [dataset attribution and split notes](data/DATA_README.md) and the [download provenance](data/provenance_downloads.json).
