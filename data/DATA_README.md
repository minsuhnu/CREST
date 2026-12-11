# New ICBAR project: public numeric classification datasets

The six datasets used in the reported experiments were downloaded directly from the UCI Machine Learning Repository on 25 November 2026 and are included as prepared NPZ files. They are independent of any previous user research package. The original ZIP archives and extracted `raw/` directory were retained during development but are not included in the compact deliverable; they can be downloaded again with `prepare_datasets.py`. Source URLs, byte counts, and archive SHA256 hashes are recorded in `provenance_downloads.json`. Every UCI landing page identifies a CC BY 4.0 license. Retain the original dataset attribution and documentation when redistributing data.

## Prepared arrays

Every `<name>.npz` contains `X` (float32, unstandardized complete features), `y` (int32, zero-based class index), `classes` (original label strings), and `official_split` (int8). Split codes are -1 for no official assignment, 0 for official training, 1 for official validation, and 2 for official testing. No imputation, training-dependent scaling, artificial masking, or experiment selection has been applied.

| Name | Rows | Features | Classes | Official train / validation / test |
|---|---:|---:|---:|---|
| Letter | 20,000 | 16 | 26 | 16,000 / 0 / 4,000 |
| Pendigits | 10,992 | 16 | 10 | 7,494 / 0 / 3,498 |
| Optdigits | 5,620 | 64 | 10 | 3,823 / 0 / 1,797 |
| Satimage | 6,435 | 36 | 6 | 4,435 / 0 / 2,000 |
| Dry Bean | 13,611 | 16 | 7 | None |
| Sensorless Drive | 58,509 | 48 | 11 | None |
The reported experiments use exactly these six datasets: Letter, Pendigits, Optdigits, Satimage, Dry Bean, and Sensorless Drive. Shuttle and Covertype were downloaded as candidates during the initial feasibility assessment, but neither was used in the reported experiments and neither NPZ is included in the deliverable. The acquisition manifests retain their historical source records. This does not indicate that they were evaluated in the paper.

## Partition and duplication considerations

- Optdigits and Pendigits original test sets contain writers separate from the training sets. Preserve these tests rather than pooling and randomly repartitioning the full datasets.
- Satimage has six observed labels (original class 6 is absent). Features are spectral values in 3x3 neighborhoods. The source states that rows were randomly ordered and some removed, so spatially independent testing cannot be reconstructed from row order.
- Letter has 18,668 unique feature vectors among 20,000 rows. Repeated vectors have no conflicting labels. Its official test set has 380 rows whose feature vector occurs in the official training set; 3,620 test rows do not occur in training. The `letter_duplicate_info.npz` file supplies `feature_group`, `first_indices`, and `test_unseen_in_train_indices` for a disjoint-feature analysis.
- Dry Bean has 13,543 unique feature vectors among 13,611 rows; duplicates have no conflicting labels. Deduplicate before splitting or keep feature-identical rows within one group. `drybean_duplicate_info.npz` supplies the necessary group IDs and first indices.
- Pendigits, Optdigits, Satimage, and Sensorless Drive contain no exactly repeated feature vectors in the prepared arrays.
- Sensorless Drive has 5,319 rows for each of 11 classes. It contains statistical features of motor current under repeated operating conditions. A random-row split supports within-dataset classification, not an unseen-device or unseen-operating-condition claim.

For controlled missingness experiments, all classifiers must receive the same observed cells and row partitions. Fit feature scales and imputers only using allowed training observations. An experiment using a capped memory bank should report its actual training, validation, and test counts; the full source count does not establish the evaluated scale.

## Primary source citations

- Letter: David Slate (1991), https://doi.org/10.24432/C5ZP40 ; https://archive.ics.uci.edu/dataset/59/letter+recognition
- Pendigits: E. Alpaydin and F. Alimoglu (1998), https://doi.org/10.24432/C5MG6K ; https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits
- Optdigits: E. Alpaydin and C. Kaynak (1998), https://doi.org/10.24432/C50P49 ; https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
- Satimage: Ashwin Srinivasan (1993), https://doi.org/10.24432/C55887 ; https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite
- Dry Bean: Murat Koklu and Ilker Ali Ozkan (2020), https://doi.org/10.24432/C50S4B ; https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- Sensorless Drive: Martyna Bator (2013), https://doi.org/10.24432/C5VP5F ; https://archive.ics.uci.edu/dataset/325/dataset+for+sensorless+drive+diagnosis

## Rebuilding

`prepare_datasets.py` downloads missing official archives, verifies pinned SHA256 checksums, parses the original files, checks the dimensions and finite feature values, and writes the arrays. It does not conduct experiments. Run, for example:

```bash
python data/prepare_datasets.py --datasets letter pendigits optdigits satimage drybean sensorless
```

Dependencies for the six experimental datasets are Python 3, NumPy, Pandas, and OpenPyXL. The prepared NPZ files can be used directly without downloading the raw archives. When rebuilding, specify the six dataset names as above: the script's default acquisition list also retains the unused development candidates. An archive hash mismatch stops rebuilding rather than silently substituting changed data. Exact duplicate audits use the float32 arrays provided to the experiment. Re-downloaded raw source files retain their original numeric precision.
