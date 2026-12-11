#!/usr/bin/env python3
"""Rebuild the real UCI numeric datasets used by this project.

No train/test experiments or data-dependent preprocessing occur here.
Requires numpy, pandas, openpyxl; Unix uncompress for the Shuttle source.
Existing official archives are reused after their expected SHA256 is checked.
Run: python data/prepare_datasets.py --datasets letter pendigits optdigits satimage drybean sensorless
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import urllib.request
import zipfile

import numpy as np
import pandas as pd

SOURCES = {
    "letter": (59, "letter+recognition", "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f"),
    "pendigits": (81, "pen+based+recognition+of+handwritten+digits", "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64"),
    "optdigits": (80, "optical+recognition+of+handwritten+digits", "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"),
    "satimage": (146, "statlog+landsat+satellite", "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c"),
    "drybean": (602, "dry+bean+dataset", "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"),
    "sensorless": (325, "dataset+for+sensorless+drive+diagnosis", "fbce04b326362156f007838cec6b12ab462113a467e7cc529f43471065460c77"),
    "shuttle": (148, "statlog+shuttle", "a03e1f23755093eff5b8d9656f944ae3240a376065cf4360d090f5fe0aff9bef"),
    "covertype": (31, "covertype", "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"),
}

EXPECTED = {
    "letter": (20000, 16, 26), "pendigits": (10992, 16, 10),
    "optdigits": (5620, 64, 10), "satimage": (6435, 36, 6),
    "drybean": (13611, 16, 7), "sensorless": (58509, 48, 11),
    "shuttle": (58000, 9, 7), "covertype": (581012, 54, 7),
}


def archive(root: Path, name: str) -> Path:
    ident, slug, expected_sha = SOURCES[name]
    path = root / "raw" / f"{name}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://archive.ics.uci.edu/static/public/{ident}/{slug}.zip"
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            path.write_bytes(response.read())
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"Archive changed for {name}: {actual_sha}; inspect before proceeding")
    destination = (root / "raw" / name).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as bundle:
        for member in bundle.namelist():
            if not (destination / member).resolve().is_relative_to(destination):
                raise ValueError("Unsafe archive path")
        bundle.extractall(destination)
    return destination


def parse(name: str, directory: Path):
    train_n = None
    val_n = 0
    if name == "letter":
        frame = pd.read_csv(directory / "letter-recognition.data", header=None)
        return frame.iloc[:, 1:], frame.iloc[:, 0], 16000, 0
    if name in ("pendigits", "optdigits", "satimage"):
        prefix = "sat" if name == "satimage" else name
        suffix_train, suffix_test = ("trn", "tst") if name == "satimage" else ("tra", "tes")
        sep = r"\s+" if name == "satimage" else ","
        train = pd.read_csv(directory / f"{prefix}.{suffix_train}", sep=sep, header=None)
        test = pd.read_csv(directory / f"{prefix}.{suffix_test}", sep=sep, header=None)
        train_n = len(train)
        frame = pd.concat([train, test], ignore_index=True)
    elif name == "drybean":
        frame = pd.read_excel(directory / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx")
    elif name == "sensorless":
        frame = pd.read_csv(directory / "Sensorless_drive_diagnosis.txt", sep=r"\s+", header=None)
    elif name == "shuttle":
        unpacked = subprocess.check_output(["uncompress", "-c", str(directory / "shuttle.trn.Z")])
        train = pd.read_csv(io.BytesIO(unpacked), sep=r"\s+", header=None)
        test = pd.read_csv(directory / "shuttle.tst", sep=r"\s+", header=None)
        train_n = len(train)
        frame = pd.concat([train, test], ignore_index=True)
    elif name == "covertype":
        frame = pd.read_csv(directory / "covtype.data.gz", header=None)
        train_n, val_n = 11340, 3780
    else:
        raise ValueError(name)
    return frame.iloc[:, :-1], frame.iloc[:, -1], train_n, val_n


def prepare(root: Path, name: str) -> dict:
    directory = archive(root, name)
    features, labels, train_n, val_n = parse(name, directory)
    X = np.asarray(features, dtype=np.float32)
    classes, y = np.unique(labels, return_inverse=True)
    y = y.astype(np.int32)
    if (len(y), X.shape[1], len(classes)) != EXPECTED[name]:
        raise AssertionError(f"Shape mismatch for {name}")
    if not np.isfinite(X).all():
        raise AssertionError(f"Unexpected nonfinite features for {name}")
    split = np.full(len(y), -1 if train_n is None else 2, dtype=np.int8)
    if train_n is not None:
        split[:train_n] = 0
        split[train_n:train_n + val_n] = 1
    destination = root / f"{name}.npz"
    np.savez_compressed(destination, X=X, y=y, classes=classes.astype(str), official_split=split)
    ident, slug, sha = SOURCES[name]
    record = dict(name=name, n=len(y), d=X.shape[1], classes=len(classes),
                  class_names=classes.astype(str).tolist(), class_counts=np.bincount(y).tolist(),
                  train_n=train_n, val_n=val_n if train_n is not None else None,
                  test_n=len(y)-train_n-val_n if train_n is not None else None,
                  split_codes={"unassigned": -1, "train": 0, "validation": 1, "test": 2},
                  has_missing=False, dtype="float32", path=str(destination),
                  sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  archive_sha256=sha,
                  landing=f"https://archive.ics.uci.edu/dataset/{ident}/{slug}",
                  download=f"https://archive.ics.uci.edu/static/public/{ident}/{slug}.zip",
                  license="CC BY 4.0 as identified on the UCI landing page; retain source attribution")
    hashes = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()
    record["duplicate_features_extra_rows"] = int(len(hashes)-len(np.unique(hashes)))
    record["cross_official_split_feature_hash_overlap"] = int(len(np.intersect1d(hashes[split == 0], hashes[split == 2]))) if train_n is not None else None
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for name in args.datasets:
        record = prepare(args.output, name)
        records.append(record)
        print(f"{name}: {record['n']} x {record['d']}, {record['classes']} classes", flush=True)
    (args.output / "dataset_manifest_rebuilt.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
