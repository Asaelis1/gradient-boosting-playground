#!/usr/bin/env python3
"""Build the Unit 2 credit and MNIST files shipped with the site."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/tmp/unit2")
OUT = ROOT / "public" / "data"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, n, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise SystemExit(f"bad image magic in {path}")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols)


def read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, n = struct.unpack(">II", fh.read(8))
        if magic != 2049:
            raise SystemExit(f"bad label magic in {path}")
        return np.frombuffer(fh.read(), dtype=np.uint8)


def write_credit() -> None:
    frame = pd.read_excel(SRC / "default of credit card clients.xls", header=1)
    frame = frame.rename(columns={"PAY_0": "PAY_1", "default payment next month": "default"})
    if len(frame) != 30000:
        raise SystemExit(f"expected 30000 credit rows, got {len(frame)}")
    cols = {name: frame[name].astype(float).tolist() for name in FEATURES}
    payload = {
        "source": "UCI Default of Credit Card Clients",
        "licence": "CC BY 4.0",
        "rows": 30000,
        "defaultRate": float(frame["default"].mean()),
        "features": FEATURES,
        "cols": cols,
        "y": frame["default"].astype(int).tolist(),
    }
    (OUT / "credit-default.json").write_text(json.dumps(payload, separators=(",", ":")))
    print("credit", payload["rows"], "defaultRate", round(payload["defaultRate"], 4))


def write_mnist() -> None:
    images = np.concatenate([
        read_idx_images(SRC / "train-images.gz"),
        read_idx_images(SRC / "t10k-images-idx3-ubyte.gz"),
    ])
    labels = np.concatenate([
        read_idx_labels(SRC / "train-labels-idx1-ubyte.gz"),
        read_idx_labels(SRC / "t10k-labels-idx1-ubyte.gz"),
    ])
    if len(labels) != 70000:
        raise SystemExit(f"expected 70000 MNIST rows, got {len(labels)}")
    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        idx, train_size=10000, test_size=2000, random_state=1, stratify=labels
    )
    train_images = images[train_idx]
    test_images = images[test_idx]
    train_labels = labels[train_idx]
    test_labels = labels[test_idx]
    blob = train_images.tobytes() + test_images.tobytes()
    with gzip.open(OUT / "mnist-subset.bin.gz", "wb", compresslevel=9) as fh:
        fh.write(blob)
    meta = {
        "source": "MNIST handwritten digits, LeCun, Cortes, Burges",
        "licence": "CC BY-SA 3.0, as stated by Keras dataset documentation",
        "licenceUrl": "https://creativecommons.org/licenses/by-sa/3.0/",
        "rowsAvailable": 70000,
        "train": 10000,
        "test": 2000,
        "pixels": 784,
        "split": "train_test_split train_size=10000 test_size=2000 random_state=1 stratify=y",
        "trainLabels": train_labels.astype(int).tolist(),
        "testLabels": test_labels.astype(int).tolist(),
        "note": "Subset of the official 70,000 images. Pixel values stay 0-255 in the gzip file; the site divides by 255.",
    }
    (OUT / "mnist-subset.json").write_text(json.dumps(meta, separators=(",", ":")))
    print("mnist train", len(train_labels), "test", len(test_labels), "gz", (OUT / "mnist-subset.bin.gz").stat().st_size)


if __name__ == "__main__":
    write_credit()
    write_mnist()
