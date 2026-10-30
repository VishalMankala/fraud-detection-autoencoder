"""Load the ULB credit card dataset and split it chronologically.

Dataset: 284,807 European card transactions over two days in Sept 2013, 492 frauds
(0.17%). V1..V28 are PCA components; Time is seconds since the first transaction.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS = ["Time", *V_COLS, "Amount"]
TARGET = "Class"


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict:
        def stats(df: pd.DataFrame) -> dict:
            return {"rows": int(len(df)), "frauds": int(df[TARGET].sum()),
                    "fraud_rate": round(float(df[TARGET].mean()), 5),
                    "time_range_h": [round(float(df["Time"].min()) / 3600, 2),
                                     round(float(df["Time"].max()) / 3600, 2)]}

        return {"train": stats(self.train), "val": stats(self.val), "test": stats(self.test)}


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    log.info("downloading %s", url)
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed public dataset URL
    tmp.replace(dest)
    return dest


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in [*RAW_COLUMNS, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df[RAW_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains nulls in feature columns")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Class must be 0/1")
    if (df["Amount"] < 0).any():
        raise ValueError("Negative amounts")
    return df


def load(path: Path, url: str | None = None) -> pd.DataFrame:
    if not path.exists():
        if url is None:
            raise FileNotFoundError(path)
        download(url, path)
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype(str).str.strip("'\"").astype(int)  # OpenML quotes labels
    return validate(df)


def fingerprint(df: pd.DataFrame) -> str:
    """Short hash of the data, logged with every model for lineage."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:12]


def chronological_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Split:
    """Past -> train, next slice -> threshold tuning, most recent -> test.

    A random split lets the model see transactions from *after* the ones it is tested on
    (same cards, same fraud rings), which inflates offline metrics. Production models
    always score the future, so the evaluation does too.
    """
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    split = Split(df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy())
    for name, part in (("train", split.train), ("val", split.val), ("test", split.test)):
        if part[TARGET].sum() == 0:
            raise ValueError(f"{name} split has no fraud cases; cannot evaluate")
    return split


def make_synthetic(n: int = 50_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Dataset with the real schema for tests and offline demos. Not used for reported results.

    Frauds are shifted along a few components (like V14/V17/V12 in the real data), with
    overlap so the problem is not trivially separable.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n * fraud_rate), 30)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_fraud, replace=False)] = 1

    V = rng.normal(0, 1, size=(n, 28))
    shift = np.zeros(28)
    shift[[13, 16, 11, 9, 3]] = [-4.0, -3.5, -3.0, -2.5, 2.5]  # V14, V17, V12, V10, V4
    noise = rng.uniform(0.2, 1.0, size=(n_fraud, 1))  # some frauds look almost normal
    V[y == 1] += shift * noise

    # Day/night activity: fewer transactions at night, frauds spread more uniformly.
    hours = np.where(
        y == 1,
        rng.uniform(0, 48, n),
        (rng.normal(14, 5, n) % 24) + 24 * rng.integers(0, 2, n),
    )
    amount = np.where(y == 1, rng.lognormal(3.5, 1.4, n), rng.lognormal(3.0, 1.2, n)).round(2)

    df = pd.DataFrame(V, columns=V_COLS)
    df.insert(0, "Time", np.clip(hours * 3600, 0, 172_799).round())
    df["Amount"] = amount
    df[TARGET] = y
    return df.sort_values("Time").reset_index(drop=True)
