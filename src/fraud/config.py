"""Settings. Business costs are explicit so the threshold is a business decision, not a guess."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class CostModel:
    """Expected cost of a decision, in dollars.

    * Every alert is reviewed by an analyst: `review_cost` per alert (fraud or not).
    * A missed fraud loses the transaction amount plus a chargeback fee.
    * A caught fraud costs only the review (the transaction is blocked).
    """

    review_cost: float = field(default_factory=lambda: float(_env("REVIEW_COST", "5.0")))
    chargeback_fee: float = field(default_factory=lambda: float(_env("CHARGEBACK_FEE", "15.0")))

    def total(self, y_true, flagged, amounts) -> float:
        import numpy as np

        y_true = np.asarray(y_true).astype(bool)
        flagged = np.asarray(flagged).astype(bool)
        amounts = np.asarray(amounts, dtype=float)
        review = flagged.sum() * self.review_cost
        missed = (~flagged & y_true)
        return float(review + (amounts[missed] + self.chargeback_fee).sum())


@dataclass(frozen=True)
class Settings:
    data_path: Path = field(default_factory=lambda: Path(_env("DATA_PATH", "data/creditcard.csv")))
    data_url: str = field(default_factory=lambda: _env(
        "DATA_URL", "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"))
    model_dir: Path = field(default_factory=lambda: Path(_env("MODEL_DIR", "artifacts/model")))
    reports_dir: Path = field(default_factory=lambda: Path(_env("REPORTS_DIR", "reports")))
    mlflow_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    experiment: str = field(default_factory=lambda: _env("MLFLOW_EXPERIMENT", "fraud-detection"))
    seed: int = field(default_factory=lambda: int(_env("SEED", "42")))
    # Chronological split: train on the past, tune on the next slice, test on the future.
    train_frac: float = 0.6
    val_frac: float = 0.2
    ae_epochs: int = field(default_factory=lambda: int(_env("AE_EPOCHS", "40")))
    costs: CostModel = field(default_factory=CostModel)
