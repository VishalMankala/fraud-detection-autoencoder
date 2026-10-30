"""The deployable model: features + champion detector + business threshold, in one folder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from fraud.autoencoder import AutoencoderDetector
from fraud.features import FeatureBuilder
from fraud.models import HybridDetector, IsolationForestDetector, XGBoostDetector


@dataclass
class Prediction:
    score: float
    flagged: bool
    reasons: list[dict]


class FraudModel:
    def __init__(self, features: FeatureBuilder, detector, threshold: float, meta: dict):
        self.features = features
        self.detector = detector
        self.threshold = float(threshold)
        self.meta = meta

    @property
    def version(self) -> str:
        return self.meta.get("version", "unknown")

    def scores(self, df: pd.DataFrame) -> np.ndarray:
        return self.detector.score(self.features.transform(df))

    def predict(self, df: pd.DataFrame, top_k: int = 3) -> list[Prediction]:
        X = self.features.transform(df)
        scores = self.detector.score(X)
        reasons = self._reasons(X, top_k)
        return [Prediction(float(s), bool(s >= self.threshold), r)
                for s, r in zip(scores, reasons, strict=True)]

    def _reasons(self, X: np.ndarray, top_k: int) -> list[list[dict]]:
        names = self.features.feature_names
        if isinstance(self.detector, XGBoostDetector):  # includes HybridDetector
            contrib = self.detector.contributions(X)[:, :-1]  # drop bias column
            if isinstance(self.detector, HybridDetector):
                names = [*names, "autoencoder_error"]
            label = "shap"
        elif isinstance(self.detector, AutoencoderDetector):
            contrib = self.detector.feature_errors(X)
            label = "reconstruction_error"
        else:
            return [[] for _ in range(len(X))]
        out = []
        for row in contrib:
            idx = np.argsort(row)[::-1][:top_k]
            out.append([{"feature": names[i], label: round(float(row[i]), 4)} for i in idx if row[i] > 0])
        return out

    # ---- persistence ---------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.features, path / "features.joblib")
        d = self.detector
        if isinstance(d, HybridDetector):
            d.autoencoder.save(path / "autoencoder.pt")
            d.model.save_model(path / "xgb.json")
        elif isinstance(d, XGBoostDetector):
            d.model.save_model(path / "xgb.json")
        elif isinstance(d, AutoencoderDetector):
            d.save(path / "autoencoder.pt")
        elif isinstance(d, IsolationForestDetector):
            joblib.dump(d, path / "iforest.joblib")
        meta = {**self.meta, "detector": d.name, "threshold": self.threshold}
        (path / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    @classmethod
    def load(cls, path: Path) -> FraudModel:
        meta = json.loads((path / "meta.json").read_text())
        features = joblib.load(path / "features.joblib")
        kind = meta["detector"]
        if kind in ("xgboost", "hybrid_xgb_ae"):
            det = (HybridDetector(AutoencoderDetector.load(path / "autoencoder.pt"))
                   if kind == "hybrid_xgb_ae" else XGBoostDetector())
            det.model = xgb.XGBClassifier()
            det.model.load_model(path / "xgb.json")
        elif kind == "autoencoder":
            det = AutoencoderDetector.load(path / "autoencoder.pt")
        elif kind == "isolation_forest":
            det = joblib.load(path / "iforest.joblib")
        else:
            raise ValueError(f"Unknown detector {kind!r}")
        return cls(features, det, meta["threshold"], meta)
