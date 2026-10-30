"""Baselines and the hybrid model. Every detector exposes score(X) -> higher = riskier."""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.ensemble import IsolationForest

from fraud.autoencoder import AutoencoderDetector


class IsolationForestDetector:
    """Unsupervised baseline: isolates outliers with random splits."""

    name = "isolation_forest"

    def __init__(self, seed: int = 42):
        self.model = IsolationForest(n_estimators=300, max_samples=4096, contamination="auto",
                                     random_state=seed, n_jobs=-1)

    def fit(self, X_normal: np.ndarray) -> IsolationForestDetector:
        self.model.fit(X_normal)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)


def _xgb(seed: int, pos_weight: float) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=60,
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )


class XGBoostDetector:
    """Supervised baseline: gradient-boosted trees on labelled history."""

    name = "xgboost"

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model: xgb.XGBClassifier | None = None

    def _inputs(self, X: np.ndarray) -> np.ndarray:
        return X

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        # sqrt of the imbalance ratio: up-weights fraud without wrecking calibration
        pos_weight = float(np.sqrt((y == 0).sum() / max((y == 1).sum(), 1)))
        self.model = _xgb(self.seed, pos_weight)
        self.model.fit(self._inputs(X), y, eval_set=[(self._inputs(X_val), y_val)], verbose=False)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._inputs(X))[:, 1]

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Exact TreeSHAP values from XGBoost (n, n_inputs); last column is the bias."""
        booster = self.model.get_booster()
        return booster.predict(xgb.DMatrix(self._inputs(X)), pred_contribs=True,
                               iteration_range=(0, self.model.best_iteration + 1))


class HybridDetector(XGBoostDetector):
    """XGBoost on the features plus the autoencoder's reconstruction error.

    The autoencoder contributes an 'how unusual is this?' signal learned without labels,
    which helps on fraud patterns that are rare or absent in the labelled history.
    """

    name = "hybrid_xgb_ae"

    def __init__(self, autoencoder: AutoencoderDetector, seed: int = 42):
        super().__init__(seed)
        self.autoencoder = autoencoder

    def _inputs(self, X: np.ndarray) -> np.ndarray:
        err = self.autoencoder.score(X)
        return np.column_stack([X, np.log1p(err)])
