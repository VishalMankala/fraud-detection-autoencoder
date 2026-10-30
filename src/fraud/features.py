"""Feature engineering shared by training, the API and drift monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fraud.data import V_COLS

FEATURES = [*V_COLS, "log_amount", "hour_sin", "hour_cos"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Raw columns -> model features.

    * Amount is heavy-tailed (0 to 25k), so log1p.
    * Time is seconds since the start of the capture; only the time *of day* carries
      signal, and 23:59 must sit next to 00:00, so encode the hour on a circle.
    """
    hour = (df["Time"].to_numpy(dtype=float) / 3600.0) % 24
    out = df[V_COLS].astype("float64").copy()
    out["log_amount"] = np.log1p(df["Amount"].to_numpy(dtype=float))
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out[FEATURES]


class FeatureBuilder:
    """engineer() + StandardScaler fitted on *normal* training transactions only.

    Fitting on normals means a fraud's distance from 'typical behaviour' is measured in
    units of normal variation, which is what the autoencoder learns to reconstruct.
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()

    def fit(self, df: pd.DataFrame, y: np.ndarray | None = None) -> FeatureBuilder:
        X = engineer(df)
        if y is not None:
            X = X[np.asarray(y) == 0]
        self.scaler.fit(X.to_numpy())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(engineer(df).to_numpy()).astype(np.float32)

    @property
    def feature_names(self) -> list[str]:
        return list(FEATURES)
