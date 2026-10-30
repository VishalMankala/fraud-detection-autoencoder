"""Drift monitoring with the Population Stability Index (PSI).

Fraud labels arrive weeks later (chargebacks), so we cannot watch accuracy in real time.
We watch the *inputs* and the *score distribution* instead:

    PSI < 0.10  stable  |  0.10 - 0.25  moderate shift, investigate  |  > 0.25  major shift
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.features import engineer

WARN, ALERT = 0.10, 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI with quantile bins from the reference (equal reference mass per bin)."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def status(value: float) -> str:
    return "alert" if value > ALERT else "warn" if value > WARN else "ok"


def build_reference(df: pd.DataFrame, scores: np.ndarray, path: Path, max_rows: int = 50_000,
                    seed: int = 0) -> None:
    """Save a sample of training-time features + scores as the drift baseline."""
    ref = engineer(df).assign(score=scores)
    if len(ref) > max_rows:
        ref = ref.sample(max_rows, random_state=seed)
    ref.to_parquet(path, index=False)


def drift_report(reference: pd.DataFrame, batch: pd.DataFrame, batch_scores: np.ndarray,
                 threshold: float | None = None) -> dict:
    current = engineer(batch).assign(score=batch_scores)
    features = {c: round(psi(reference[c], current[c]), 4) for c in reference.columns}
    worst = sorted(features.items(), key=lambda kv: -kv[1])
    report = {
        "rows": int(len(batch)),
        "score_psi": features.pop("score"),
        "feature_psi": features,
        "top_drifted": [{"feature": k, "psi": v, "status": status(v)} for k, v in worst if k != "score"][:5],
        "n_features_warn": sum(WARN < v <= ALERT for v in features.values()),
        "n_features_alert": sum(v > ALERT for v in features.values()),
    }
    report["score_status"] = status(report["score_psi"])
    if threshold is not None:
        report["alert_rate"] = round(float((batch_scores >= threshold).mean()), 5)
        report["reference_alert_rate"] = round(float((reference["score"] >= threshold).mean()), 5)
    report["overall_status"] = (
        "alert" if report["score_status"] == "alert" or report["n_features_alert"] else
        "warn" if report["score_status"] == "warn" or report["n_features_warn"] else "ok"
    )
    return report


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
