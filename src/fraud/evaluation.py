"""Metrics that reflect the business problem: ranking quality (PR-AUC) and dollars."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fraud.config import CostModel


@dataclass
class ThresholdResult:
    threshold: float
    cost: float
    precision: float
    recall: float
    alerts: int
    frauds_caught: int
    frauds_total: int
    fraud_dollars_caught: float
    fraud_dollars_total: float

    def as_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def candidate_thresholds(scores: np.ndarray, max_candidates: int = 2000) -> np.ndarray:
    """Thresholds at score quantiles, dense in the top tail where decisions happen."""
    qs = np.unique(np.concatenate([
        np.linspace(0.0, 0.99, 200),
        1 - np.geomspace(1e-2, 1e-5, max_candidates - 200),
    ]))
    return np.unique(np.quantile(scores, qs))


def at_threshold(scores, y, amounts, threshold: float, costs: CostModel) -> ThresholdResult:
    y = np.asarray(y).astype(bool)
    amounts = np.asarray(amounts, dtype=float)
    flagged = np.asarray(scores) >= threshold
    tp = int((flagged & y).sum())
    return ThresholdResult(
        threshold=float(threshold),
        cost=costs.total(y, flagged, amounts),
        precision=tp / flagged.sum() if flagged.sum() else 0.0,
        recall=tp / y.sum() if y.sum() else 0.0,
        alerts=int(flagged.sum()),
        frauds_caught=tp,
        frauds_total=int(y.sum()),
        fraud_dollars_caught=float(amounts[flagged & y].sum()),
        fraud_dollars_total=float(amounts[y].sum()),
    )


def cost_optimal_threshold(scores, y, amounts, costs: CostModel) -> ThresholdResult:
    """Pick the threshold minimizing total dollar cost (on validation data)."""
    results = [at_threshold(scores, y, amounts, t, costs) for t in candidate_thresholds(scores)]
    return min(results, key=lambda r: (r.cost, -r.threshold))


def f1_optimal_threshold(scores, y) -> float:
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def recall_at_precision(scores, y, min_precision: float) -> float:
    p, r, _ = precision_recall_curve(y, scores)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def ranking_metrics(scores, y) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "recall_at_p50": recall_at_precision(scores, y, 0.5),
        "recall_at_p80": recall_at_precision(scores, y, 0.8),
    }


def bootstrap_pr_auc(scores, y, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI for PR-AUC. With ~100 test frauds this interval is wide, and we report it."""
    rng = np.random.default_rng(seed)
    scores, y = np.asarray(scores), np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(average_precision_score(y[idx], scores[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
