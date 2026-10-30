import numpy as np
import pandas as pd
import pytest

from fraud.config import CostModel
from fraud.data import make_synthetic
from fraud.evaluation import (
    at_threshold,
    bootstrap_pr_auc,
    cost_optimal_threshold,
    ranking_metrics,
    recall_at_precision,
)
from fraud.features import engineer
from fraud.monitor import drift_report, psi

COSTS = CostModel(review_cost=5.0, chargeback_fee=15.0)


def test_cost_model_by_hand():
    y = [1, 1, 0, 0]
    flagged = [1, 0, 1, 0]
    amounts = [100.0, 40.0, 10.0, 10.0]
    # 2 alerts x $5 + missed fraud ($40 + $15 fee)
    assert COSTS.total(y, flagged, amounts) == pytest.approx(65.0)


def test_cost_optimal_threshold_flags_only_worthwhile_cases():
    # Two big frauds at the top, then a tiny fraud below many normals.
    scores = np.array([0.99, 0.98, 0.50, *[0.6] * 20, *[0.1] * 100])
    y = np.array([1, 1, 1, *[0] * 20, *[0] * 100])
    amounts = np.array([500.0, 300.0, 1.0, *[50.0] * 20, *[50.0] * 100])
    best = cost_optimal_threshold(scores, y, amounts, COSTS)
    # Catching the $1 fraud would need 21 extra alerts ($105) to save $16: not worth it.
    assert best.alerts == 2 and best.frauds_caught == 2
    assert best.cost == pytest.approx(2 * 5 + 1 + 15)


def test_at_threshold_counts():
    r = at_threshold([0.9, 0.8, 0.1], [1, 0, 1], [10, 10, 10], 0.5, COSTS)
    assert (r.alerts, r.frauds_caught, r.frauds_total) == (2, 1, 2)
    assert r.precision == 0.5 and r.recall == 0.5


def test_ranking_metrics_and_ci():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50), np.zeros(950)]
    scores = y * 2 + rng.normal(0, 1, 1000)
    m = ranking_metrics(scores, y)
    assert 0.5 < m["pr_auc"] < 1 and m["roc_auc"] > 0.85
    lo, hi = bootstrap_pr_auc(scores, y, n_boot=200)
    assert lo < m["pr_auc"] < hi
    assert recall_at_precision(scores, y, 1.01) == 0.0


def test_psi_detects_shift_but_not_noise():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 5_000)) < 0.02
    assert psi(ref, rng.normal(1.0, 1, 5_000)) > 0.25
    assert psi(np.zeros(100), np.ones(100)) == 0.0  # constant reference


def test_drift_report_flags_a_shifted_batch():
    ref_df = make_synthetic(20_000, seed=1)
    ref = engineer(ref_df).assign(score=np.random.default_rng(0).random(len(ref_df)))
    same = make_synthetic(5_000, seed=2)
    shifted = same.assign(Amount=same["Amount"] * 20, V14=same["V14"] + 3)

    ok = drift_report(ref, same, np.random.default_rng(1).random(len(same)), threshold=0.9)
    bad = drift_report(ref, shifted, np.random.default_rng(1).random(len(shifted)) ** 0.2, threshold=0.9)

    assert ok["overall_status"] == "ok"
    assert bad["overall_status"] == "alert"
    assert {d["feature"] for d in bad["top_drifted"][:2]} == {"log_amount", "V14"}
    assert bad["alert_rate"] > ok["alert_rate"]
    assert isinstance(pd.Series(bad["feature_psi"]).sum(), float)
