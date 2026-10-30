"""Train, compare and select a fraud model; write the report; log everything to MLflow.

Selection protocol (no peeking at test):
  1. Fit every model on the training period.
  2. On the validation period, pick each model's cost-minimizing threshold.
  3. Champion = lowest validation cost.
  4. Report everything on the untouched test period, the most recent transactions.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fraud import __version__
from fraud.autoencoder import AEConfig, AutoencoderDetector
from fraud.bundle import FraudModel
from fraud.config import Settings
from fraud.data import TARGET, chronological_split, fingerprint
from fraud.evaluation import (
    at_threshold,
    bootstrap_pr_auc,
    cost_optimal_threshold,
    f1_optimal_threshold,
    ranking_metrics,
)
from fraud.features import FeatureBuilder
from fraud.models import HybridDetector, IsolationForestDetector, XGBoostDetector
from fraud.monitor import build_reference
from fraud.report import write_report

log = logging.getLogger(__name__)


def train_detectors(Xtr, ytr, Xva, yva, settings: Settings) -> dict:
    timings = {}
    t = time.perf_counter()
    ae = AutoencoderDetector(AEConfig(input_dim=Xtr.shape[1], epochs=settings.ae_epochs,
                                      seed=settings.seed))
    ae.fit(Xtr[ytr == 0], Xva[yva == 0])  # normal-only: no labels needed
    timings["autoencoder"] = time.perf_counter() - t

    t = time.perf_counter()
    iforest = IsolationForestDetector(settings.seed).fit(Xtr[ytr == 0])
    timings["isolation_forest"] = time.perf_counter() - t

    t = time.perf_counter()
    xgbd = XGBoostDetector(settings.seed).fit(Xtr, ytr, Xva, yva)
    timings["xgboost"] = time.perf_counter() - t

    t = time.perf_counter()
    hybrid = HybridDetector(ae, settings.seed).fit(Xtr, ytr, Xva, yva)
    timings["hybrid_xgb_ae"] = time.perf_counter() - t + timings["autoencoder"]

    detectors = {d.name: d for d in (iforest, ae, xgbd, hybrid)}
    return {"detectors": detectors, "train_seconds": {k: round(v, 2) for k, v in timings.items()}}


def evaluate(detectors: dict, Xva, yva, amt_va, Xte, yte, amt_te, settings: Settings,
             n_boot: int) -> tuple[dict, dict]:
    results, test_scores = {}, {}
    for name, det in detectors.items():
        s_va, s_te = det.score(Xva), det.score(Xte)
        best = cost_optimal_threshold(s_va, yva, amt_va, settings.costs)
        f1_thr = f1_optimal_threshold(s_va, yva)
        lo, hi = bootstrap_pr_auc(s_te, yte, n_boot=n_boot, seed=settings.seed)
        results[name] = {
            "threshold": best.threshold,
            "val": {**ranking_metrics(s_va, yva), "cost": best.cost},
            "test": {**ranking_metrics(s_te, yte), "pr_auc_ci95": [lo, hi]},
            "test_at_cost_threshold": at_threshold(s_te, yte, amt_te, best.threshold, settings.costs).as_dict(),
            "test_at_f1_threshold": at_threshold(s_te, yte, amt_te, f1_thr, settings.costs).as_dict(),
        }
        test_scores[name] = s_te
    return results, test_scores


def run(df: pd.DataFrame, settings: Settings | None = None, n_boot: int = 1000,
        data_source: str = "creditcard.csv", log_mlflow: bool = True) -> dict:
    settings = settings or Settings()
    started = time.perf_counter()
    split = chronological_split(df, settings.train_frac, settings.val_frac)
    log.info("split: %s", split.describe())

    fb = FeatureBuilder().fit(split.train, split.train[TARGET].to_numpy())
    Xtr, Xva, Xte = (fb.transform(p) for p in (split.train, split.val, split.test))
    ytr, yva, yte = (p[TARGET].to_numpy() for p in (split.train, split.val, split.test))
    amt_va, amt_te = split.val["Amount"].to_numpy(), split.test["Amount"].to_numpy()

    trained = train_detectors(Xtr, ytr, Xva, yva, settings)
    detectors = trained["detectors"]
    results, test_scores = evaluate(detectors, Xva, yva, amt_va, Xte, yte, amt_te, settings, n_boot)

    champion = min(results, key=lambda k: results[k]["val"]["cost"])
    costs = settings.costs
    no_model = costs.total(yte, np.zeros_like(yte), amt_te)
    champ_test = results[champion]["test_at_cost_threshold"]
    summary = {
        "version": f"{__version__}+{datetime.now(UTC):%Y%m%d%H%M%S}",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_source": data_source,
        "data_fingerprint": fingerprint(df),
        "split": split.describe(),
        "costs": {"review_cost": costs.review_cost, "chargeback_fee": costs.chargeback_fee},
        "champion": champion,
        "selection_rule": "lowest validation cost at each model's cost-optimal threshold",
        "baselines_test": {"no_model_cost": no_model,
                           "flag_everything_cost": costs.total(yte, np.ones_like(yte), amt_te)},
        "champion_test_savings": no_model - champ_test["cost"],
        "champion_test_savings_pct": (no_model - champ_test["cost"]) / no_model if no_model else 0.0,
        "train_seconds": trained["train_seconds"],
        "models": results,
    }

    # ---- artifacts ---------------------------------------------------------------
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    model = FraudModel(fb, detectors[champion], results[champion]["threshold"],
                       {"version": summary["version"], "trained_at": summary["trained_at"],
                        "data_fingerprint": summary["data_fingerprint"],
                        "test_metrics": results[champion]["test"]})
    model.save(settings.model_dir)
    build_reference(split.train, detectors[champion].score(Xtr), settings.model_dir / "reference.parquet",
                    seed=settings.seed)
    (settings.reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    write_report(summary, yte, test_scores, settings.reports_dir,
                 cost_curve=(detectors[champion].score(Xva), yva, amt_va), costs=costs)
    summary["total_seconds"] = round(time.perf_counter() - started, 1)

    if log_mlflow:
        _log_mlflow(summary, settings)
    return summary


def _log_mlflow(summary: dict, settings: Settings) -> None:
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed; skipping experiment tracking")
        return
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment(settings.experiment)
    with mlflow.start_run(run_name=f"champion={summary['champion']}"):
        mlflow.set_tags({"champion": summary["champion"], "data_fingerprint": summary["data_fingerprint"],
                         "data_source": summary["data_source"]})
        mlflow.log_params({**summary["costs"], "seed": settings.seed, "ae_epochs": settings.ae_epochs,
                           "train_rows": summary["split"]["train"]["rows"],
                           "test_frauds": summary["split"]["test"]["frauds"]})
        for name, r in summary["models"].items():
            mlflow.log_metrics({
                f"{name}.val_cost": r["val"]["cost"],
                f"{name}.test_pr_auc": r["test"]["pr_auc"],
                f"{name}.test_roc_auc": r["test"]["roc_auc"],
                f"{name}.test_cost": r["test_at_cost_threshold"]["cost"],
                f"{name}.test_recall": r["test_at_cost_threshold"]["recall"],
                f"{name}.test_precision": r["test_at_cost_threshold"]["precision"],
            })
        mlflow.log_metric("champion_test_savings", summary["champion_test_savings"])
        mlflow.log_artifacts(str(settings.reports_dir), artifact_path="reports")
        mlflow.log_artifacts(str(settings.model_dir), artifact_path="model")


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text())
