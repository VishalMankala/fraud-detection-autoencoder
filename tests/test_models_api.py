import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score

from fraud.autoencoder import AEConfig, AutoencoderDetector
from fraud.bundle import FraudModel
from fraud.data import RAW_COLUMNS, TARGET
from fraud.features import FeatureBuilder

MODELS = {"isolation_forest", "autoencoder", "xgboost", "hybrid_xgb_ae"}


def test_autoencoder_scores_frauds_higher_and_round_trips(tmp_path, synthetic):
    y = synthetic[TARGET].to_numpy()
    X = FeatureBuilder().fit(synthetic, y).transform(synthetic)
    ae = AutoencoderDetector(AEConfig(input_dim=X.shape[1], epochs=5, seed=0))
    ae.fit(X[y == 0][:15_000], X[y == 0][15_000:20_000])

    assert ae.history[-1]["train_loss"] < ae.history[0]["train_loss"]
    s = ae.score(X)
    assert roc_auc_score(y, s) > 0.75  # learned without a single fraud label

    ae.save(tmp_path / "ae.pt")
    np.testing.assert_allclose(AutoencoderDetector.load(tmp_path / "ae.pt").score(X[:100]), s[:100], rtol=1e-5)


def test_training_run_produces_complete_summary(trained):
    settings, summary = trained
    assert set(summary["models"]) == MODELS
    assert summary["champion"] in MODELS
    champ = summary["models"][summary["champion"]]
    # champion was chosen on validation cost, never on test
    assert champ["val"]["cost"] == min(m["val"]["cost"] for m in summary["models"].values())
    assert summary["champion_test_savings"] > 0
    for f in ("report.md", "metrics.json", "pr_curves.png", "cost_curve.png"):
        assert (settings.reports_dir / f).exists()
    json.loads((settings.reports_dir / "metrics.json").read_text())


def test_bundle_reload_gives_identical_scores(trained, synthetic):
    settings, summary = trained
    model = FraudModel.load(settings.model_dir)
    assert model.meta["detector"] == summary["champion"]
    sample = synthetic.tail(200)
    s1 = model.scores(sample)
    s2 = FraudModel.load(settings.model_dir).scores(sample)
    np.testing.assert_allclose(s1, s2)
    preds = model.predict(sample.head(5))
    assert len(preds) == 5 and all(isinstance(p.flagged, bool) for p in preds)


@pytest.fixture(scope="module")
def client(trained, synthetic):
    settings, _ = trained
    import os

    os.environ["MODEL_DIR"] = str(settings.model_dir)
    from fraud.api import app

    with TestClient(app) as c:
        yield c


def _txn(row) -> dict:
    return {c: float(row[c]) for c in RAW_COLUMNS}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["detector"] in MODELS


def test_score_fraud_vs_normal(client, synthetic):
    fraud = synthetic[synthetic[TARGET] == 1].iloc[-1]
    r = client.post("/score", json=_txn(fraud))
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"review", "approve"}
    assert 0 <= body["fraud_score"]
    assert "X-Process-Time-Ms" in r.headers


def test_score_rejects_invalid_input(client, synthetic):
    bad = _txn(synthetic.iloc[0]) | {"Amount": -5}
    assert client.post("/score", json=bad).status_code == 422
    missing = {k: v for k, v in _txn(synthetic.iloc[0]).items() if k != "V7"}
    assert client.post("/score", json=missing).status_code == 422


def test_batch_and_drift(client, synthetic):
    txns = [_txn(r) for _, r in synthetic.tail(300).iterrows()]
    scored = client.post("/score/batch", json={"transactions": txns}).json()
    assert len(scored) == 300
    drift = client.post("/drift", json={"transactions": txns}).json()
    assert drift["overall_status"] in {"ok", "warn", "alert"}
    assert client.post("/drift", json={"transactions": txns[:10]}).status_code == 422
