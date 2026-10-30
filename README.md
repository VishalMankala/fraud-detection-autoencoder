# Cost-Aware Credit Card Fraud Detection

[![CI](https://github.com/VishalMankala/fraud-detection-autoencoder/actions/workflows/ci.yml/badge.svg)](https://github.com/VishalMankala/fraud-detection-autoencoder/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-autoencoder-EE4C2C)
![XGBoost](https://img.shields.io/badge/XGBoost-TreeSHAP-189fdd)
![FastAPI](https://img.shields.io/badge/FastAPI-served-009688)
![MLflow](https://img.shields.io/badge/MLflow-tracked-0194E2)

Most fraud notebooks stop at "the model has 0.99 accuracy". This project answers the question a bank
actually asks: **which transactions should we send to an analyst, and how much money does that save?**

It compares an unsupervised **PyTorch autoencoder** (trained only on normal transactions) with Isolation
Forest, supervised XGBoost, and a **hybrid** model (XGBoost plus the autoencoder's reconstruction error).
Each model's alert threshold is set to **minimize dollar cost**. Everything is evaluated on the **most
recent** transactions, and the chosen model is served by a FastAPI service with per-decision
explanations and drift monitoring.

```mermaid
flowchart LR
    D[(284,807 transactions<br/>492 frauds)] --> S{Chronological split}
    S -->|first 60%| TR[Train]
    S -->|next 20%| VA[Validation<br/>threshold + model choice]
    S -->|last 20%| TE[Test<br/>reported once]
    TR --> AE[Autoencoder<br/>normal-only]
    TR --> IF[Isolation Forest]
    TR --> XG[XGBoost]
    AE -->|reconstruction error| HY[Hybrid XGB+AE]
    TR --> HY
    AE & IF & XG & HY --> TH[Cost-optimal threshold<br/>per model on validation]
    TH --> CH[Champion =<br/>lowest validation $ cost]
    CH --> API[FastAPI /score<br/>+ SHAP reasons]
    CH --> MON[PSI drift monitor]
    CH --> ML[(MLflow)]
```

## Results

> Produced on the real dataset by the **Train on real data** workflow (Actions tab → *Run workflow*).
> Will be filled in from that run's report. CI only trains on synthetic data to test the code.

| Model | PR-AUC (95% CI) | Recall @ 80% precision | Test cost | Saved vs. no model |
|---|---|---:|---:|---:|
| Isolation Forest | _pending_ | | | |
| Autoencoder | _pending_ | | | |
| XGBoost | _pending_ | | | |
| Hybrid XGB + AE | _pending_ | | | |

## Why this project is different

**1. Evaluated on the future, not a random shuffle.** Transactions are split by time: train on the first 60%,
tune on the next 20%, and report on the last 20%. A random split mixes later transactions into training,
which inflates scores. A production model only ever scores transactions that haven't happened yet.

**2. The threshold is a business decision.** Each alert costs an analyst review ($5 by default). Each missed
fraud costs the transaction amount plus a $15 chargeback fee. The threshold that minimizes total cost on
validation is used. The report also shows the cost of the common "max-F1" threshold for comparison.
Costs are configurable through `REVIEW_COST` and `CHARGEBACK_FEE`.

**3. No peeking.** The champion is chosen by **validation** cost. The test period is scored once and
reported, with a bootstrap 95% CI on PR-AUC. With only about 100 test frauds, that interval is wide, and the
report says so.

**4. Labels arrive late, so it uses an unsupervised signal too.** Chargebacks take weeks. The autoencoder
learns "normal" without any fraud labels. In the hybrid model, its reconstruction error becomes a feature
that helps XGBoost on fraud patterns that are rare in the labelled history.

**5. Every decision is explainable.** `/score` returns the top reasons: exact TreeSHAP values from XGBoost, or
per-feature reconstruction error for the autoencoder.

**6. It's monitored.** The Population Stability Index (PSI) is computed for every feature and for the score
distribution against a training baseline (`fraud monitor` CLI or `POST /drift`), because accuracy can't be
measured until labels arrive.

## Quickstart

```bash
make install                 # CPU PyTorch + package
make demo                    # synthetic data, offline, ~1 min
make train                   # real dataset (downloads ~150 MB on first run)
make serve                   # http://localhost:8000/docs
make score                   # curl the example transaction
make mlflow                  # compare runs at http://localhost:5000
```

Or with Docker:

```bash
docker compose run --rm train            # trains on the real data, writes ./artifacts
docker compose up -d api mlflow
```

### API

```bash
curl -X POST localhost:8000/score -H 'Content-Type: application/json' -d @examples/transaction.json
```
```json
{
  "fraud_score": 0.93,
  "decision": "review",
  "threshold": 0.41,
  "model_version": "1.0.0+20261030...",
  "reasons": [{"feature": "V14", "shap": 2.81}, {"feature": "V4", "shap": 1.12}, {"feature": "V12", "shap": 0.9}]
}
```
(Values shown are illustrative.) Endpoints: `GET /health` · `POST /score` · `POST /score/batch` (≤1,000) ·
`POST /drift` (≥100 transactions). Every response includes an `X-Process-Time-Ms` header.

## Project layout

```
src/fraud/
  data.py          load + validate + chronological split; synthetic data for tests
  features.py      log amount, cyclic hour-of-day, scaler fit on normal transactions
  autoencoder.py   PyTorch AE, normal-only training, early stopping
  models.py        Isolation Forest, XGBoost (TreeSHAP), Hybrid XGB + AE error
  evaluation.py    PR-AUC, bootstrap CI, recall@precision, dollar-cost thresholds
  train.py         train -> compare -> select on validation -> report -> MLflow
  bundle.py        deployable model folder (features + champion + threshold)
  api.py           FastAPI service
  monitor.py       PSI drift report
tests/             23 tests: data, features, costs, AE, training run, bundle, API, drift
```

Design notes and trade-offs: [docs/DESIGN.md](docs/DESIGN.md).

Dataset: [ULB Machine Learning Group, Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(Dal Pozzolo et al., 2015). Downloaded from the public TensorFlow mirror.
