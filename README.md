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

Real ULB dataset (284,807 transactions, 492 frauds), trained and evaluated by the **Train on real data**
workflow. Test period = the most recent **56,962 transactions (75 frauds)**, never used for any decision.
Costs: $5 per reviewed alert; a missed fraud costs its amount + a $15 chargeback fee.

**Ranking quality (test period)**

| Model | PR-AUC (95% CI) | ROC-AUC | Recall @ 80% precision |
|---|---|---:|---:|
| Isolation Forest (unsupervised) | 0.085 (0.064–0.118) | 0.955 | 0.00 |
| Autoencoder (unsupervised) | 0.139 (0.104–0.193) | 0.948 | 0.00 |
| XGBoost (supervised) | **0.789** (0.701–0.869) | 0.987 | 0.77 |
| Hybrid: XGBoost + AE error | 0.759 (0.654–0.856) | 0.986 | 0.76 |

**Business impact at each model's cost-optimal threshold (test period).** Approving everything costs **$8,854**.

| Model | Alerts | Frauds caught | Precision | Total cost | Saved vs no model |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 367 | 41/75 | 0.11 | $6,764 | $2,090 (24%) |
| Autoencoder | 282 | 42/75 | 0.15 | $5,323 | $3,532 (40%) |
| XGBoost | 71 | 58/75 | 0.82 | $3,011 | $5,843 (66%) |
| **Hybrid (selected on validation)** | 63 | 54/75 | **0.86** | $3,318 | **$5,536 (63%)** |

![Fraud cost on the test period by model: $8,854 with no model, $3,318 with the selected hybrid](docs/cost_by_model.png)

**What the results say**

- **Labels matter most.** With labelled history available, supervised XGBoost beats both unsupervised
  detectors by a wide margin (PR-AUC 0.79 vs 0.14). The autoencoder is still ~1.6x better than Isolation
  Forest, and it is the right tool *before* chargeback labels arrive.
- **The selection rule was followed, even when it lost.** The hybrid had the lowest *validation* cost, so it
  was chosen. On the test period, plain XGBoost came out slightly cheaper ($3,011 vs $3,318), but the PR-AUC
  intervals overlap heavily. With 75 test frauds, the two models are statistically indistinguishable.
  Re-picking the model after looking at the test set would leak information, so the choice was not changed.
- **The threshold is worth money.** For the selected model, the usual max-F1 threshold costs $3,610 on the
  test period vs $3,318 for the cost-optimal one (8% less).

## Why this project is different

**1. Evaluated on the future, not a random shuffle.** Transactions are split by time: train on the first 60%,
tune on the next 20%, and report on the last 20%. A random split mixes later transactions into training,
which inflates scores. A production model only ever scores transactions that haven't happened yet.

**2. The threshold is a business decision.** Each alert costs an analyst review ($5 by default). Each missed
fraud costs the transaction amount plus a $15 chargeback fee. The threshold that minimizes total cost on
validation is used. The report also shows the cost of the common "max-F1" threshold for comparison.
Costs are configurable through `REVIEW_COST` and `CHARGEBACK_FEE`.

**3. No peeking.** The champion is chosen by **validation** cost. The test period is scored once and
reported, with a bootstrap 95% CI on PR-AUC. With only 75 test frauds, that interval is wide, and the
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
