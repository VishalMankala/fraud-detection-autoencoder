# Design notes

## Evaluation protocol

| Period | Share | Used for |
|---|---|---|
| Train | first 60% by `Time` | fitting all models (the AE and Isolation Forest see normal transactions only) |
| Validation | next 20% | XGBoost early stopping, each model's threshold, champion selection |
| Test | last 20% | reported once; never used for any decision |

**Why not a random split?** The data covers two days. A random split puts transactions from the same
cards and fraud bursts into both train and test, so the model is partly tested on things it has already
seen. A time split is pessimistic in the right way: it mimics deploying a model and scoring tomorrow.

**Why PR-AUC and not accuracy or ROC-AUC?** With 0.17% fraud, "approve everything" scores 99.83% accuracy.
ROC-AUC is also flattering, because false positives are divided by a huge number of normals. PR-AUC asks
the operational question: of the transactions I flag, how many are fraud?

**Why a confidence interval?** The test period has only about 100 frauds. A single fraud more or less
moves PR-AUC by a visible amount. A stratified bootstrap (1,000 resamples) shows how much of the gap
between two models is noise.

## Cost model

```
cost = review_cost × (#alerts) + Σ over missed frauds (amount + chargeback_fee)
```

- The threshold is searched over about 2,000 score quantiles, dense in the top tail where real
  thresholds live, and chosen on validation.
- Fraud amounts are heavy-tailed. A cost-aware threshold accepts missing some $1 frauds that would
  take dozens of false alerts to catch, while catching the expensive ones. Max-F1 treats a $1 fraud and a
  $2,000 fraud as equal.
- Limitation: the chosen threshold depends on the review cost, so the report shows the cost curve.
  In production this would be agreed with the fraud-ops team, together with a cap on daily alerts
  (analyst capacity).

## Models

| Model | Labels needed | Role |
|---|---|---|
| Isolation Forest | no | Classic unsupervised baseline |
| Autoencoder 31→20→10→6→10→20→31 | no (trained on normals) | Learns normal behaviour; score = reconstruction MSE |
| XGBoost | yes | Strong supervised baseline; `scale_pos_weight = sqrt(neg/pos)` |
| Hybrid | yes | XGBoost on features + `log1p(AE error)` |

- **AE early stopping** uses reconstruction loss on *validation normals* only. Fraud labels are never
  used to train or tune it.
- **`sqrt` class weighting**: full `neg/pos` (≈580×) over-corrects and distorts probabilities. The threshold
  is tuned anyway, so the weighting mainly helps the trees find fraud splits early.
- **Known leakage risk in the hybrid**, and how it is bounded: the AE error feature on *training*
  rows comes from an AE trained on those same normals, so it is slightly lower than on unseen data.
  Dropout and early stopping keep the gap small, and validation/test errors come from unseen rows, so the
  reported numbers are not inflated by it. The stricter fix is out-of-fold AE errors (K autoencoders),
  which costs K× training time.

## Features

- `log1p(Amount)`: amounts range from $0 to about $25k.
- `Time` is seconds since the start of capture, which means nothing on its own. It is converted to hour of
  day and encoded as `sin`/`cos`, so 23:59 sits next to 00:00.
- V1–V28 are already PCA components, so no other transformation is needed.
- `StandardScaler` is fit on normal training transactions only, so for the AE "1 unit" means one standard
  deviation of normal behaviour.

## Serving

- One folder (`artifacts/model/`) holds the scaler, the champion, its threshold, a metadata file
  (version, data fingerprint, test metrics) and a 50k-row drift reference. The API loads it once at startup.
- XGBoost is saved in its native JSON format (portable across versions) rather than pickled.
- Explanations: XGBoost's built-in `pred_contribs=True` gives exact TreeSHAP values, with no `shap`
  dependency. For the AE, the per-feature squared reconstruction error is returned.
- Input validation with Pydantic: missing features, negative amounts and wrong types return `422`.

## Monitoring

PSI with 10 quantile bins taken from the training reference:

| PSI | Meaning |
|---|---|
| < 0.10 | stable |
| 0.10–0.25 | moderate shift: investigate |
| > 0.25 | major shift: consider retraining |

Score PSI and the alert-rate change are the earliest warning signs. Feature PSI shows *what* changed.
`fraud monitor` exits with code 1 on an alert, so it can gate a scheduled job.

## What I would add next

- Out-of-fold autoencoder errors for the hybrid.
- Temporal cross-validation over several windows, instead of one split, once there is more than two days of data.
- Probability calibration (isotonic) if downstream systems consume the score as a probability.
- Model registry stages (staging → production) in MLflow with an approval step.
