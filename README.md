<div align="center">

# PayGuard

**Explainable PaySim transaction fraud detection with tuned XGBoost, SHAP and LIME.**

<p>
  <img src="https://img.shields.io/badge/status-working%20prototype-brightgreen" alt="Status: working prototype">
  <img src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-final%20model-informational" alt="XGBoost final model">
  <img src="https://img.shields.io/badge/FastAPI-app-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/course-CSE431-informational" alt="CSE431 Machine Learning">
</p>

<p>
  <a href="#problem-statement">Problem Statement</a> -
  <a href="#what-it-does">What it does</a> -
  <a href="#results">Results</a> -
  <a href="#how-it-works">How it works</a> -
  <a href="#quickstart">Quickstart</a> -
  <a href="#docker">Docker</a> -
  <a href="#api">API</a> -
  <a href="#explainability">Explainability</a> -
  <a href="#limitations-and-future-work">Limitations</a>
</p>

</div>

---

Fraud in mobile payment transactions is costly: a fraudulent TRANSFER or
CASH_OUT can empty a customer account in minutes.

**PayGuard** reads a transaction, predicts its fraud risk, and explains the
decision with the features that pushed the score up or down.

## Problem Statement

Mobile payment fraud can drain a customer account in one TRANSFER followed
by a CASH_OUT. A detection system must flag the transaction **before** the
money leaves, using only information available at transaction time.

This project uses the PaySim synthetic transaction log
(6,362,620 transactions, 8,213 fraud = 0.1291%) and answers three questions:

1. **Can fraud be detected from transaction-time information alone?**
   Features are limited to step/time, type, amount, sender and receiver
   balances, and balance changes. No post-transaction flag is used.
2. **Which signals actually matter?**
   Single features are weak (the strongest correlation with fraud is only
   0.077 for amount), so the model must combine several weak signals:
   transaction type, amount, account balances and balance changes.
3. **What is it worth in money terms?**
   Under the business model used here — the company receives 25% of each
   correctly caught fraud amount, 5% of each false-alarm amount, and returns
   100% of each missed fraud amount — a good detector is profitable only if
   it catches large fraud amounts while keeping false alarms low.

Key difficulties: extreme class imbalance (fraud is 0.1291% of rows),
fraud occurring only in TRANSFER and CASH_OUT, and fraud concentration
changing over time, which is why the data is split by step instead of randomly.

PayGuard's goal is a simple two-tab app: check one transaction or upload a
CSV, and get a risk score with plain-language reasons.

## What it does

| Tab | Input | Output |
| --- | --- | --- |
| **Single transaction** | Sample transaction or your own step, type, amount, sender, receiver and balances | Risk percentage, Low / Medium / High label, top 3 SHAP reasons in plain language |
| **CSV upload** | A CSV file with the same transaction columns | Total rows, flagged fraud count, flagged amount, flagged rows table |

Risk bands: **Low** below 30%, **Medium** 30-75%, **High** above 75%.
The final decision uses the tuned threshold **0.995**.

## Results

All numbers below come from real runs. The final model is tuned XGBoost.

### Final model on held-out test data

| Metric | Value |
| --- | ---: |
| Precision | **0.9887** |
| Recall | 0.7626 |
| F1 | **0.8610** |
| Balanced accuracy | 0.8813 |
| Kappa | 0.8605 |
| ROC-AUC | 0.9995 |
| PR-AUC | 0.9567 |

Business estimate on the test set, with the stated assumptions
(+25% of caught fraud amount, +5% of false-alarm amount, -100% of missed
fraud amount): expected profit **1,323,627,877.49**.

### Model comparison (validation F1, 11 models including Dummy baseline)

| Model | Balanced Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.852 | 0.988 | 0.704 | 0.822 |
| XGBoost | 0.853 | 0.953 | 0.707 | 0.812 |
| Decision Tree (extra) | 0.893 | 0.626 | 0.786 | 0.697 |
| LightGBM | 0.788 | 0.800 | 0.575 | 0.669 |
| AdaBoost (extra) | 0.649 | 0.885 | 0.298 | 0.446 |
| MLP (extra) | 0.739 | 0.247 | 0.479 | 0.326 |
| Linear SVM (extra) | 0.596 | 1.000 | 0.193 | 0.324 |
| KNN | 0.758 | 0.059 | 0.521 | 0.106 |
| Ridge (extra) | 0.527 | 1.000 | 0.054 | 0.103 |
| Logistic Regression | 0.500 | 0.000 | 0.000 | 0.000 |
| Dummy | 0.500 | 0.000 | 0.000 | 0.000 |

After tuning (RandomizedSearchCV with TimeSeriesSplit on undersampled temp
data), tuned XGBoost reached validation F1 **0.8018** at threshold 0.995.
See `reports/tuning_before_after.csv` for the default-vs-tuned comparison.

## How it works

1. **Data**: PaySim synthetic transaction log, 6,362,620 rows, fraud rate
   0.1291% (8,213 fraud rows). All transaction types are used.
2. **Features**: step in days/weeks, sender and receiver balance changes
   (`diff_new_old_balance`, `diff_new_old_destiny`), account prefixes, plus
   raw step, amount and balances. Final selected features:
   `step`, `oldbalance_org`, `newbalance_orig`, `newbalance_dest`, both
   balance diffs and `type_TRANSFER`. The flagged-fraud column is never used.
3. **Split**: by step (time), about 70% train / 15% validation / 15% test,
   with `random_state=42` elsewhere. No step appears in two splits.
4. **Preprocessing**: MinMaxScaler on numeric columns and one-hot encoding
   of type, fitted on temp (train + validation) data only — never on test.
5. **Models**: 11 models compared on validation. Legitimate training rows
   are undersampled (10:1) for CPU-heavy models; validation/test untouched.
6. **Tuning and final model**: RandomizedSearchCV + TimeSeriesSplit for
   XGBoost, LightGBM and Random Forest. Tuned XGBoost was selected following
   the reference project, its threshold (0.995) was chosen on validation,
   and the test set was evaluated once. Saved with joblib.
7. **Explainability**: SHAP global importance, SHAP single-transaction
   reasons, and LIME for a single transaction.
8. **App** (`app/main.py`): FastAPI with `/predict`, `/predict/csv` and
   `/health`, plus a small two-tab web page.

## Project structure

```
PayGuard/
├── app/
│   ├── main.py              # FastAPI app (predict, CSV upload, health)
│   └── static/              # index.html, style.css, app.js, logo.svg
├── models/                  # trained artifacts (committed so the app runs)
│   ├── final_model_xgb.joblib
│   ├── minmaxscaler.joblib
│   ├── onehotencoder.joblib
│   └── artifact_info.joblib
├── reports/
│   ├── tuning_before_after.csv
│   └── figures/             # SHAP summary, SHAP single, LIME figures
├── tests/                   # pytest API tests
├── docs/                    # problem statement, proposal, notebook links
├── Dockerfile
├── docker-compose.yml
├── requirements.txt         # development dependencies
├── requirements-runtime.txt # lean server dependencies (Docker)
└── README.md
```

Training, tuning and evaluation were done in Kaggle notebooks. The trained
artifacts are committed under `models/` so the app runs directly.

## Datasets

| Dataset | Size | Use |
| --- | --- | --- |
| PaySim transaction log | 6,362,620 transactions (fraud 8,213, 0.1291%) | Training, validation, testing |

Raw data is not stored in this repository. The CSV is publicly available as
the PaySim dataset on Kaggle.

## Quickstart

Requires Python 3.13 (or 3.10+).

```bash
git clone https://github.com/nomancsediu/PayGuard.git
cd PayGuard

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. The app loads the committed artifacts from
`models/` at startup.

## Docker

```bash
docker compose up -d --build
```

The app runs on port 8000. `models/` is mounted read-only, so a new model
file is picked up without rebuilding the image. For a plain Docker run
without compose:

```bash
docker build -t payguard .
docker run -p 8000:8000 payguard
```

## API

`POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"step": 1, "type": "TRANSFER", "amount": 181.0,
       "nameOrig": "C1305486145", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
       "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}'
```

```json
{
  "fraud_probability": 0.9917,
  "risk_percent": 99.17,
  "risk_level": "High",
  "is_fraud": false,
  "threshold": 0.995,
  "top_reasons": [
    {"feature": "cat__type_TRANSFER", "shap_value": 3.528, "direction": "increases risk"}
  ]
}
```

`POST /predict/csv` accepts a multipart CSV upload with the same transaction
columns and returns total rows, flagged count, flagged amount and flagged rows.

`GET /health` returns model load status and the decision threshold.

Input is validated with Pydantic: step and transaction type must be valid,
amount and balances must be non-negative, and names must not be blank.
Interactive docs are at `/docs`.

## Tests

```bash
python -m pytest tests -q
```

7 tests cover the API: health check, home page, single-transaction
prediction (fraud and legitimate samples), invalid input rejection, CSV
prediction, and missing-column rejection.

## Explainability

- **SHAP global**: `reports/figures/shap_summary.png`
- **SHAP single transaction**: `reports/figures/shap_single.png`
  (top reasons in the app UI are shown in plain language)
- **LIME single transaction**: `reports/figures/lime_single.png`

For the explained fraud transaction, the strongest SHAP reason was
`diff_new_old_balance`: fraud empties the sender account, unlike normal
transactions where the balance change equals the transaction amount pattern.

## Limitations and future work

- PaySim is synthetic data, so real-world performance will differ.
- The selected threshold (0.995) is conservative: precision is high
  (0.9887) but recall is lower (0.7626) on the test set.
- Balance-based features are strong on PaySim because fraud drains the
  sender account; this pattern may not transfer to real banking data.
- The app checks transactions supplied by the user; it is not connected to
  a live bank feed.
- Future: threshold selection by business profit instead of F1, live
  deployment hardening, and periodic retraining on fresh data.

## References

- PayGuard implementation in this repository is our own work for CSE431.

## Team

CSE431 Machine Learning, Fall 2026, Daffodil International University.
