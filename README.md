# PayGuard

**Explainable PaySim transaction fraud detection with tuned XGBoost, SHAP and LIME.**

PayGuard checks a single transaction or a CSV file of transactions, returns a
fraud risk score, and explains the score with the top SHAP reasons.

## What it does

- **Single transaction tab** — pick a sample transaction or type your own
  step, type, amount, sender, receiver and balances, then press
  *Check fraud risk*. The app returns a risk percentage, a Low/Medium/High
  label, and the top 3 SHAP reasons in plain language.
- **CSV upload tab** — upload a transaction CSV and see total rows, flagged
  fraud count, flagged amount, and the flagged rows table.

## Results

Final model: tuned XGBoost, threshold 0.995 selected on validation
(validation F1 0.8018 at that threshold).

Held-out test set (step-based split, evaluated once):

| Metric | Value |
|---|---:|
| Precision | 0.9887 |
| Recall | 0.7626 |
| F1 | 0.8610 |
| Balanced accuracy | 0.8813 |
| ROC-AUC | 0.9995 |
| PR-AUC | 0.9567 |

Business estimate on the test set (stated assumptions: +25% of caught fraud
amount, +5% of false-alarm amount, -100% of missed fraud amount):
expected profit **1,323,627,877.49**.

Model comparison and tuning details are in `reports/` (see
`reports/tuning_before_after.csv` and the SHAP/LIME figures).

## How it works

1. **Data** — PaySim synthetic transaction log (6,362,620 rows). The raw CSV
   is not stored in this repository.
2. **Features** — step in days, sender/receiver balance changes
   (`diff_new_old_balance`, `diff_new_old_destiny`), raw balances and amount.
   The final selected features are `step`, `oldbalance_org`,
   `newbalance_orig`, `newbalance_dest`, both balance diffs and
   `type_TRANSFER`.
3. **Split** — by step (time): train steps < 323, validation 323-376,
   test >= 377. Preprocessing (MinMaxScaler + one-hot type) is fitted on
   train+validation (temp) data only, never on test.
4. **Models** — Dummy baseline, Logistic Regression, Ridge, Linear SVM, KNN,
   Decision Tree, Random Forest, AdaBoost, LightGBM, XGBoost and MLP were
   compared on validation. XGBoost, LightGBM and Random Forest were tuned
   with randomized search; tuned XGBoost was selected as the final model.
5. **Explainability** — SHAP (global importance and single transaction) and
   LIME (single transaction) in the Kaggle notebook; the app shows the top
   3 SHAP reasons for a single check.

## Project structure

```
PayGuard/
├── app/
│   ├── main.py            # FastAPI backend (predict, CSV, health)
│   └── static/            # index.html, style.css, app.js, logo.svg
├── models/                # trained artifacts (final model, scaler, encoder, info)
├── reports/
│   ├── tuning_before_after.csv
│   └── figures/           # SHAP and LIME figures
├── requirements.txt
└── README.md
```

Training and tuning were done in Kaggle notebooks; trained artifacts are
committed under `models/` so the app can run directly.

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/nomancsediu/PayGuard.git
cd PayGuard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

## API

`POST /predict` — JSON with `step`, `type`, `amount`, `nameOrig`,
`oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`,
`newbalanceDest`. Returns fraud probability, risk percent, risk level
(Low < 30%, Medium 30-75%, High > 75%), the tuned-threshold decision and
top SHAP reasons.

`POST /predict/csv` — multipart CSV upload with the same columns. Returns
total rows, flagged count, flagged amount and flagged rows.

`GET /health` — model load status and threshold.

## Limitations

- PaySim is synthetic data; real-world performance will differ.
- The selected threshold (0.995) is conservative: it favours precision
  (0.9887) over recall (0.7626) on the test set.
- Balance-based features are strong on PaySim because fraud empties the
  sender account; this pattern may not transfer to real banking data.

## References

- Reference project structure and business framing:
  [juniorcl/transaction-fraud-detection](https://github.com/juniorcl/transaction-fraud-detection)
  (MIT License).
- PayGuard code in this repository is our own implementation for CSE431.
