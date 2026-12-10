# Project Proposal

## PayGuard: Explainable Transaction Fraud Detection for Mobile Payments

### 1. Problem Statement

Mobile payment fraud can drain a customer account through a TRANSFER
transaction followed by a CASH_OUT. A detection system must identify the
fraudulent transaction before the money leaves the account, using only
information available at transaction time.

This is difficult for three reasons. First, fraud is extremely rare:
in the PaySim synthetic transaction log used in this project, only
8,213 of 6,362,620 transactions (0.1291%) are fraudulent, so a model can
appear accurate by predicting almost everything as legitimate while
missing nearly all fraud. Second, no single signal is strong enough:
the strongest correlation between any allowed feature and fraud is only
0.077 (transaction amount), and fraud and legitimate transactions overlap
heavily in amount, time and account balances. Third, fraud is concentrated
in later steps of the simulation, so a random split would leak future
information into training and give over-optimistic results.

Under the business model considered in this project, the detection company
receives 25% of the amount of each correctly caught fraud transaction,
5% of the amount of each false alarm, and must return 100% of the amount
of each missed fraud transaction. The system must therefore catch large
fraud amounts while keeping false alarms low.

### 2. Objectives

1. Detect fraudulent PaySim transactions using only transaction-time
   information: step/time, transaction type, amount, sender and receiver
   balances, and balance changes.
2. Compare at least eight machine learning models on a held-out validation
   set using precision, recall, F1, balanced accuracy, ROC-AUC and PR-AUC.
3. Tune the three strongest model families (XGBoost, LightGBM and
   Random Forest) and select the final model and decision threshold
   on validation data only.
4. Evaluate the final model once on an unseen test set and estimate the
   business profit under the stated 25% / 5% / 100% assumptions.
5. Explain individual predictions with SHAP and LIME so that a user can
   see why a transaction was flagged.
6. Deliver a working web application where a user can check a single
   transaction or upload a CSV file of transactions.

### 3. Dataset

The PaySim synthetic mobile-money transaction log contains 6,362,620
transactions over 743 steps (1 step = 1 hour, about 31 days) and five
transaction types: CASH_IN, CASH_OUT, DEBIT, PAYMENT and TRANSFER.
Exploratory analysis shows that fraud occurs only in TRANSFER (4,097 rows)
and CASH_OUT (4,116 rows), that 278 fraud transactions are at or below
10,000 in amount, and that the median fraud amount (441,423.44) is much
larger than the median legitimate amount (74,684.72).

### 4. Methodology

Features are created from step (step in days), raw amount and balances,
and sender/receiver balance changes. The final selected features are
step, oldbalance_org, newbalance_orig, newbalance_dest,
diff_new_old_balance, diff_new_old_destiny and type_TRANSFER. The
flagged-fraud column is never used as a feature.

The data is split by step (time) into approximately 70% train,
15% validation and 15% test, so no step appears in more than one split.
MinMax scaling and one-hot encoding of transaction type are fitted on
train+validation (temp) data only.

Eleven models are compared on validation: Dummy baseline, Logistic
Regression, Ridge, Linear SVM, KNN, Decision Tree, Random Forest,
AdaBoost, LightGBM, XGBoost and MLP. Legitimate training rows are
undersampled (10:1) for CPU-heavy models. XGBoost, LightGBM and
Random Forest are then tuned with RandomizedSearchCV using
TimeSeriesSplit on undersampled temp data.

### 5. Expected Deliverables

- Kaggle notebooks: dataset and EDA; preprocessing and features;
  model comparison; tuning, explainability and final evaluation.
- A tuned XGBoost final model with validation-selected threshold.
- SHAP (global and single-transaction) and LIME explanations.
- A deployed web application (FastAPI) with single-transaction checking
  and CSV upload, dockerized for easy hosting.
- A report with real results, business estimates and limitations.

### 6. Limitations

PaySim is synthetic data, so real-world performance may differ.
Balance-based features are strong on PaySim because fraud drains the
sender account; this pattern may not transfer to real banking data.
The selected threshold is conservative (high precision, moderate recall).
The application checks user-supplied transactions and is not connected
to a live bank feed.
