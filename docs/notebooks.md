# Kaggle Notebooks

Training and evaluation were done in four Kaggle notebooks:

| Notebook | Link | Contents |
| --- | --- | --- |
| 01-dataset-and-eda | https://www.kaggle.com/code/nomancsediu/01-dataset-and-eda | Data loading, descriptive statistics, hypotheses H1-H5, class distribution, amount boxplot, correlation heatmaps, PCA |
| 02-preprocess-and-features | https://www.kaggle.com/code/nomancsediu/02-preprocess-and-features | Feature engineering, step-based split, MinMaxScaler + one-hot encoding fitted on temp data, final feature selection, leakage check |
| 03-models | https://www.kaggle.com/code/nomancsediu/03-models | 11 models compared on validation, confusion matrices |
| 04-tuning-and-explainability | https://www.kaggle.com/code/nomancsediu/04-tuning-and-explainability | RandomizedSearchCV tuning (3 models), threshold selection, single test evaluation, business estimate, SHAP + LIME, saved artifacts |

Final artifacts from notebook 04 are committed in this repository
under `models/` and used by the app in `app/`.

Full written report: `reports/report.pdf` (LaTeX source: `reports/report.tex`).
