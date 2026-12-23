# Diabetes Machine Learning Project

A modular, reproducible classical machine learning project predicting **glycosylated hemoglobin (`glyhb`)** via regression and screening for **elevated `glyhb` (`>= 6.5`)** via binary classification using clinical and demographic patient measurements.

> **Important Scope & Clinical Disclaimer**
> - The binary classification target (`glyhb >= 6.5`) is a **project-defined assumption**, **not** an independently confirmed clinical diabetes diagnosis.
> - Feature importance metrics reflect **predictive association** within a fitted model, **not** clinical causation or the direction of an effect.
> - This repository is intended strictly for educational machine learning workflows and is not a medical diagnostic tool.

---

## 1. Problem Statement and Objectives

### Objectives
- Inspect, clean, and preprocess clinical tabular data without target or preprocessing leakage.
- Train and compare **11 classical regression algorithms** to predict continuous `glyhb` values and identify the strongest regression model.
- Interpret the selected regression model to identify key predictors associated with `glyhb`.
- Build and evaluate **9 classification pipelines** (including a majority-class baseline) using a 5-fold stratified cross-validation selection protocol on training data, then evaluate on a held-out test set.
- Interpret the selected classifier using both impurity-based and exploratory permutation feature importance.

### Research Questions
1. **RQ1 — Regression Accuracy:** How accurately can classical regression models predict continuous `glyhb` values from patient measurements?
2. **RQ2 — Regression Model Comparison:** Which regression model achieves the best performance across MAE, RMSE, and R², and how do linear, distance-based, single-tree, and ensemble models compare?
3. **RQ3 — Regression Interpretability:** Which patient measurements are most strongly associated with `glyhb` predictions in the best-performing regression model?
4. **RQ4 — Classification & Risk Factors:** How accurately can classification models identify patients with `glyhb >= 6.5` without using `glyhb` as an input feature, and which predictive risk factors contribute most?

---

## 2. Dataset Description and Target Variables

- **Source:** [Diabetes dataset (hbiostat.org)](https://hbiostat.org/data/repo/diabetes.csv) stored locally at [`data/raw/diabetes.csv`](data/raw/diabetes.csv).
- **Raw Dimensions:** `403` patient records and `19` columns.
- **Cleaning Rules:**
  - Dropped `13` rows with missing `glyhb` target (`390` records retained).
  - Dropped identifier and high-missingness columns: `id`, `bp.2s` (`65.01%` missing), and `bp.2d` (`65.01%` missing).
  - Retained valid/unusual clinical values without arbitrary outlier removal.
- **Input Features (`15` total):**
  - **Numeric (`12`):** `chol`, `stab.glu`, `hdl`, `ratio`, `age`, `height`, `weight`, `bp.1s`, `bp.1d`, `waist`, `hip`, `time.ppn`
  - **Categorical (`3`):** `location`, `gender`, `frame`
- **Target Variables:**
  - **Regression Target:** Continuous `glyhb` (`390` values: min `2.68`, median `4.84`, mean `5.59`, max `16.11`).
  - **Classification Target (`diabetes_label`):** Project-defined binary label derived from `glyhb`:
    - `0` (`glyhb < 6.5`): `325` patients (`83.33%`)
    - `1` (`glyhb >= 6.5`, positive class): `65` patients (`16.67%`)
  - **Anti-Leakage Guard:** `glyhb`, `id`, and `diabetes_label` are strictly excluded from classification input features `X`.

---

## 3. Methodology and Nine-Phase Workflow

### Leakage-Safe Preprocessing Pipeline
1. **Split Before Fitting:** All data splitting (`80%` train / `20%` test, `random_state=42`) occurs **before** any imputation, scaling, or encoding.
2. **ColumnTransformer inside `Pipeline`:**
   - **Numeric features (`12`):** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical features (`3`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")` (`7` binary indicators → `19` transformed features total).

### Nine-Phase Assignment Roadmap

| Phase | Description | Status | Key Files |
| :--- | :--- | :--- | :--- |
| **1. Environment & Setup** | Virtual environment, pinned dependencies, config, and docs | Completed | `requirements.txt`, `.gitignore`, `src/config.py` |
| **2. Data Collection & Inspection** | Raw schema, data types, duplicates, and missingness audit | Preserved in archive; refactored | `data/raw/diabetes.csv`, `src/data/`, `notebooks/01_data_inspection.ipynb` |
| **3. Data Cleaning & Preprocessing** | Drop missing `glyhb` rows (`13`) and `id`, `bp.2s`, `bp.2d` | Preserved in archive; refactored | `src/preprocessing/cleaning.py`, `features.py`, `notebooks/02_data_cleaning.ipynb` |
| **4. Split & Transformation** | 80/20 split before `ColumnTransformer` definition | Preserved in archive; refactored | `src/preprocessing/splitting.py`, `transformation.py`, `notebooks/03_split_transformation.ipynb` |
| **5. Regression Training** | 11 regression pipelines on `312` train / `78` test rows | Preserved in archive; RF saved | `src/regression/training.py`, `notebooks/04_regression_training.ipynb`, `models/regression/random_forest_regression.joblib` |
| **6. Regression Comparison** | Rank all 11 models by MAE, RMSE, and R² | Executed & saved | `src/regression/evaluation.py`, `comparison.py`, `notebooks/05_regression_comparison.ipynb` |
| **7. Regression Interpretation** | Random Forest MDI feature importances | Executed & saved | `src/regression/interpretation.py`, `notebooks/06_regression_interpretation.ipynb` |
| **8. Classification & Risk Factors** | Stratified split (`260/52` train, `65/13` test), 5-fold CV selection, test evaluation, MDI & permutation importance | Executed & saved | `src/classification/`, `notebooks/07`–`09_*.ipynb`, `models/classification/`, `results/classification/` |
| **9. Final Report & Review** | Full synthesis, RQ1–RQ4 answers, and repo cleanup | Completed | `reports/final_report.md`, `README.md` |

---

## 4. Project Directory Structure

```text
diabetes-machine-learning/
├── .gitignore
├── README.md
├── requirements.txt
├── archive/
│   └── 01_data_inspection_original.ipynb        # Preserved original 26-cell notebook with 11 regression outputs
├── data/
│   ├── raw/
│   │   └── diabetes.csv                         # Unmodified raw dataset (403 x 19)
│   └── processed/
├── models/
│   ├── regression/
│   │   └── random_forest_regression.joblib      # Best regression pipeline (MAE 1.009, RMSE 1.761, R² 0.535)
│   └── classification/
│       ├── best_classifier.joblib               # CV-selected AdaBoost pipeline
│       ├── model_manifest.json                  # Model registry & selection metadata
│       └── *.joblib                             # All 9 fitted classification pipelines
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_split_transformation.ipynb
│   ├── 04_regression_training.ipynb
│   ├── 05_regression_comparison.ipynb
│   ├── 06_regression_interpretation.ipynb
│   ├── 07_classification_training.ipynb
│   ├── 08_classification_comparison.ipynb
│   └── 09_classification_interpretation.ipynb
├── reports/
│   └── final_report.md                          # Complete methodology, results, RQ1–RQ4, and limitations
├── results/
│   ├── regression/
│   │   ├── metrics/
│   │   │   ├── regression_comparison.csv
│   │   │   └── rf_feature_importance.csv
│   │   └── figures/
│   │       ├── regression_r2_comparison.png
│   │       ├── regression_error_comparison.png
│   │       └── rf_feature_importance.png
│   └── classification/
│       ├── metrics/
│       │   ├── classification_cv_results.csv
│       │   ├── classification_comparison.csv
│       │   ├── adaboost_transformed_importance.csv
│       │   ├── adaboost_original_feature_importance.csv
│       │   └── adaboost_permutation_importance.csv
│       └── figures/
│           ├── classification_f1_comparison.png
│           ├── classification_metrics_summary.png
│           ├── adaboost_feature_importance.png
│           ├── adaboost_permutation_importance.png
│           └── *_confusion_matrix.png
├── src/
│   ├── config.py                                # Paths, constants, and feature definitions
│   ├── data/                                    # Dataset loading and schema validation
│   ├── preprocessing/                           # Cleaning, feature separation, splitting, ColumnTransformer
│   ├── regression/                              # 11-model training, evaluation, comparison, interpretation
│   └── classification/                          # Target creation, CV, evaluation, comparison, interpretation
└── tests/
    ├── test_preprocessing.py
    ├── test_evaluation.py
    └── test_classification.py
```

---

## 5. Technologies and Libraries

Pinned in [`requirements.txt`](requirements.txt):
- **Core & Data:** Python 3, `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`
- **Machine Learning:** `scikit-learn==1.9.1`, `xgboost==3.4.1`, `catboost==1.2.10`, `joblib==1.6.0`
- **Visualization & Notebooks:** `matplotlib==3.11.2`, `plotly==7.2.0`, `jupyterlab==4.6.6`, `nbformat==5.11.1`, `nbclient==0.11.0`
- **Testing:** Python built-in `unittest`

---

## 6. Environment Setup and Installation

### Linux / macOS

```bash
git clone <your-repo-url>
cd diabetes-machine-learning
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows (Git Bash)

```bash
git clone <your-repo-url>
cd diabetes-machine-learning
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
git clone <your-repo-url>
cd diabetes-machine-learning
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

---

## 7. Running Notebooks and Tests

### Run the Unit Test Suite (`11` tests)

```bash
python -m unittest discover -s tests -v
```

### Launch JupyterLab & Notebook Execution Order

```bash
jupyter lab
```

All notebooks resolve `PROJECT_ROOT` automatically from `notebooks/` and do not depend on variables in another notebook's kernel:

1. `notebooks/01_data_inspection.ipynb` *(Refactored template — original outputs in `archive/`)*
2. `notebooks/02_data_cleaning.ipynb` *(Refactored template)*
3. `notebooks/03_split_transformation.ipynb` *(Refactored template)*
4. `notebooks/04_regression_training.ipynb` *(Refactored template — unexecuted to avoid retraining all 11 baseline models)*
5. `notebooks/05_regression_comparison.ipynb` *(Executed — `3/3` code cells saved)*
6. `notebooks/06_regression_interpretation.ipynb` *(Executed — `5/5` code cells saved)*
7. `notebooks/07_classification_training.ipynb` *(Executed — `5/5` code cells saved)*
8. `notebooks/08_classification_comparison.ipynb` *(Executed — `4/4` code cells saved)*
9. `notebooks/09_classification_interpretation.ipynb` *(Executed — `6/6` code cells saved)*

---

## 8. Regression Models & Evaluation Results

All 11 regression pipelines were evaluated on the same `80/20` split (`312` train / `78` test, `random_state=42`). Recorded metrics from [`archive/01_data_inspection_original.ipynb`](archive/01_data_inspection_original.ipynb) are saved in [`results/regression/metrics/regression_comparison.csv`](results/regression/metrics/regression_comparison.csv) (`MSE` was not printed in the original notebook and is marked unavailable):

| Rank (R²) | Model | MAE | MSE | RMSE | R² |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Random Forest Regression** | **1.009** | *Unavailable* | **1.761** | **0.535** |
| 2 | Gradient Boosting Regression | 1.035 | *Unavailable* | 1.773 | 0.528 |
| 3 | Lasso Regression | 1.017 | *Unavailable* | 1.778 | 0.526 |
| 4 | AdaBoost Regression | 1.017 | *Unavailable* | 1.780 | 0.525 |
| 5 | CatBoost Regression | 1.020 | *Unavailable* | 1.789 | 0.520 |
| 6 | ElasticNet Regression | 1.037 | *Unavailable* | 1.807 | 0.510 |
| 7 | XGBoost Regression | 1.039 | *Unavailable* | 1.812 | 0.508 |
| 8 | Ridge Regression | 1.021 | *Unavailable* | 1.831 | 0.497 |
| 8 | Linear Regression | 1.021 | *Unavailable* | 1.831 | 0.497 |
| 10 | KNN Regression | 1.189 | *Unavailable* | 1.994 | 0.404 |
| 11 | Decision Tree Regression | 1.304 | *Unavailable* | 2.083 | 0.349 |

- **Best Regression Model & Selection Criterion:** **Random Forest Regression** (`n_estimators=100, random_state=42`) ranked **#1 across MAE (`1.009`), RMSE (`1.761`), and R² (`0.535`)** on the held-out test split, reducing overfitting relative to a single Decision Tree (`R² = 0.349`) and capturing non-linear clinical interactions better than Linear/Ridge regression (`R² = 0.497`).

---

## 9. Classification Models & Evaluation Results

All 9 classifiers were evaluated using a stratified `80/20` split (`312` train: `260` class `0`, `52` class `1`; `78` test: `65` class `0`, `13` class `1`; `random_state=42`), treating class `1` (`glyhb >= 6.5`) as positive.

### Selection Criterion & 5-Fold Training Cross-Validation
- **Selection Criterion:** **Highest mean 5-fold `StratifiedKFold` CV F1-score** on `X_train` only (secondary tie-breaker: mean CV Recall), with preprocessing fit independently inside each fold. Test metrics were **never** used for selection or tuning.
- **Selected Classification Model:** **AdaBoost** (`n_estimators=100, learning_rate=0.05, random_state=42`) — `CV F1 = 0.7395 ± 0.0978`, `CV Recall = 0.6382 ± 0.1142`, `CV Precision = 0.8881 ± 0.0580`, `CV Accuracy = 0.9264 ± 0.0256`, `CV ROC-AUC = 0.9392 ± 0.0521`.

### Held-Out Test Set Results (`78` Patients)

Saved in [`results/classification/metrics/classification_comparison.csv`](results/classification/metrics/classification_comparison.csv):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost** *(CV-Selected)* | `0.9103` | `0.8000` | `0.6154` | **`0.6957`** | `0.9444` | `63` | `2` | `5` | `8` |
| XGBoost | `0.9103` | `0.8000` | `0.6154` | `0.6957` | `0.9621` | `63` | `2` | `5` | `8` |
| CatBoost | `0.8974` | `0.7273` | `0.6154` | `0.6667` | `0.9598` | `62` | `3` | `5` | `8` |
| Gradient Boosting | `0.8974` | `0.7273` | `0.6154` | `0.6667` | `0.9396` | `62` | `3` | `5` | `8` |
| Random Forest | `0.8974` | `0.7778` | `0.5385` | `0.6364` | `0.9290` | `63` | `2` | `6` | `7` |
| Logistic Regression | `0.8974` | `0.7778` | `0.5385` | `0.6364` | `0.9278` | `63` | `2` | `6` | `7` |
| K-Nearest Neighbors | `0.8718` | `0.7143` | `0.3846` | `0.5000` | `0.7864` | `63` | `2` | `8` | `5` |
| Decision Tree | `0.8333` | `0.5000` | `0.4615` | `0.4800` | `0.6846` | `59` | `6` | `7` | `6` |
| Dummy Classifier *(Baseline)* | `0.8333` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `65` | `0` | `13` | `0` |

- **Why Baseline Accuracy Is Misleading:** `Dummy Classifier` predicts `0` for every patient (`65 / 78 = 83.33%` accuracy) while detecting **`0 / 13`** positive cases (`Recall = 0.0000`, `F1 = 0.0000`).

---

## 10. Feature Importance and Interpretation

- **Regression (`Random Forest`, `19` transformed features):**
  - Top predictors in [`rf_feature_importance.csv`](results/regression/metrics/rf_feature_importance.csv): `stab.glu` (`0.6537`), `age` (`0.0576`), `chol` (`0.0409`), `time.ppn` (`0.0335`), `ratio` (`0.0304`), `waist` (`0.0290`). Individual one-hot categories each contribute `< 0.006`.
- **Classification (`AdaBoost`, `19` transformed & `15` original features):**
  - **Impurity-Based (MDI):** Only 5 features have non-zero split importance across AdaBoost's 100 stumps: `stab.glu` (`0.6247`), `age` (`0.2473`), `chol` (`0.0741`), `bp.1s` (`0.0389`), and `waist` (`0.0150`); all 7 one-hot category indicators and remaining numeric features are `0.0000`.
  - **Exploratory Held-Out Permutation Importance (`scoring="f1"`, `30` repeats):** Confirms the same top 3 ranking — `stab.glu` (`0.5347 ± 0.1064` mean F1 decrease), `age` (`0.0434 ± 0.0459`), and `chol` (`0.0217 ± 0.0286`), with `0.0000 ± 0.0000` for the remaining 12 features.

---

## 11. Limitations

1. **Project-Defined Classification Target:** `glyhb >= 6.5` is an analytical threshold assumption rather than a confirmed clinical diabetes diagnosis; thresholding a continuous lab value discards nuance near the `6.5` boundary.
2. **Sample Size & Class Imbalance:** Only `390` cleaned records (`78` test rows, including just `13` positive classification cases) are available, causing notable CV Recall/F1 variance (`std ~ 0.10–0.18`).
3. **Regression Evaluation Scope:** The 11-model regression baseline reflects a single `80/20` split without cross-validation or hyperparameter tuning, and `MSE` was not recorded in the original archive.
4. **No Tuning or Resampling Yet:** Both tracks use baseline hyperparameters without grid/random search or class-imbalance resampling (e.g., class weights or SMOTE).
5. **Interpretability Caveats:** MDI and permutation importances reflect predictive contribution only — they do **not** establish causation or indicate whether higher values increase or decrease `glyhb`, and correlated clinical predictors (`chol`/`hdl`/`ratio`, `waist`/`hip`/`weight`, `bp.1s`/`bp.1d`) share or mask split credit.

---

## 12. Conclusion and Future Improvements

### Conclusion
Leakage-safe classical ML pipelines predict continuous `glyhb` up to `R² = 0.535` (`Random Forest Regression`) and detect elevated `glyhb >= 6.5` at `F1 = 0.6957` and `ROC-AUC = 0.9444` (`AdaBoost`) without `glyhb` in the input features, outperforming the majority-class baseline (`F1 = 0.0000`). Across both tracks, **stabilized glucose (`stab.glu`)**, **age (`age`)**, and **total cholesterol (`chol`)** consistently rank as the strongest predictors.

### Future Improvements
- Evaluate **nested or repeated stratified cross-validation** and **hyperparameter tuning** (`GridSearchCV` / `RandomizedSearchCV`) inside training pipelines.
- Explore **class-weighting or threshold calibration** (`class_weight="balanced"`, precision-recall threshold tuning) to improve positive-class Recall above `0.6154`.
- Compute **SHAP values or partial dependence plots** to quantify effect direction and individual-level clinical explanations.
- Validate models on an **external clinical dataset** with independently confirmed diagnoses.

For complete details, see [`reports/final_report.md`](reports/final_report.md).
