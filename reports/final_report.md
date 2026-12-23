# Final Report — Diabetes Machine Learning Project

## 1. Executive Summary

This project applies classical machine learning pipelines to the diabetes dataset (`data/raw/diabetes.csv`, 403 records, 19 columns) across two distinct modeling tracks:
1. **Regression (`glyhb` prediction):** Predicts continuous glycosylated hemoglobin (`glyhb`) values. **Random Forest Regression** (`MAE = 1.009`, `RMSE = 1.761`, `R² = 0.535`) performed best among 11 models evaluated on the single `80/20` (`random_state=42`) test split.
2. **Classification (`glyhb >= 6.5` screening indicator):** Predicts a project-defined binary label (`1`: `glyhb >= 6.5`, `0`: `glyhb < 6.5`) while strictly excluding `glyhb` and `id` from input features. **AdaBoost** was selected prior to test evaluation via 5-fold `StratifiedKFold` CV on the training set (`CV F1 = 0.7395 ± 0.0978`, `CV Recall = 0.6382 ± 0.1142`) and achieved `F1 = 0.6957`, `Recall = 0.6154`, `Precision = 0.8000`, `Accuracy = 0.9103`, and `ROC-AUC = 0.9444` (`TN = 63, FP = 2, FN = 5, TP = 8`) on the held-out test split.

### Model Distinction & Selection Summary

| Track | Target | Selected Model | How Model Was Selected | Key Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Regression** | Continuous `glyhb` | **Random Forest Regression** (`n_estimators=100, random_state=42`) | Ranked #1 across MAE, RMSE, and R² on the single `80/20` test split (`78` rows) | Single split without CV or tuning; MSE unavailable in original outputs |
| **Classification** | Binary `diabetes_label` (`glyhb >= 6.5`) | **AdaBoost** (`n_estimators=100, learning_rate=0.05, random_state=42`) | Ranked #1 on 5-fold `StratifiedKFold` CV mean F1 (tie-breaker: mean Recall) on `X_train` (`312` rows) | Project-defined threshold (not clinical diagnosis); only `13` positive test cases; no tuning or resampling |

### Notebook Completion Status
- **Archived Original:** [01_data_inspection_original.ipynb](../archive/01_data_inspection_original.ipynb) (`16/26` code cells with outputs — includes all 11 original regression runs; remaining `10` cells are comment headers).
- **Executed Modular Notebooks (`05`–`09`):** `05_regression_comparison.ipynb` (`3/3`), `06_regression_interpretation.ipynb` (`5/5`), `07_classification_training.ipynb` (`5/5`), `08_classification_comparison.ipynb` (`4/4`), and `09_classification_interpretation.ipynb` (`6/6`) all contain saved execution outputs.
- **Refactored Unexecuted Notebooks (`01`–`04`):** `01_data_inspection.ipynb` through `04_regression_training.ipynb` contain refactored modular code (`0` saved outputs each) and were intentionally left unexecuted to avoid retraining the 11 original regression models.

> **Clinical Disclaimer:** The `glyhb >= 6.5` threshold is a **project-defined assumption** used for binary label construction, **not an independently confirmed clinical diagnosis**. Feature importance indicates predictive contribution inside a model, not clinical causation or direction of effect.

---

## 2. Regression Evaluation Methodology (Phases 3–6)

- **Dataset Preparation:** From `403` raw rows, `13` rows missing the `glyhb` target were dropped (`390` remaining rows). Identifier and high-missingness columns (`id`, `bp.2s`, `bp.2d`) were removed, leaving `15` input features (`12` numeric, `3` categorical).
- **Train-Test Split:** Data was split into **80% training (`312` rows)** and **20% testing (`78` rows)** using `random_state=42` before fitting any preprocessing steps.
- **Leakage-Safe Preprocessing:** A `ColumnTransformer` applied median imputation + `StandardScaler` to numeric features and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` to categorical features inside each model's scikit-learn `Pipeline`.
- **Evaluation Metrics:**
  - **MAE (Mean Absolute Error — lower is better):** Average absolute error in `glyhb` units; directly reflects typical prediction error magnitude.
  - **RMSE (Root Mean Squared Error — lower is better):** Square root of average squared errors in `glyhb` units; penalizes large outliers more strongly than MAE.
  - **R² (Coefficient of Determination — higher is better):** Proportion of `glyhb` variance explained on the `78`-patient test split relative to predicting the mean.
  - **MSE (Mean Squared Error):** Unavailable in the preserved baseline outputs (not printed in `archive/01_data_inspection_original.ipynb`; left missing rather than invented).

---

## 3. Recorded Regression Results — All 11 Models

Metrics were extracted verbatim from `archive/01_data_inspection_original.ipynb` into [regression_comparison.csv](../results/regression/metrics/regression_comparison.csv) without retraining:

| R² Rank | RMSE Rank | MAE Rank | Model | MAE | MSE | RMSE | R² |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **1** | **1** | **Random Forest Regression** | **1.009** | *Unavailable* | **1.761** | **0.535** |
| 2 | 2 | 6 | Gradient Boosting Regression | 1.035 | *Unavailable* | 1.773 | 0.528 |
| 3 | 3 | 2 | Lasso Regression | 1.017 | *Unavailable* | 1.778 | 0.526 |
| 4 | 4 | 2 | AdaBoost Regression | 1.017 | *Unavailable* | 1.780 | 0.525 |
| 5 | 5 | 4 | CatBoost Regression | 1.020 | *Unavailable* | 1.789 | 0.520 |
| 6 | 6 | 7 | ElasticNet Regression | 1.037 | *Unavailable* | 1.807 | 0.510 |
| 7 | 7 | 8 | XGBoost Regression | 1.039 | *Unavailable* | 1.812 | 0.508 |
| 8 | 8 | 5 | Ridge Regression | 1.021 | *Unavailable* | 1.831 | 0.497 |
| 8 | 8 | 5 | Linear Regression | 1.021 | *Unavailable* | 1.831 | 0.497 |
| 10 | 10 | 9 | KNN Regression | 1.189 | *Unavailable* | 1.994 | 0.404 |
| 11 | 11 | 10 | Decision Tree Regression | 1.304 | *Unavailable* | 2.083 | 0.349 |

Comparison visualizations generated from these recorded metrics are saved in:
- [regression_r2_comparison.png](../results/regression/figures/regression_r2_comparison.png)
- [regression_error_comparison.png](../results/regression/figures/regression_error_comparison.png)

---

## 4. Best-Performing Model and Justification

**Selected Best Model:** **Random Forest Regression** (`MAE = 1.009`, `RMSE = 1.761`, `R² = 0.535`)

Why Random Forest performs best on the existing test split:
1. **Unanimous #1 ranking across all recorded metrics:** It achieves the lowest MAE (`1.009`), lowest RMSE (`1.761`), and highest R² (`0.535`) among all 11 models.
2. **Captures non-linear clinical relationships:** Tree splits model non-linear interactions across glucose, lipid ratios, age, and anthropometric features better than unregularized linear models (`Linear`/`Ridge`, `R² = 0.497`).
3. **Variance reduction over a single tree:** A standalone `DecisionTreeRegressor` overfits the `312`-row training set (`R² = 0.349`, `RMSE = 2.083`). Bagging `100` trees substantially reduces prediction variance and improves generalization.
4. **Competitive stability without tuning:** On a small dataset (`312` training samples), Random Forest is less sensitive to learning-rate/depth tuning than boosting models (`Gradient Boosting`: `0.528`, `CatBoost`: `0.520`, `XGBoost`: `0.508`).

---

## 5. Limitations of the Evaluation

1. **Single 80/20 Train-Test Split:** All metrics were evaluated on one `312 / 78` split (`random_state=42`).
2. **No Cross-Validation (Confirmed):** Inspection of `archive/01_data_inspection_original.ipynb` confirms no k-fold cross-validation was performed.
3. **No Hyperparameter Tuning (Confirmed):** Inspection of `archive/01_data_inspection_original.ipynb` confirms all 11 models used fixed/default hyperparameters without grid search or randomized search.
4. **MSE Unavailable:** Mean Squared Error was not printed in the original notebook outputs and is marked unavailable rather than computed or invented.
5. **Split Sensitivity:** Because the test set contains only `78` samples and top ensemble/regularized models cluster tightly (`R²` from `0.508` to `0.535`), model rankings could shift under a different random split.

---

## 6. Research Questions Status

### RQ1: How accurately can classical regression models predict continuous GlyHb (`glyhb`) values from patient measurements?
- Classical models achieve R² up to `0.535` (explaining ~53.5% of variance) with MAE around `1.01` and RMSE around `1.76`–`1.83` for the top models. The gap between MAE (`1.009`) and RMSE (`1.761`) indicates larger residuals on extreme `glyhb` cases.

### RQ2: Which regression model performs best, and how do linear, distance-based, single-tree, and ensemble models compare?
- **Random Forest Regression** is best (`R² = 0.535`), followed closely by Gradient Boosting (`0.528`), Lasso (`0.526`), AdaBoost (`0.525`), and CatBoost (`0.520`). Regularized linear models (`Lasso`, `ElasticNet`) outperform unregularized `Linear`/`Ridge` (`0.497`), while `KNN` (`0.404`) and a single `Decision Tree` (`0.349`) perform worst.

### RQ3: Which patient features are most strongly associated with predicted GlyHb in the selected regression model?
- **Completed (Phase 7):** Refitting only `RandomForestRegressor(n_estimators=100, random_state=42)` with the verified preprocessing pipeline and 80/20 (`random_state=42`) split reproduced the recorded baseline exactly (`MAE = 1.009`, `RMSE = 1.761`, `R² = 0.535`).
- **Top Transformed Features** (out of 19 transformed columns summing to `1.000000`, saved in [rf_feature_importance.csv](../results/regression/metrics/rf_feature_importance.csv) and plotted in [rf_feature_importance.png](../results/regression/figures/rf_feature_importance.png)):
  1. `stab.glu` (`0.6537` — ~65.4% of total impurity reduction)
  2. `age` (`0.0576`)
  3. `chol` (`0.0409`)
  4. `time.ppn` (`0.0335`)
  5. `ratio` (`0.0304`)
  6. `waist` (`0.0290`)
- **Categorical Indicators vs. Original Features:** `OneHotEncoder` splits the 3 categorical features into 7 binary columns (`frame_medium`: `0.0051`, `frame_large`: `0.0049`, `gender_male`: `0.0021`, `frame_small`: `0.0020`, `location_Louisa`: `0.0019`, `location_Buckingham`: `0.0014`, `gender_female`: `0.0011`). Even summed by original categorical feature (`frame`: `0.0120`, `location`: `0.0033`, `gender`: `0.0032`), their impurity importance remains small relative to continuous blood and anthropometric measurements.
- **Limitations of Impurity-Based (MDI) Importance:**
  - Indicates predictive association within the Random Forest model only, **not causation**.
  - Does **not** indicate the **direction of an effect** (whether higher feature values increase or decrease predicted `glyhb`).
  - MDI favors continuous features with many split points over low-cardinality one-hot indicators, and one-hot encoding splits categorical feature credit across individual category columns.
  - Correlated predictors (e.g., `chol`, `hdl`, `ratio`; `waist`, `hip`, `weight`) share importance among themselves on a single `312`-row training split.

### RQ4: How well can classification models predict the `glyhb >= 6.5` threshold without `glyhb` in the input features, and what predictive risk factors emerge?
- **Model Training & Comparison (Phase 8a–8b — Completed):** Selected model **AdaBoost** (chosen via 5-fold training CV `F1 = 0.7395 ± 0.0978`) achieves `F1 = 0.6957`, `Recall = 0.6154`, `Precision = 0.8000`, `Accuracy = 0.9103`, and `ROC-AUC = 0.9444` (`TN = 63, FP = 2, FN = 5, TP = 8`) on the held-out test set, outperforming the majority-class baseline (`83.33%` accuracy, `0.0000` recall/F1).
- **Predictive Risk Factor Interpretation (Phase 8c — Completed):** In the saved AdaBoost pipeline (`best_classifier.joblib`), **stabilized glucose (`stab.glu`)** is the dominant predictor (`0.6247` MDI importance; `0.5347 ± 0.1064` exploratory test F1 decrease), followed by **age** (`0.2473` MDI; `0.0434 ± 0.0459` F1 decrease) and **total cholesterol (`chol`)** (`0.0741` MDI; `0.0217 ± 0.0286` F1 decrease), with `bp.1s` (`0.0389` MDI) and `waist` (`0.0150` MDI) receiving smaller training-split MDI weights (Section 7.4). These importances indicate predictive contribution rather than clinical causation or direction of effect, and the label `glyhb >= 6.5` is a project-defined assumption rather than a confirmed diabetes diagnosis.

---

## 7. Classification Methodology & Results (Phase 8a–8b)

### 7.1 Target Definition & Split
- **Project-Defined Target:** `diabetes_label = 1` when `glyhb >= 6.5` (`65` cases, `16.67%`) and `0` when `glyhb < 6.5` (`325` cases, `83.33%`) across `390` non-null rows. This threshold is a **project-defined assumption**, not an independently confirmed clinical diagnosis.
- **Leakage Prevention:** `glyhb`, `id`, `bp.2s`, `bp.2d`, and `diabetes_label` are excluded from `X`, leaving the verified `15` input features.
- **Stratified Split (`80/20`, `random_state=42`):**
  - Training: `260` class `0`, `52` class `1` (`312` total)
  - Testing: `65` class `0`, `13` class `1` (`78` total)
- **Preprocessing:** The same leakage-safe `ColumnTransformer` (median imputation + `StandardScaler` for 12 numeric features; most-frequent imputation + `OneHotEncoder` for 3 categorical features) is fit **independently inside each CV fold** and on `X_train` only.

### 7.2 5-Fold Stratified Cross-Validation Results (Training Set Only)

Model selection used `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `X_train` only, selecting by **mean CV F1-score** (tie-breaker: **mean CV Recall**) saved in [classification_cv_results.csv](../results/classification/metrics/classification_cv_results.csv):

| Model | CV Accuracy (Mean ± Std) | CV Precision (Mean ± Std) | CV Recall (Mean ± Std) | CV F1 (Mean ± Std) | CV ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost** *(Selected)* | `0.9264 ± 0.0256` | `0.8881 ± 0.0580` | `0.6382 ± 0.1142` | **`0.7395 ± 0.0978`** | `0.9392 ± 0.0521` |
| CatBoost | `0.9232 ± 0.0253` | `0.8687 ± 0.0734` | `0.6382 ± 0.1142` | `0.7313 ± 0.0959` | `0.9419 ± 0.0511` |
| Random Forest | `0.9199 ± 0.0267` | `0.8401 ± 0.0661` | `0.6364 ± 0.1347` | `0.7193 ± 0.1090` | `0.9188 ± 0.0823` |
| XGBoost | `0.9136 ± 0.0328` | `0.7717 ± 0.0795` | `0.6764 ± 0.1471` | `0.7172 ± 0.1177` | `0.9272 ± 0.0650` |
| Logistic Regression | `0.9103 ± 0.0191` | `0.7906 ± 0.0701` | `0.6382 ± 0.1142` | `0.6987 ± 0.0773` | `0.9122 ± 0.0533` |
| Gradient Boosting | `0.9008 ± 0.0305` | `0.7473 ± 0.0797` | `0.6236 ± 0.1812` | `0.6651 ± 0.1266` | `0.9268 ± 0.0604` |
| Decision Tree | `0.8623 ± 0.0231` | `0.5830 ± 0.0539` | `0.6218 ± 0.1414` | `0.5947 ± 0.0828` | `0.7667 ± 0.0667` |
| K-Nearest Neighbors | `0.8847 ± 0.0270` | `0.8248 ± 0.1661` | `0.4073 ± 0.1070` | `0.5371 ± 0.1071` | `0.8036 ± 0.0541` |
| Dummy Classifier | `0.8334 ± 0.0065` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.5000 ± 0.0000` |

### 7.3 Held-Out Test Set Results (`78` Patients: `65` Class 0, `13` Class 1)

Results saved in [classification_comparison.csv](../results/classification/metrics/classification_comparison.csv) and plotted in [classification_f1_comparison.png](../results/classification/figures/classification_f1_comparison.png) and [classification_metrics_summary.png](../results/classification/figures/classification_metrics_summary.png):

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
| Dummy Classifier | `0.8333` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `65` | `0` | `13` | `0` |

- **Why `83.33%` Baseline Accuracy Does Not Indicate Positive-Class Detection:** `Dummy Classifier` predicts `0` for every patient (`TP = 0`, `FN = 13`), achieving `65 / 78 = 83.33%` accuracy solely because negative cases dominate the dataset while detecting `0%` of `glyhb >= 6.5` cases (`Recall = 0.0000`, `F1 = 0.0000`).
- **Selected Model & Justification:** **AdaBoost** was selected via training-only CV (`CV F1 = 0.7395 ± 0.0978`, `CV Recall = 0.6382 ± 0.1142`) and saved to [best_classifier.joblib](../models/classification/best_classifier.joblib) (confusion matrix: [adaboost_confusion_matrix.png](../results/classification/figures/adaboost_confusion_matrix.png)). On the held-out test set it ties for highest F1 (`0.6957`) and Accuracy (`0.9103`), identifying `8/13` positive cases with only `2` false positives.
- **Classification Limitations:** Small positive test sample (`13` cases), class imbalance (`16.67%` positive) causing ~`0.10–0.18` fold-to-fold CV Recall/F1 std, no hyperparameter tuning or resampling yet, and reliance on the project-defined `glyhb >= 6.5` assumption.

### 7.4 AdaBoost Predictive Risk Factor Interpretation (Phase 8c)

- **Impurity-Based Feature Importance (`19` Transformed Features & `15` Original Features):** Saved in [adaboost_transformed_importance.csv](../results/classification/metrics/adaboost_transformed_importance.csv), [adaboost_original_feature_importance.csv](../results/classification/metrics/adaboost_original_feature_importance.csv), and plotted in [adaboost_feature_importance.png](../results/classification/figures/adaboost_feature_importance.png). Across AdaBoost's 100 shallow decision stumps, only 5 features carry non-zero MDI importance (summing to `1.000000`):
  1. `stab.glu`: `0.6247`
  2. `age`: `0.2473`
  3. `chol`: `0.0741`
  4. `bp.1s`: `0.0389`
  5. `waist`: `0.0150`
  All remaining numeric features (`hdl`, `ratio`, `bp.1d`, `height`, `weight`, `hip`, `time.ppn`) and all 7 one-hot indicators (`location_*`, `gender_*`, `frame_*`) have `0.0000` MDI importance.
- **Exploratory Held-Out Permutation Importance (`scoring="f1"`, `30` Repeats, `random_state=42`):** Saved in [adaboost_permutation_importance.csv](../results/classification/metrics/adaboost_permutation_importance.csv) and plotted in [adaboost_permutation_importance.png](../results/classification/figures/adaboost_permutation_importance.png). Permuting the 15 original input columns confirms the same top 3 ranking (`stab.glu`: `0.5347 ± 0.1064`, `age`: `0.0434 ± 0.0459`, `chol`: `0.0217 ± 0.0286`), while all other 12 features show `0.0000 ± 0.0000` F1 change on the 78-patient test set.
- **Interpretation Limitations:** Importance reflects predictive contribution inside AdaBoost only—**not causation** and **not direction of effect**; MDI favors continuous predictors over binary one-hot indicators; correlated features (`chol`/`hdl`/`ratio`, `bp.1s`/`bp.1d`, `waist`/`hip`/`weight`) share or mask split credit; and permutation estimates on `13` positive test cases have wide variance.
