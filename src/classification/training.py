"""Classification model definitions, CV evaluation, and pipeline training helpers."""

from typing import Any
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
import pandas as pd

from src.config import RANDOM_STATE


def get_classification_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return the majority-class baseline and 8 candidate classifiers for Phase 8."""
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier

    return {
        "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
            eval_metric="logloss",
        ),
        "CatBoost": CatBoostClassifier(
            iterations=100,
            learning_rate=0.05,
            depth=4,
            verbose=0,
            random_seed=random_state,
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.05,
            random_state=random_state,
        ),
    }


def build_classification_pipeline(
    preprocessor: ColumnTransformer,
    estimator: Any,
) -> Pipeline:
    """Wrap an unfitted preprocessor clone and classification estimator in a Pipeline."""
    return Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("model", clone(estimator)),
        ]
    )


def cross_validate_classification_models(
    X_train: Any,
    y_train: Any,
    preprocessor: ColumnTransformer,
    models: dict[str, Any] | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run StratifiedKFold CV exclusively on the training set.

    Each fold clones the unfitted preprocessor+estimator pipeline so imputation,
    scaling, and encoding are fitted independently inside each training fold.
    """
    model_registry = models if models is not None else get_classification_models(random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows: list[dict[str, Any]] = []
    for name, estimator in model_registry.items():
        pipeline = build_classification_pipeline(preprocessor, estimator)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            error_score="raise",
        )
        rows.append(
            {
                "Model": name,
                "CV_Accuracy_Mean": float(scores["test_accuracy"].mean()),
                "CV_Accuracy_Std": float(scores["test_accuracy"].std()),
                "CV_Precision_Mean": float(scores["test_precision"].mean()),
                "CV_Precision_Std": float(scores["test_precision"].std()),
                "CV_Recall_Mean": float(scores["test_recall"].mean()),
                "CV_Recall_Std": float(scores["test_recall"].std()),
                "CV_F1_Mean": float(scores["test_f1"].mean()),
                "CV_F1_Std": float(scores["test_f1"].std()),
                "CV_ROC_AUC_Mean": float(scores["test_roc_auc"].mean()),
                "CV_ROC_AUC_Std": float(scores["test_roc_auc"].std()),
            }
        )

    cv_df = pd.DataFrame(rows)
    return cv_df.sort_values(
        by=["CV_F1_Mean", "CV_Recall_Mean"],
        ascending=[False, False],
    ).reset_index(drop=True)


def select_best_classifier_from_cv(cv_df: pd.DataFrame) -> str:
    """Select the top model by mean CV F1-score, with mean CV Recall as tie-breaker."""
    if cv_df.empty:
        raise ValueError("Cross-validation results table is empty.")
    ranked = cv_df.sort_values(
        by=["CV_F1_Mean", "CV_Recall_Mean"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return str(ranked.iloc[0]["Model"])


def train_classification_models(
    X_train: Any,
    y_train: Any,
    preprocessor: ColumnTransformer,
    models: dict[str, Any] | None = None,
) -> dict[str, Pipeline]:
    """Fit each classification pipeline on training data only."""
    model_registry = models if models is not None else get_classification_models()
    fitted_pipelines: dict[str, Pipeline] = {}
    for name, estimator in model_registry.items():
        pipeline = build_classification_pipeline(preprocessor, estimator)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
    return fitted_pipelines
