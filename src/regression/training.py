"""Regression model definitions and pipeline training helpers."""

from typing import Any
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import RANDOM_STATE


def get_regression_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return all 11 regression estimators matching the baseline notebook settings."""
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    return {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": Lasso(alpha=0.1, max_iter=10000),
        "Ridge Regression": Ridge(alpha=1.0),
        "ElasticNet Regression": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000),
        "KNN Regression": KNeighborsRegressor(n_neighbors=5),
        "Decision Tree Regression": DecisionTreeRegressor(random_state=random_state),
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
        ),
        "XGBoost Regression": XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
            objective="reg:squarederror",
        ),
        "CatBoost Regression": CatBoostRegressor(
            iterations=100,
            learning_rate=0.05,
            depth=4,
            loss_function="RMSE",
            verbose=0,
            random_seed=random_state,
        ),
        "AdaBoost Regression": AdaBoostRegressor(
            n_estimators=100,
            learning_rate=0.05,
            random_state=random_state,
        ),
        "Gradient Boosting Regression": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }


def build_regression_pipeline(
    preprocessor: ColumnTransformer,
    estimator: Any,
) -> Pipeline:
    """Wrap an unfitted preprocessor clone and regression estimator in a Pipeline."""
    return Pipeline(
        [
            ("preprocessor", clone(preprocessor)),
            ("model", estimator),
        ]
    )


def train_regression_models(
    X_train: Any,
    y_train: Any,
    preprocessor: ColumnTransformer,
    models: dict[str, Any] | None = None,
) -> dict[str, Pipeline]:
    """Fit each regression model pipeline on the training set."""
    model_registry = models if models is not None else get_regression_models()
    fitted_pipelines: dict[str, Pipeline] = {}
    for name, estimator in model_registry.items():
        pipeline = build_regression_pipeline(preprocessor, estimator)
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
    return fitted_pipelines
