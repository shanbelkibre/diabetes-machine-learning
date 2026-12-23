"""Regression model training, evaluation, comparison, and interpretation utilities."""

from src.regression.comparison import (
    compare_regression_results,
    load_recorded_regression_comparison,
    plot_regression_comparison,
)
from src.regression.evaluation import (
    evaluate_regression_model,
    evaluate_regression_predictions,
)
from src.regression.interpretation import (
    extract_feature_importance,
    get_transformed_feature_names,
    plot_feature_importance,
)
from src.regression.training import (
    build_regression_pipeline,
    get_regression_models,
    train_regression_models,
)

__all__ = [
    "get_regression_models",
    "build_regression_pipeline",
    "train_regression_models",
    "evaluate_regression_predictions",
    "evaluate_regression_model",
    "compare_regression_results",
    "load_recorded_regression_comparison",
    "plot_regression_comparison",
    "get_transformed_feature_names",
    "extract_feature_importance",
    "plot_feature_importance",
]
