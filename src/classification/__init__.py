"""Classification target derivation, training, evaluation, comparison, and risk factors."""

from src.classification.comparison import (
    compare_classification_results,
    plot_classification_comparison,
    plot_classification_metrics_summary,
    plot_confusion_matrix,
)
from src.classification.evaluation import (
    evaluate_classification_model,
    evaluate_classification_predictions,
)
from src.classification.interpretation import (
    aggregate_original_feature_importance,
    compute_classification_permutation_importance,
    extract_classification_risk_factors,
    plot_permutation_importance,
    plot_risk_factors,
)
from src.classification.target import create_binary_diabetes_target
from src.classification.training import (
    build_classification_pipeline,
    cross_validate_classification_models,
    get_classification_models,
    select_best_classifier_from_cv,
    train_classification_models,
)

__all__ = [
    "create_binary_diabetes_target",
    "get_classification_models",
    "build_classification_pipeline",
    "cross_validate_classification_models",
    "select_best_classifier_from_cv",
    "train_classification_models",
    "evaluate_classification_predictions",
    "evaluate_classification_model",
    "compare_classification_results",
    "plot_classification_comparison",
    "plot_classification_metrics_summary",
    "plot_confusion_matrix",
    "extract_classification_risk_factors",
    "aggregate_original_feature_importance",
    "compute_classification_permutation_importance",
    "plot_risk_factors",
    "plot_permutation_importance",
]
