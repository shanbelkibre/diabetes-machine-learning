"""Single-model classification evaluation metrics (positive class = 1)."""

from typing import Any
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_classification_predictions(
    y_true: Any,
    y_pred: Any,
    y_score: Any | None = None,
    y_prob: Any | None = None,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, and TN/FP/FN/TP."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    score_values = y_score if y_score is not None else y_prob
    roc_auc = float(roc_auc_score(y_true, score_values)) if score_values is not None else None
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "ROC_AUC": roc_auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Confusion_Matrix": cm.tolist(),
    }


def evaluate_classification_model(
    pipeline: Pipeline,
    X_test: Any,
    y_test: Any,
) -> dict[str, Any]:
    """Predict labels and positive-class scores/probabilities and return evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    y_score = None
    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        y_score = pipeline.decision_function(X_test)
    return evaluate_classification_predictions(y_test, y_pred, y_score=y_score)
