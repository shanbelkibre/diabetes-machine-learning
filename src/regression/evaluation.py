"""Single-model regression evaluation metrics (kept separate from comparison)."""

from typing import Any
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def evaluate_regression_predictions(
    y_true: Any,
    y_pred: Any,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R² for a single set of predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }


def evaluate_regression_model(
    pipeline: Pipeline,
    X_test: Any,
    y_test: Any,
) -> dict[str, float]:
    """Generate predictions from a fitted regression pipeline and evaluate metrics."""
    y_pred = pipeline.predict(X_test)
    return evaluate_regression_predictions(y_test, y_pred)
