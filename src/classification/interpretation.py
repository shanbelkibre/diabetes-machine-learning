"""Classification risk-factor extraction, permutation importance, and plotting utilities."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_FEATURES, RANDOM_STATE
from src.regression.interpretation import get_transformed_feature_names


def extract_classification_risk_factors(pipeline: Pipeline) -> pd.DataFrame:
    """Extract feature importance or absolute coefficients from a classification pipeline.

    Note: Higher scores indicate stronger predictive contribution inside the model,
    not clinical causation or the direction of an effect.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        scores = np.asarray(model.feature_importances_, dtype=float)
        metric_name = "Importance"
    elif hasattr(model, "coef_"):
        scores = np.abs(np.ravel(model.coef_)).astype(float)
        metric_name = "Abs_Coefficient"
    else:
        raise AttributeError(
            f"Estimator {type(model).__name__} exposes neither feature_importances_ nor coef_."
        )

    if len(feature_names) != len(scores):
        raise ValueError(
            f"Feature name count ({len(feature_names)}) does not match score count ({len(scores)})."
        )

    df = pd.DataFrame({"Feature": feature_names, metric_name: scores})
    return df.sort_values(metric_name, ascending=False).reset_index(drop=True)


def aggregate_original_feature_importance(
    importance_df: pd.DataFrame,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    """Sum one-hot encoded category importances back to their original feature names."""
    value_col = [col for col in importance_df.columns if col not in {"Feature", "Rank"}][0]

    def _to_original(feature_name: str) -> str:
        for cat_col in categorical_features:
            if feature_name.startswith(f"{cat_col}_"):
                return cat_col
        return feature_name

    grouped = (
        importance_df.assign(Original_Feature=importance_df["Feature"].map(_to_original))
        .groupby("Original_Feature", as_index=False)[value_col]
        .sum()
        .sort_values(value_col, ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def compute_classification_permutation_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: Any,
    scoring: str = "f1",
    n_repeats: int = 30,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute exploratory permutation importance by permuting original input columns."""
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    df = pd.DataFrame(
        {
            "Feature": list(X.columns),
            "Importance_Mean": result.importances_mean,
            "Importance_Std": result.importances_std,
        }
    )
    return df.sort_values("Importance_Mean", ascending=False).reset_index(drop=True)


def plot_risk_factors(
    risk_df: pd.DataFrame,
    top_n: int = 19,
    title: str | None = None,
    output_path: Path | str | None = None,
) -> plt.Figure:
    """Plot horizontal bar chart of model feature importances."""
    value_col = [col for col in risk_df.columns if col not in {"Feature", "Original_Feature", "Rank"}][0]
    label_col = "Feature" if "Feature" in risk_df.columns else "Original_Feature"
    plot_df = risk_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_df[label_col], plot_df[value_col], color="#d62728")
    ax.set_xlabel(value_col)
    ax.set_title(title or f"Top {min(top_n, len(risk_df))} Predictive Features (Association Only)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def plot_permutation_importance(
    perm_df: pd.DataFrame,
    top_n: int = 15,
    scoring_label: str = "F1",
    output_path: Path | str | None = None,
) -> plt.Figure:
    """Plot exploratory permutation importance with standard deviation error bars."""
    plot_df = perm_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        plot_df["Feature"],
        plot_df["Importance_Mean"],
        xerr=plot_df["Importance_Std"],
        color="#4c78a8",
        ecolor="#333333",
        capsize=3,
    )
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax.set_xlabel(f"Mean Decrease in {scoring_label} (± 1 SD)")
    ax.set_title(f"Exploratory Permutation Importance on Test Set ({scoring_label}, 30 Repeats)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
