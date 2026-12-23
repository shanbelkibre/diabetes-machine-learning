"""Feature importance and model interpretation utilities for regression pipelines."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract readable feature names from a fitted ColumnTransformer."""
    if hasattr(preprocessor, "get_feature_names_out"):
        return [
            name.replace("numeric__", "").replace("categorical__", "")
            for name in preprocessor.get_feature_names_out()
        ]
    raise AttributeError("Preprocessor must be fitted and support get_feature_names_out().")


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract sorted feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
        metric_name = "Importance"
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_)).astype(float)
        metric_name = "Abs_Coefficient"
    else:
        raise AttributeError(
            f"Estimator {type(model).__name__} exposes neither feature_importances_ nor coef_."
        )

    df = pd.DataFrame(
        {
            "Feature": feature_names,
            metric_name: importances,
        }
    )
    return df.sort_values(metric_name, ascending=False).reset_index(drop=True)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 15,
    output_path: Path | str | None = None,
) -> plt.Figure:
    """Plot top-N feature importances for the selected regression model."""
    value_col = [col for col in importance_df.columns if col != "Feature"][0]
    plot_df = importance_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_df["Feature"], plot_df[value_col], color="#2ca02c")
    ax.set_xlabel(value_col)
    ax.set_title(f"Top {min(top_n, len(importance_df))} Regression Predictive Features")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
