"""Regression model comparison tables and visualization helpers."""

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import pandas as pd

from src.config import REGRESSION_FIGURES_DIR, REGRESSION_METRICS_DIR


def compare_regression_results(
    results: list[dict[str, Any]] | pd.DataFrame,
    sort_by: str = "R2",
) -> pd.DataFrame:
    """Create a ranked comparison table of regression model metrics."""
    df = pd.DataFrame(results).copy()
    if df.empty:
        return df
    ascending = sort_by in {"MAE", "MSE", "RMSE"}
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return df


def load_recorded_regression_comparison(
    csv_path: Path | str = REGRESSION_METRICS_DIR / "regression_comparison.csv",
) -> pd.DataFrame:
    """Load the preserved regression comparison metrics CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Regression comparison CSV not found at: {path}")
    return pd.read_csv(path)


def plot_regression_comparison(
    comparison_df: pd.DataFrame,
    output_dir: Path | str = REGRESSION_FIGURES_DIR,
) -> list[Path]:
    """Generate comparison bar charts for R², MAE, and RMSE from a metrics table."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    ranked_r2 = comparison_df.sort_values("R2", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [
        "#1f77b4" if model != "Random Forest Regression" else "#2ca02c"
        for model in ranked_r2["Model"]
    ]
    bars = ax.barh(ranked_r2["Model"], ranked_r2["R2"], color=colors)
    ax.set_xlabel("R² Score (Higher is Better)")
    ax.set_title("Regression Model Comparison — R² Score (Recorded Baseline Results)")
    ax.set_xlim(0, max(0.65, float(ranked_r2["R2"].max()) * 1.15))
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.008, bar.get_y() + bar.get_height() / 2, f"{width:.3f}", va="center")
    fig.tight_layout()
    r2_path = out_dir / "regression_r2_comparison.png"
    fig.savefig(r2_path, dpi=150)
    plt.close(fig)
    saved_paths.append(r2_path)

    ranked_err = comparison_df.sort_values("RMSE", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    axes[0].barh(ranked_err["Model"], ranked_err["MAE"], color="#4c78a8")
    axes[0].set_title("Mean Absolute Error (MAE)")
    axes[0].set_xlabel("MAE (Lower is Better)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for idx, val in enumerate(ranked_err["MAE"]):
        axes[0].text(val + 0.015, idx, f"{val:.3f}", va="center")

    axes[1].barh(ranked_err["Model"], ranked_err["RMSE"], color="#f58518")
    axes[1].set_title("Root Mean Squared Error (RMSE)")
    axes[1].set_xlabel("RMSE (Lower is Better)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    for idx, val in enumerate(ranked_err["RMSE"]):
        axes[1].text(val + 0.02, idx, f"{val:.3f}", va="center")

    fig.suptitle("Regression Error Comparison — MAE and RMSE (Recorded Baseline Results)")
    fig.tight_layout()
    err_path = out_dir / "regression_error_comparison.png"
    fig.savefig(err_path, dpi=150)
    plt.close(fig)
    saved_paths.append(err_path)

    return saved_paths
