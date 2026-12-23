"""Classification model comparison tables and plotting utilities."""

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASSIFICATION_FIGURES_DIR


def compare_classification_results(
    results: list[dict[str, Any]] | pd.DataFrame,
    sort_by: str = "F1",
) -> pd.DataFrame:
    """Rank classification models by F1, Recall, ROC_AUC, or Accuracy."""
    df = pd.DataFrame(results).copy()
    if df.empty or sort_by not in df.columns:
        return df
    tie_breaker = "Recall" if sort_by != "Recall" and "Recall" in df.columns else sort_by
    return df.sort_values([sort_by, tie_breaker], ascending=[False, False]).reset_index(drop=True)


def plot_classification_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "F1",
    output_dir: Path | str = CLASSIFICATION_FIGURES_DIR,
) -> Path:
    """Save a horizontal bar chart comparing classification models on a metric."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ranked = comparison_df.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [
        "#7f7f7f" if m == "Dummy Classifier" else "#1f77b4"
        for m in ranked["Model"]
    ]
    bars = ax.barh(ranked["Model"], ranked[metric], color=colors)
    ax.set_xlabel(metric)
    ax.set_title(f"Classification Model Comparison — {metric} (Test Set)")
    ax.set_xlim(0, 1.08)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f"{width:.3f}", va="center")
    fig.tight_layout()

    out_path = out_dir / f"classification_{metric.lower()}_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_classification_metrics_summary(
    comparison_df: pd.DataFrame,
    output_dir: Path | str = CLASSIFICATION_FIGURES_DIR,
) -> Path:
    """Save a side-by-side comparison of Accuracy, Precision, Recall, F1, and ROC_AUC."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ordered = comparison_df.sort_values("F1", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    y_pos = np.arange(len(ordered))
    height = 0.25
    axes[0].barh(y_pos - height, ordered["Precision"], height=height, label="Precision", color="#4c78a8")
    axes[0].barh(y_pos, ordered["Recall"], height=height, label="Recall", color="#f58518")
    axes[0].barh(y_pos + height, ordered["F1"], height=height, label="F1", color="#54a24b")
    axes[0].set_yticks(y_pos, labels=ordered["Model"])
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Positive-Class Detection (Precision, Recall, F1)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(y_pos - 0.16, ordered["Accuracy"], height=0.32, label="Accuracy", color="#72b7b2")
    axes[1].barh(y_pos + 0.16, ordered["ROC_AUC"].fillna(0.0), height=0.32, label="ROC-AUC", color="#b279a2")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Score")
    axes[1].set_title("Overall Discrimination (Accuracy vs. ROC-AUC)")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Held-Out Test Classification Metrics Comparison (All 9 Models)")
    fig.tight_layout()
    out_path = out_dir / "classification_metrics_summary.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    model_name: str,
    output_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a 2x2 confusion matrix heatmap."""
    matrix = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["< 6.5 (0)", ">= 6.5 (1)"])
    ax.set_yticks([0, 1], labels=["< 6.5 (0)", ">= 6.5 (1)"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}")

    thresh = matrix.max() / 2.0 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > thresh else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=12)

    fig.tight_layout()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
    return fig
