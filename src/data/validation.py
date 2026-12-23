"""Dataset schema, duplicate, and missing-value validation helpers."""

from collections.abc import Sequence
from typing import Any
import pandas as pd


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of columns with missing values sorted by percentage."""
    missing = pd.DataFrame(
        {
            "Missing_Count": df.isnull().sum(),
            "Missing_Percentage": (df.isnull().mean() * 100).round(2),
        }
    )
    return missing[missing["Missing_Count"] > 0].sort_values(
        "Missing_Percentage",
        ascending=False,
    )


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Collect structural metadata for Phase 2 data inspection."""
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_summary": summarize_missing_values(df),
    }


def validate_schema(
    df: pd.DataFrame,
    required_columns: Sequence[str] | None = None,
) -> None:
    """Verify that the DataFrame is non-empty and contains expected columns."""
    if df.empty:
        raise ValueError("Dataset is empty.")
    if required_columns is None:
        return
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
