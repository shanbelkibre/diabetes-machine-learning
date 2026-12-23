"""Data cleaning logic separated from feature transformation."""

from collections.abc import Sequence
import pandas as pd

from src.config import DROP_COLUMNS, REGRESSION_TARGET


def clean_diabetes_data(
    df: pd.DataFrame,
    target_col: str = REGRESSION_TARGET,
    drop_cols: Sequence[str] = DROP_COLUMNS,
) -> pd.DataFrame:
    """Clean raw diabetes data while preserving valid clinical measurements.

    - Removes rows where the target (`glyhb`) is missing.
    - Drops identifier and excessive-missingness columns (`id`, `bp.2s`, `bp.2d`).
    - Retains unusual medical values unless clinically or technically justified.
    """
    cleaned = df.dropna(subset=[target_col]).copy()
    existing_drop_cols = [col for col in drop_cols if col in cleaned.columns]
    if existing_drop_cols:
        cleaned = cleaned.drop(columns=existing_drop_cols)
    return cleaned.reset_index(drop=True)
