"""Binary diabetes target derivation from glyhb."""

import pandas as pd

from src.config import CLASSIFICATION_TARGET, GLYB_THRESHOLD, REGRESSION_TARGET


def create_binary_diabetes_target(
    df: pd.DataFrame,
    glyhb_col: str = REGRESSION_TARGET,
    target_col: str = CLASSIFICATION_TARGET,
    threshold: float = GLYB_THRESHOLD,
) -> pd.DataFrame:
    """Derive a binary classification target from glyhb using a threshold (default 6.5).

    Project assumption:
        - `0`: glyhb < 6.5
        - `1`: glyhb >= 6.5
    This label is a dataset-derived project assumption, not a confirmed clinical diagnosis.
    """
    if glyhb_col not in df.columns:
        raise KeyError(f"Source column '{glyhb_col}' not found in DataFrame.")
    result = df.dropna(subset=[glyhb_col]).copy()
    result[target_col] = (result[glyhb_col] >= threshold).astype(int)
    return result
