"""Feature/target separation and feature-type identification helpers."""

from collections.abc import Sequence
import pandas as pd

from src.config import CLASSIFICATION_TARGET, REGRESSION_TARGET


def separate_regression_features_target(
    df: pd.DataFrame,
    target_col: str = REGRESSION_TARGET,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features X and continuous target y for GlyHb regression."""
    if target_col not in df.columns:
        raise KeyError(f"Regression target column '{target_col}' not found.")
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    return X, y


def separate_classification_features_target(
    df: pd.DataFrame,
    target_col: str = CLASSIFICATION_TARGET,
    leak_cols: Sequence[str] = (REGRESSION_TARGET,),
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate classification features X and binary target y.

    Explicitly removes `glyhb` (and any listed leakage columns) from X because
    the binary classification label is derived from `glyhb`.
    """
    if target_col not in df.columns:
        raise KeyError(f"Classification target column '{target_col}' not found.")
    cols_to_drop = [target_col, *[col for col in leak_cols if col in df.columns]]
    X = df.drop(columns=cols_to_drop).copy()
    y = df[target_col].copy()
    return X, y


def identify_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical feature column names."""
    numeric_features = X.select_dtypes(include=["int64", "float64", "number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "str", "string", "category"]
    ).columns.tolist()
    return numeric_features, categorical_features
