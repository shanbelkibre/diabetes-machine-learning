"""Unit tests for data loading, cleaning, leakage prevention, and preprocessing."""

import unittest
import pandas as pd

from src.classification.target import create_binary_diabetes_target
from src.config import RAW_DATA_PATH
from src.data.loader import load_raw_dataset
from src.data.validation import summarize_missing_values
from src.preprocessing.cleaning import clean_diabetes_data
from src.preprocessing.features import (
    identify_feature_types,
    separate_classification_features_target,
    separate_regression_features_target,
)
from src.preprocessing.splitting import split_train_test
from src.preprocessing.transformation import build_preprocessor


class TestPreprocessingWorkflow(unittest.TestCase):
    """Verify data loading, cleaning, splitting, and anti-leakage behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_raw_dataset(RAW_DATA_PATH)

    def test_raw_dataset_shape_and_missing_summary(self) -> None:
        self.assertEqual(self.raw_df.shape, (403, 19))
        missing = summarize_missing_values(self.raw_df)
        self.assertIn("bp.2s", missing.index)
        self.assertEqual(int(missing.loc["glyhb", "Missing_Count"]), 13)

    def test_cleaning_preserves_valid_rows_and_drops_target_nans(self) -> None:
        cleaned = clean_diabetes_data(self.raw_df)
        self.assertEqual(len(cleaned), 390)
        for col in ("id", "bp.2s", "bp.2d"):
            self.assertNotIn(col, cleaned.columns)

        X, y = separate_regression_features_target(cleaned)
        self.assertEqual(X.shape, (390, 15))
        self.assertEqual(y.shape, (390,))
        self.assertEqual(int(y.isnull().sum()), 0)

    def test_split_and_unfitted_preprocessor(self) -> None:
        cleaned = clean_diabetes_data(self.raw_df)
        X, y = separate_regression_features_target(cleaned)
        X_train, X_test, y_train, y_test = split_train_test(X, y)

        self.assertEqual(X_train.shape, (312, 15))
        self.assertEqual(X_test.shape, (78, 15))
        self.assertEqual(len(y_train), 312)
        self.assertEqual(len(y_test), 78)

        num_cols, cat_cols = identify_feature_types(X_train)
        self.assertEqual(len(num_cols), 12)
        self.assertEqual(len(cat_cols), 3)

        preprocessor = build_preprocessor(num_cols, cat_cols)
        X_train_t = preprocessor.fit_transform(X_train)
        X_test_t = preprocessor.transform(X_test)
        self.assertEqual(X_train_t.shape[0], 312)
        self.assertEqual(X_test_t.shape[0], 78)
        self.assertEqual(X_train_t.shape[1], X_test_t.shape[1])

    def test_classification_excludes_glyhb_from_features(self) -> None:
        cleaned = clean_diabetes_data(self.raw_df)
        cls_df = create_binary_diabetes_target(cleaned)
        X_cls, y_cls = separate_classification_features_target(cls_df)

        self.assertNotIn("glyhb", X_cls.columns)
        self.assertNotIn("diabetes_label", X_cls.columns)
        self.assertTrue(set(pd.unique(y_cls)).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
