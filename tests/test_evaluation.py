"""Unit tests for regression and classification evaluation and comparison modules."""

import unittest

from src.classification.comparison import compare_classification_results
from src.classification.evaluation import evaluate_classification_predictions
from src.config import REGRESSION_METRICS_DIR
from src.regression.comparison import (
    compare_regression_results,
    load_recorded_regression_comparison,
)
from src.regression.evaluation import evaluate_regression_predictions


class TestEvaluationAndComparison(unittest.TestCase):
    """Verify metric computation and preserved regression comparison records."""

    def test_evaluate_regression_predictions(self) -> None:
        y_true = [5.0, 6.0, 7.0]
        y_pred = [5.0, 6.5, 6.5]
        metrics = evaluate_regression_predictions(y_true, y_pred)
        self.assertAlmostEqual(metrics["MAE"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["MSE"], 0.5 / 3.0)
        self.assertAlmostEqual(metrics["RMSE"], (0.5 / 3.0) ** 0.5)
        self.assertIn("R2", metrics)

    def test_recorded_regression_comparison_preserves_random_forest(self) -> None:
        df = load_recorded_regression_comparison(
            REGRESSION_METRICS_DIR / "regression_comparison.csv"
        )
        self.assertEqual(len(df), 11)
        rf_row = df[df["Model"] == "Random Forest Regression"].iloc[0]
        self.assertAlmostEqual(float(rf_row["MAE"]), 1.009, places=3)
        self.assertAlmostEqual(float(rf_row["RMSE"]), 1.761, places=3)
        self.assertAlmostEqual(float(rf_row["R2"]), 0.535, places=3)
        self.assertTrue(df["MSE"].isna().all())

        sorted_df = compare_regression_results(df, sort_by="R2")
        self.assertEqual(sorted_df.iloc[0]["Model"], "Random Forest Regression")

    def test_evaluate_classification_predictions(self) -> None:
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        y_prob = [0.1, 0.6, 0.8, 0.9]
        metrics = evaluate_classification_predictions(y_true, y_pred, y_prob=y_prob)
        self.assertAlmostEqual(metrics["Accuracy"], 0.75)
        self.assertEqual(metrics["Confusion_Matrix"], [[1, 1], [0, 2]])
        self.assertIsNotNone(metrics["ROC_AUC"])

        ranked = compare_classification_results(
            [
                {"Model": "A", "F1": 0.70},
                {"Model": "B", "F1": 0.85},
            ],
            sort_by="F1",
        )
        self.assertEqual(ranked.iloc[0]["Model"], "B")


if __name__ == "__main__":
    unittest.main()
