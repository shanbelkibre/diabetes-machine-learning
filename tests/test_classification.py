"""Unit tests for Phase 8 classification pipeline, anti-leakage, CV, and artifacts."""

import json
import unittest
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from src.classification import (
    aggregate_original_feature_importance,
    build_classification_pipeline,
    compute_classification_permutation_importance,
    create_binary_diabetes_target,
    cross_validate_classification_models,
    evaluate_classification_model,
    extract_classification_risk_factors,
    get_classification_models,
    select_best_classifier_from_cv,
)
from src.config import (
    CATEGORICAL_FEATURES,
    CLASSIFICATION_FIGURES_DIR,
    CLASSIFICATION_METRICS_DIR,
    CLASSIFICATION_MODELS_DIR,
    GLYB_THRESHOLD,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
)
from src.data import load_raw_dataset
from src.preprocessing import (
    build_preprocessor,
    clean_diabetes_data,
    identify_feature_types,
    separate_classification_features_target,
    split_train_test,
)


class TestClassificationWorkflow(unittest.TestCase):
    """Verify classification split, zero leakage, per-fold preprocessing, and saved models."""

    @classmethod
    def setUpClass(cls) -> None:
        raw_df = load_raw_dataset(RAW_DATA_PATH)
        cleaned = clean_diabetes_data(raw_df)
        cls_df = create_binary_diabetes_target(cleaned, threshold=GLYB_THRESHOLD)
        cls.X, cls.y = separate_classification_features_target(cls_df)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_train_test(
            cls.X,
            cls.y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=cls.y,
        )
        num_cols, cat_cols = identify_feature_types(cls.X_train)
        cls.preprocessor = build_preprocessor(num_cols, cat_cols)

    def test_no_target_leakage_and_stratified_counts(self) -> None:
        for col in ("glyhb", "id", "bp.2s", "bp.2d", "diabetes_label"):
            self.assertNotIn(col, self.X.columns)
        self.assertEqual(self.X.shape[1], 15)
        self.assertEqual(int((self.y_train == 0).sum()), 260)
        self.assertEqual(int((self.y_train == 1).sum()), 52)
        self.assertEqual(int((self.y_test == 0).sum()), 65)
        self.assertEqual(int((self.y_test == 1).sum()), 13)

    def test_pipeline_preprocessor_remains_unfitted_and_clones_per_fold(self) -> None:
        pipeline = build_classification_pipeline(self.preprocessor, LogisticRegression(max_iter=1000))
        with self.assertRaises(NotFittedError):
            check_is_fitted(pipeline.named_steps["preprocessor"])

        cv_df = cross_validate_classification_models(
            self.X_train,
            self.y_train,
            self.preprocessor,
            models={
                "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            },
            n_splits=5,
            random_state=RANDOM_STATE,
        )
        # Original preprocessor passed into CV must remain unfitted (no fold leakage)
        with self.assertRaises(NotFittedError):
            check_is_fitted(self.preprocessor)
        self.assertEqual(select_best_classifier_from_cv(cv_df), "Logistic Regression")

    def test_saved_artifacts_and_metrics_integrity(self) -> None:
        models = get_classification_models(random_state=RANDOM_STATE)
        self.assertEqual(len(models), 9)

        with open(CLASSIFICATION_MODELS_DIR / "model_manifest.json", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["selected_model"], "AdaBoost")

        best_pipeline = joblib.load(CLASSIFICATION_MODELS_DIR / "best_classifier.joblib")
        metrics = evaluate_classification_model(best_pipeline, self.X_test, self.y_test)
        self.assertEqual((metrics["TN"], metrics["FP"], metrics["FN"], metrics["TP"]), (63, 2, 5, 8))
        self.assertAlmostEqual(metrics["F1"], 16 / 23, places=6)

        test_df = pd.read_csv(CLASSIFICATION_METRICS_DIR / "classification_comparison.csv")
        self.assertEqual(len(test_df), 9)
        dummy_row = test_df[test_df["Model"] == "Dummy Classifier"].iloc[0]
        self.assertAlmostEqual(float(dummy_row["Accuracy"]), 65 / 78, places=6)
        self.assertEqual(float(dummy_row["Recall"]), 0.0)
        self.assertEqual(float(dummy_row["F1"]), 0.0)

    def test_adaboost_interpretation_and_permutation_importance(self) -> None:
        best_pipeline = joblib.load(CLASSIFICATION_MODELS_DIR / "best_classifier.joblib")
        transformed = extract_classification_risk_factors(best_pipeline)
        self.assertEqual(len(transformed), 19)
        self.assertAlmostEqual(float(transformed["Importance"].sum()), 1.0, places=6)
        self.assertEqual(
            transformed["Feature"].head(5).tolist(),
            ["stab.glu", "age", "chol", "bp.1s", "waist"],
        )

        original = aggregate_original_feature_importance(
            transformed, categorical_features=CATEGORICAL_FEATURES
        )
        self.assertEqual(len(original), 15)
        self.assertAlmostEqual(float(original["Importance"].sum()), 1.0, places=6)

        perm = compute_classification_permutation_importance(
            best_pipeline,
            self.X_test,
            self.y_test,
            scoring="f1",
            n_repeats=30,
            random_state=RANDOM_STATE,
        )
        self.assertEqual(len(perm), 15)
        self.assertEqual(perm.iloc[0]["Feature"], "stab.glu")
        self.assertTrue((CLASSIFICATION_METRICS_DIR / "adaboost_transformed_importance.csv").exists())
        self.assertTrue((CLASSIFICATION_METRICS_DIR / "adaboost_original_feature_importance.csv").exists())
        self.assertTrue((CLASSIFICATION_METRICS_DIR / "adaboost_permutation_importance.csv").exists())
        self.assertTrue((CLASSIFICATION_FIGURES_DIR / "adaboost_feature_importance.png").exists())
        self.assertTrue((CLASSIFICATION_FIGURES_DIR / "adaboost_permutation_importance.png").exists())


if __name__ == "__main__":
    unittest.main()
