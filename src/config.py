"""Project configuration, cross-platform paths, and modeling constants."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "diabetes.csv"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REGRESSION_MODELS_DIR: Path = MODELS_DIR / "regression"
CLASSIFICATION_MODELS_DIR: Path = MODELS_DIR / "classification"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
REGRESSION_METRICS_DIR: Path = RESULTS_DIR / "regression" / "metrics"
REGRESSION_FIGURES_DIR: Path = RESULTS_DIR / "regression" / "figures"
CLASSIFICATION_METRICS_DIR: Path = RESULTS_DIR / "classification" / "metrics"
CLASSIFICATION_FIGURES_DIR: Path = RESULTS_DIR / "classification" / "figures"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ARCHIVE_DIR: Path = PROJECT_ROOT / "archive"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

REGRESSION_TARGET: str = "glyhb"
CLASSIFICATION_TARGET: str = "diabetes_label"

# Project-defined threshold for deriving the binary classification label from glyhb.
# Treated as a project assumption rather than an independently confirmed clinical diagnosis.
GLYB_THRESHOLD: float = 6.5

DROP_COLUMNS: tuple[str, ...] = ("id", "bp.2s", "bp.2d")

NUMERIC_FEATURES: tuple[str, ...] = (
    "chol",
    "stab.glu",
    "hdl",
    "ratio",
    "age",
    "height",
    "weight",
    "bp.1s",
    "bp.1d",
    "waist",
    "hip",
    "time.ppn",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "location",
    "gender",
    "frame",
)
