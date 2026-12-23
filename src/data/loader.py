"""Functions for loading raw and processed datasets using relative paths."""

from pathlib import Path
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_PATH


def load_raw_dataset(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw diabetes CSV dataset without modifying it."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)


def load_processed_dataset(
    filename: str,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> pd.DataFrame:
    """Load a processed dataset artifact from data/processed/."""
    csv_path = Path(processed_dir) / filename
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)
