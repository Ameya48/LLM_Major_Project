"""Data loading utilities for RetailVision M5 Forecasting dataset."""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "m5-forecasting-accuracy"


def get_dataset_paths(data_dir: Optional[Path] = None) -> dict[str, Path]:
    """Return expected paths for M5 dataset files and verify they exist."""
    base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    if not base.exists():
        raise FileNotFoundError(
            f"M5 dataset directory not found at '{base}'. "
            "Ensure 'm5-forecasting-accuracy' is present in the project root."
        )

    files = {
        "calendar": base / "calendar.csv",
        "sell_prices": base / "sell_prices.csv",
        "sales_evaluation": base / "sales_train_evaluation.csv",
        "sales_validation": base / "sales_train_validation.csv",
        "sample_submission": base / "sample_submission.csv",
    }
    missing = [name for name, path in files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required M5 dataset file(s) in '{base}': {', '.join(missing)}"
        )
    return files


def load_calendar(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load calendar.csv with parsed dates."""
    paths = get_dataset_paths(data_dir)
    df = pd.read_csv(paths["calendar"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_sell_prices(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load sell_prices.csv with memory-efficient dtypes."""
    paths = get_dataset_paths(data_dir)
    dtypes = {
        "store_id": "category",
        "item_id": "category",
        "wm_yr_wk": "int32",
        "sell_price": "float32",
    }
    return pd.read_csv(paths["sell_prices"], dtype=dtypes)


def load_sales_wide(
    data_dir: Optional[Path] = None,
    use_evaluation: bool = True,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load wide-format M5 sales data (evaluation or validation)."""
    paths = get_dataset_paths(data_dir)
    key = "sales_evaluation" if use_evaluation else "sales_validation"
    return pd.read_csv(paths[key], nrows=nrows)


def load_all_raw(
    data_dir: Optional[Path] = None,
    use_evaluation: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load sales, calendar, and sell_prices DataFrames."""
    sales = load_sales_wide(data_dir=data_dir, use_evaluation=use_evaluation)
    calendar = load_calendar(data_dir=data_dir)
    prices = load_sell_prices(data_dir=data_dir)
    return sales, calendar, prices
