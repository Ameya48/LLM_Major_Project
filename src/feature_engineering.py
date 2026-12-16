"""Feature engineering pipeline for RetailVision (14 leakage-free features)."""

from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

FEATURE_COLUMNS: List[str] = [
    "Product_ID",
    "Store_ID",
    "Product_Category",
    "Selling_Price",
    "Price_Change_Percentage",
    "Week_Number",
    "Month",
    "Festival_Flag",
    "Festival_Type",
    "Price_Drop_Indicator",
    "Previous_Week_Sales",
    "Previous_2_Week_Sales",
    "Previous_4_Week_Average",
    "Previous_Year_Sales",
]

TARGET_COLUMN = "weekly_sales"


def create_features(df: pd.DataFrame, drop_na_lags: bool = True) -> pd.DataFrame:
    """
    Engineer 14 model input features from weekly processed M5 data.

    All lag features are computed strictly from past observations (shift >= 1)
    grouped by series `id` sorted chronologically by `wm_yr_wk`.
    """
    data = df.sort_values(["id", "wm_yr_wk"]).copy()

    # 1-3: Categorical identifiers (raw string/category preserved for pipeline encoding)
    data["Product_ID"] = data["item_id"].astype(str)
    data["Store_ID"] = data["store_id"].astype(str)
    data["Product_Category"] = data["cat_id"].astype(str)

    # 4: Selling_Price
    data["Selling_Price"] = data["sell_price"].astype(np.float32)

    # 5: Price_Change_Percentage (vs previous week for same item-store)
    prev_price = data.groupby("id", sort=False)["Selling_Price"].shift(1)
    data["Price_Change_Percentage"] = (
        ((data["Selling_Price"] - prev_price) / prev_price.replace(0, np.nan))
        .fillna(0.0)
        .astype(np.float32)
    )

    # 6-7: Calendar features
    data["Week_Number"] = data["week_number"].astype(np.int16)
    data["Month"] = data["month"].astype(np.int8)

    # 8-9: Festival features
    data["Festival_Flag"] = data["festival_flag"].astype(np.int8)
    data["Festival_Type"] = data["festival_type"].fillna("None").astype(str)

    # 10: Price_Drop_Indicator (transparent proxy for Promotion_Flag: >2% price drop)
    data["Price_Drop_Indicator"] = (data["Price_Change_Percentage"] < -0.02).astype(np.int8)

    # 11-14: Historical sales lag features (strictly past observations)
    grp_sales = data.groupby("id", sort=False)["weekly_sales"]
    data["Previous_Week_Sales"] = grp_sales.shift(1).astype(np.float32)
    data["Previous_2_Week_Sales"] = grp_sales.shift(2).astype(np.float32)
    data["Previous_4_Week_Average"] = (
        grp_sales.shift(1).rolling(window=4, min_periods=1).mean().reset_index(level=0, drop=True)
        if False
        else grp_sales.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean()).astype(np.float32)
    )
    data["Previous_Year_Sales"] = grp_sales.shift(52).astype(np.float32)

    if drop_na_lags:
        data = data.dropna(
            subset=[
                "Previous_Week_Sales",
                "Previous_2_Week_Sales",
                "Previous_4_Week_Average",
                "Previous_Year_Sales",
            ]
        ).reset_index(drop=True)

    return data


def run_feature_engineering(
    input_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load weekly processed data, engineer 14 features, and save to parquet."""
    in_file = input_path or (PROCESSED_DIR / "weekly_sales_processed.parquet")
    if not in_file.exists():
        raise FileNotFoundError(f"Processed weekly dataset not found at '{in_file}'. Run src.preprocessing first.")

    df = pd.read_parquet(in_file)
    featured = create_features(df, drop_na_lags=True)

    out_file = output_path or (PROCESSED_DIR / "weekly_features.parquet")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(out_file, index=False)
    print(f"Saved featured dataset to {out_file} ({len(featured):,} rows, 14 features)")
    return featured


if __name__ == "__main__":
    run_feature_engineering()
