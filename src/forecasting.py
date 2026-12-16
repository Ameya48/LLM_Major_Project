"""Recursive multi-week demand forecasting module for RetailVision."""

from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import FEATURE_COLUMNS

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_trained_model(model_name: str = "best_model"):
    """Load a saved scikit-learn Pipeline from models/."""
    filename = f"{model_name}.pkl" if not model_name.endswith(".pkl") else model_name
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model '{path}' not found. Run 'python3 -m src.model_training' first."
        )
    return joblib.load(path)


def forecast_future_weeks(
    history_df: pd.DataFrame,
    model,
    n_weeks: int = 4,
    assumed_price: Optional[float] = None,
    festival_flag: int = 0,
    festival_type: str = "None",
) -> pd.DataFrame:
    """
    Generate recursive multi-week forecasts for a single (item_id, store_id) series.

    Uses only historical sales and prior predictions for lag features (zero future leakage).
    """
    if history_df.empty:
        raise ValueError("Historical data for the selected product and store is empty.")
    if n_weeks < 1 or n_weeks > 52:
        raise ValueError("Forecast horizon n_weeks must be between 1 and 52.")

    hist = history_df.sort_values("wm_yr_wk").copy()
    sales_buffer = list(hist["weekly_sales"].astype(float).values)
    last_row = hist.iloc[-1]

    last_date = pd.to_datetime(last_row["week_start"])
    base_price = float(assumed_price) if assumed_price is not None else float(last_row["Selling_Price"])
    prev_price = float(last_row["Selling_Price"])
    price_chg = (base_price - prev_price) / prev_price if prev_price > 0 else 0.0
    price_drop_ind = int(price_chg < -0.02)

    forecasts = []
    for step in range(1, n_weeks + 1):
        future_date = last_date + pd.Timedelta(weeks=step)
        week_num = int(future_date.isocalendar().week)
        month = int(future_date.month)

        lag_1 = sales_buffer[-1]
        lag_2 = sales_buffer[-2] if len(sales_buffer) >= 2 else lag_1
        lag_4_avg = float(np.mean(sales_buffer[-4:]))
        lag_52 = sales_buffer[-52] if len(sales_buffer) >= 52 else lag_4_avg

        row = pd.DataFrame([{
            "Product_ID": str(last_row["Product_ID"]),
            "Store_ID": str(last_row["Store_ID"]),
            "Product_Category": str(last_row["Product_Category"]),
            "Selling_Price": base_price,
            "Price_Change_Percentage": price_chg if step == 1 else 0.0,
            "Week_Number": week_num,
            "Month": month,
            "Festival_Flag": int(festival_flag),
            "Festival_Type": str(festival_type),
            "Price_Drop_Indicator": price_drop_ind if step == 1 else 0,
            "Previous_Week_Sales": lag_1,
            "Previous_2_Week_Sales": lag_2,
            "Previous_4_Week_Average": lag_4_avg,
            "Previous_Year_Sales": lag_52,
        }])[FEATURE_COLUMNS]

        pred = float(max(0.0, model.predict(row)[0]))
        sales_buffer.append(pred)

        forecasts.append({
            "Forecast_Week": step,
            "Week_Start": future_date.strftime("%Y-%m-%d"),
            "Predicted_Weekly_Sales": round(pred, 2),
        })

    return pd.DataFrame(forecasts)
