"""Memory-efficient daily-to-weekly preprocessing for RetailVision M5 dataset."""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from src.data_loader import load_all_raw

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def build_weekly_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily calendar.csv to weekly (wm_yr_wk) level."""
    cal = calendar.copy()
    cal["has_event"] = cal["event_name_1"].notna().astype(np.int8)
    cal["event_type_clean"] = cal["event_type_1"].fillna("None")

    weekly_cal = (
        cal.sort_values("date")
        .groupby("wm_yr_wk", as_index=False)
        .agg(
            week_start=("date", "min"),
            month=("month", "first"),
            year=("year", "first"),
            festival_flag=("has_event", "max"),
            festival_type=("event_type_clean", lambda s: next((x for x in s if x != "None"), "None")),
        )
    )
    weekly_cal["week_number"] = weekly_cal["week_start"].dt.isocalendar().week.astype(np.int16)
    return weekly_cal


def aggregate_daily_to_weekly(
    data_dir: Optional[Path] = None,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Convert wide daily M5 sales into a long weekly dataset merged with prices and calendar.

    Uses horizontal numpy summation by wm_yr_wk to avoid melting 59M+ daily rows.
    """
    sales, calendar, prices = load_all_raw(data_dir=data_dir, use_evaluation=True)
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    # Map each d_i column to its wm_yr_wk
    d_to_wk = calendar.set_index("d")["wm_yr_wk"].to_dict()
    weeks = sorted({d_to_wk[d] for d in day_cols})

    # Group day columns by week
    wk_to_cols: dict[int, list[str]] = {w: [] for w in weeks}
    for d in day_cols:
        wk_to_cols[d_to_wk[d]].append(d)

    # Sum daily sales horizontally per week
    weekly_matrix = np.empty((len(sales), len(weeks)), dtype=np.int32)
    for idx, w in enumerate(weeks):
        cols = wk_to_cols[w]
        weekly_matrix[:, idx] = sales[cols].to_numpy(dtype=np.int32).sum(axis=1)

    meta_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    weekly_wide = pd.DataFrame(weekly_matrix, columns=[str(w) for w in weeks])
    weekly_wide = pd.concat([sales[meta_cols].reset_index(drop=True), weekly_wide], axis=1)

    # Melt weekly wide -> long
    weekly_long = weekly_wide.melt(
        id_vars=meta_cols,
        var_name="wm_yr_wk",
        value_name="weekly_sales",
    )
    weekly_long["wm_yr_wk"] = weekly_long["wm_yr_wk"].astype(np.int32)
    weekly_long["weekly_sales"] = weekly_long["weekly_sales"].astype(np.int32)

    # Merge sell_prices (inner join removes pre-launch weeks where item was not sold)
    weekly_long["store_id"] = weekly_long["store_id"].astype("category")
    weekly_long["item_id"] = weekly_long["item_id"].astype("category")
    weekly_long = weekly_long.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="inner",
    )

    # Merge weekly calendar
    weekly_cal = build_weekly_calendar(calendar)
    weekly_long = weekly_long.merge(weekly_cal, on="wm_yr_wk", how="left")

    # Sort chronologically per series for safe lag computation
    weekly_long = weekly_long.sort_values(["id", "wm_yr_wk"]).reset_index(drop=True)

    out_path = save_path or (PROCESSED_DIR / "weekly_sales_processed.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weekly_long.to_parquet(out_path, index=False)
    print(f"Saved weekly processed dataset to {out_path} ({len(weekly_long):,} rows)")
    return weekly_long


if __name__ == "__main__":
    aggregate_daily_to_weekly()
