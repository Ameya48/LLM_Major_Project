"""Exploratory Data Analysis (EDA) and dataset inspection for RetailVision."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_all_raw

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_eda() -> dict:
    """Run full EDA on M5 dataset, save plots to artifacts/ and report to reports/."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw M5 dataset...")
    sales, calendar, prices = load_all_raw(use_evaluation=True)

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

    # Basic stats
    n_rows_sales = len(sales)
    n_products = sales["item_id"].nunique()
    n_stores = sales["store_id"].nunique()
    n_categories = sales["cat_id"].nunique()
    n_depts = sales["dept_id"].nunique()
    n_states = sales["state_id"].nunique()
    n_days = len(day_cols)

    date_min = calendar["date"].min().strftime("%Y-%m-%d")
    date_max = calendar["date"].max().strftime("%Y-%m-%d")
    sales_date_max = calendar.loc[calendar["d"] == day_cols[-1], "date"].iloc[0].strftime("%Y-%m-%d")

    # Missing values & duplicates
    sales_missing = int(sales.isna().sum().sum())
    cal_missing = calendar.isna().sum().to_dict()
    prices_missing = int(prices.isna().sum().sum())

    sales_dups = int(sales.duplicated(subset=["id"]).sum())
    cal_dups = int(calendar.duplicated(subset=["d"]).sum())
    prices_dups = int(prices.duplicated(subset=["store_id", "item_id", "wm_yr_wk"]).sum())

    # Sales matrix stats (memory-efficient numpy operations)
    sales_mat = sales[day_cols].to_numpy(dtype=np.int32)
    total_units_sold = int(sales_mat.sum())
    zero_sales_pct = float((sales_mat == 0).mean() * 100.0)
    mean_daily_sales = float(sales_mat.mean())
    max_daily_sales = int(sales_mat.max())

    # Daily total sales series
    daily_totals = sales_mat.sum(axis=0)
    daily_df = pd.DataFrame({"d": day_cols, "total_sales": daily_totals})
    daily_df = daily_df.merge(
        calendar[["d", "date", "wm_yr_wk", "month", "year", "event_name_1", "event_type_1"]],
        on="d",
        how="left",
    )
    daily_df["is_holiday"] = daily_df["event_name_1"].notna()

    # Weekly & Monthly aggregations
    weekly_df = daily_df.groupby("wm_yr_wk", as_index=False).agg(
        total_sales=("total_sales", "sum"),
        week_start=("date", "min"),
    )
    daily_df["year_month"] = daily_df["date"].dt.to_period("M").astype(str)
    monthly_df = daily_df.groupby("year_month", as_index=False)["total_sales"].sum()

    # Store-wise, Category-wise, Top 10 products
    sales["total_item_sales"] = sales_mat.sum(axis=1)
    store_sales = sales.groupby("store_id", as_index=False)["total_item_sales"].sum().sort_values("total_item_sales", ascending=False)
    cat_sales = sales.groupby("cat_id", as_index=False)["total_item_sales"].sum().sort_values("total_item_sales", ascending=False)
    top_products = sales.groupby("item_id", as_index=False)["total_item_sales"].sum().sort_values("total_item_sales", ascending=False).head(10)

    # Price stats
    price_stats = {
        "count": int(len(prices)),
        "min": float(prices["sell_price"].min()),
        "mean": float(prices["sell_price"].mean()),
        "median": float(prices["sell_price"].median()),
        "max": float(prices["sell_price"].max()),
    }

    # --- Visualizations ---
    sns.set_theme(style="whitegrid")

    # 1. Weekly sales trend
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weekly_df["week_start"], weekly_df["total_sales"], color="#1f77b4", linewidth=1.2)
    ax.set_title("Weekly Total Unit Sales Trend (M5 Dataset)")
    ax.set_xlabel("Week Start Date")
    ax.set_ylabel("Total Units Sold")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_weekly_sales_trend.png", dpi=150)
    plt.close(fig)

    # 2. Monthly sales trend
    fig, ax = plt.subplots(figsize=(11, 4))
    step = max(1, len(monthly_df) // 12)
    ax.plot(range(len(monthly_df)), monthly_df["total_sales"], color="#2ca02c", linewidth=1.5)
    ax.set_xticks(range(0, len(monthly_df), step))
    ax.set_xticklabels(monthly_df["year_month"].iloc[::step], rotation=45, ha="right")
    ax.set_title("Monthly Total Unit Sales Trend")
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Total Units Sold")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_monthly_sales_trend.png", dpi=150)
    plt.close(fig)

    # 3. Top 10 products
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=top_products, x="total_item_sales", y="item_id", palette="Blues_r", ax=ax)
    ax.set_title("Top 10 Products by Total Historical Sales")
    ax.set_xlabel("Total Units Sold")
    ax.set_ylabel("Item ID")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_top10_products.png", dpi=150)
    plt.close(fig)

    # 4. Store-wise sales comparison
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=store_sales, x="store_id", y="total_item_sales", palette="viridis", ax=ax)
    ax.set_title("Store-Wise Total Sales Comparison (10 Stores)")
    ax.set_xlabel("Store ID")
    ax.set_ylabel("Total Units Sold")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_store_sales.png", dpi=150)
    plt.close(fig)

    # 5. Category sales distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=cat_sales, x="cat_id", y="total_item_sales", palette="Set2", ax=ax)
    ax.set_title("Product Category Sales Distribution")
    ax.set_xlabel("Category")
    ax.set_ylabel("Total Units Sold")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_category_sales.png", dpi=150)
    plt.close(fig)

    # 6. Holiday vs Non-Holiday average daily sales
    hol_sales = daily_df.groupby("is_holiday", as_index=False)["total_sales"].mean()
    hol_sales["Day Type"] = hol_sales["is_holiday"].map({True: "Holiday / Event", False: "Regular Day"})
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=hol_sales, x="Day Type", y="total_sales", palette=["#4c72b0", "#dd8452"], ax=ax)
    ax.set_title("Average Daily Total Sales: Holiday vs. Regular Day")
    ax.set_xlabel("")
    ax.set_ylabel("Mean Daily Units Sold (All Stores)")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_holiday_vs_regular.png", dpi=150)
    plt.close(fig)

    # 7. Price vs Sales relationship (item-level average price vs total sales)
    item_avg_price = prices.groupby("item_id", observed=True)["sell_price"].mean().reset_index()
    item_tot_sales = sales.groupby("item_id", as_index=False)["total_item_sales"].sum()
    price_sales = item_tot_sales.merge(item_avg_price, on="item_id", how="inner")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(price_sales["sell_price"], price_sales["total_item_sales"], alpha=0.4, s=15, color="#9467bd")
    ax.set_title("Average Selling Price vs. Total Product Sales")
    ax.set_xlabel("Average Selling Price ($)")
    ax.set_ylabel("Total Units Sold")
    ax.set_yscale("log")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_price_vs_sales.png", dpi=150)
    plt.close(fig)

    # 8. Sales distribution (weekly item-store sales sample)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(daily_df["total_sales"], bins=40, color="#17becf", edgecolor="white")
    ax.set_title("Distribution of Total Daily Network Sales")
    ax.set_xlabel("Total Daily Units Sold")
    ax.set_ylabel("Number of Days")
    plt.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "eda_sales_distribution.png", dpi=150)
    plt.close(fig)

    summary = {
        "n_rows_sales": n_rows_sales,
        "n_products": n_products,
        "n_stores": n_stores,
        "n_categories": n_categories,
        "n_depts": n_depts,
        "n_states": n_states,
        "n_days": n_days,
        "calendar_date_min": date_min,
        "calendar_date_max": date_max,
        "sales_date_max": sales_date_max,
        "total_units_sold": total_units_sold,
        "zero_sales_pct": round(zero_sales_pct, 2),
        "mean_daily_sales": round(mean_daily_sales, 4),
        "max_daily_sales": max_daily_sales,
        "sales_missing": sales_missing,
        "prices_missing": prices_missing,
        "sales_dups": sales_dups,
        "cal_dups": cal_dups,
        "prices_dups": prices_dups,
        "price_stats": price_stats,
        "holiday_days": int(daily_df["is_holiday"].sum()),
        "regular_days": int((~daily_df["is_holiday"]).sum()),
    }

    with open(ARTIFACTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Write dataset_analysis.md
    report = f"""# RetailVision – Dataset Inspection & Exploratory Data Analysis Report

## 1. Dataset Overview
The local dataset is the **M5 Forecasting – Accuracy** dataset located in `m5-forecasting-accuracy/`.

| File | Description | Key Dimensions |
| :--- | :--- | :--- |
| `sales_train_evaluation.csv` | Daily unit sales per product-store | {n_rows_sales:,} rows × {len(sales.columns):,} columns ({n_days:,} days: `d_1` to `d_{n_days}`) |
| `calendar.csv` | Calendar dates, weeks, and special events | {len(calendar):,} rows × {len(calendar.columns)} columns |
| `sell_prices.csv` | Weekly selling prices per store and item | {price_stats['count']:,} rows × {len(prices.columns)} columns |

## 2. Entity & Temporal Coverage
- **Unique Products (`item_id`)**: {n_products:,}
- **Unique Stores (`store_id`)**: {n_stores} across {n_states} states (`CA`, `TX`, `WI`)
- **Product Categories (`cat_id`)**: {n_categories} (`FOODS`, `HOBBIES`, `HOUSEHOLD`)
- **Departments (`dept_id`)**: {n_depts}
- **Sales Date Range**: {date_min} to {sales_date_max} ({n_days:,} days, ~5.3 years)
- **Total Units Sold**: {total_units_sold:,}
- **Zero-Sales Observations**: {zero_sales_pct:.2f}% of daily item-store entries are 0

## 3. Data Quality (Missing Values & Duplicates)
- **Missing Values**:
  - `sales_train_evaluation.csv`: {sales_missing} missing values
  - `sell_prices.csv`: {prices_missing} missing values
  - `calendar.csv`: Missing values exist only in `event_name_1` ({cal_missing.get('event_name_1', 0)}), `event_type_1` ({cal_missing.get('event_type_1', 0)}), `event_name_2` ({cal_missing.get('event_name_2', 0)}), and `event_type_2` ({cal_missing.get('event_type_2', 0)}), which represent non-event days.
- **Duplicate Records**:
  - `sales_train_evaluation.csv` (`id`): {sales_dups}
  - `calendar.csv` (`d`): {cal_dups}
  - `sell_prices.csv` (`store_id`, `item_id`, `wm_yr_wk`): {prices_dups}

## 4. Price Statistics (`sell_price`)
- **Min**: ${price_stats['min']:.2f}
- **Median**: ${price_stats['median']:.2f}
- **Mean**: ${price_stats['mean']:.2f}
- **Max**: ${price_stats['max']:.2f}

## 5. Comparison with University Problem Statement & Limitations
The ITM Skills University Case Study No. 135 describes RetailVision as managing 120 retail outlets across India with 2,500 products, customer footfall, and explicit discount percentages.

**Dataset Limitations Documented:**
1. **Store Count**: M5 contains **10 retail stores** (US states: CA, TX, WI), not 120 Indian outlets.
2. **Product Count**: M5 contains **3,049 products**, exceeding the 2,500-product benchmark.
3. **Customer Footfall**: Not recorded in M5. No synthetic footfall is fabricated.
4. **Discounts**: M5 provides `sell_price` per week, not original MSRP vs. promotional discount percentages. Price changes are tracked as **observed price-change percentages**, not confirmed promotional discounts.

## 6. Generated EDA Visualizations
All plots are saved in `artifacts/`:
- `eda_weekly_sales_trend.png`
- `eda_monthly_sales_trend.png`
- `eda_top10_products.png`
- `eda_store_sales.png`
- `eda_category_sales.png`
- `eda_holiday_vs_regular.png`
- `eda_price_vs_sales.png`
- `eda_sales_distribution.png`
"""
    (REPORTS_DIR / "dataset_analysis.md").write_text(report)
    print("EDA complete. Summary saved to artifacts/eda_summary.json and reports/dataset_analysis.md")
    return summary


if __name__ == "__main__":
    run_eda()
