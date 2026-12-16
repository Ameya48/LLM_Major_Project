# RetailVision – Dataset Inspection & Exploratory Data Analysis Report

## 1. Dataset Overview
The local dataset is the **M5 Forecasting – Accuracy** dataset located in `m5-forecasting-accuracy/`.

| File | Description | Key Dimensions |
| :--- | :--- | :--- |
| `sales_train_evaluation.csv` | Daily unit sales per product-store | 30,490 rows × 1,948 columns (1,941 days: `d_1` to `d_1941`) |
| `calendar.csv` | Calendar dates, weeks, and special events | 1,969 rows × 14 columns |
| `sell_prices.csv` | Weekly selling prices per store and item | 6,841,121 rows × 4 columns |

## 2. Entity & Temporal Coverage
- **Unique Products (`item_id`)**: 3,049
- **Unique Stores (`store_id`)**: 10 across 3 states (`CA`, `TX`, `WI`)
- **Product Categories (`cat_id`)**: 3 (`FOODS`, `HOBBIES`, `HOUSEHOLD`)
- **Departments (`dept_id`)**: 7
- **Sales Date Range**: 2011-01-29 to 2016-05-22 (1,941 days, ~5.3 years)
- **Total Units Sold**: 66,927,173
- **Zero-Sales Observations**: 68.00% of daily item-store entries are 0

## 3. Data Quality (Missing Values & Duplicates)
- **Missing Values**:
  - `sales_train_evaluation.csv`: 0 missing values
  - `sell_prices.csv`: 0 missing values
  - `calendar.csv`: Missing values exist only in `event_name_1` (1807), `event_type_1` (1807), `event_name_2` (1964), and `event_type_2` (1964), which represent non-event days.
- **Duplicate Records**:
  - `sales_train_evaluation.csv` (`id`): 0
  - `calendar.csv` (`d`): 0
  - `sell_prices.csv` (`store_id`, `item_id`, `wm_yr_wk`): 0

## 4. Price Statistics (`sell_price`)
- **Min**: $0.01
- **Median**: $3.47
- **Mean**: $4.41
- **Max**: $107.32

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
