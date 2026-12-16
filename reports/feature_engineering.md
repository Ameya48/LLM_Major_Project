# RetailVision – Feature Selection & Engineering Plan (Deliverable 1)

## 1. Overview
To forecast weekly product demand (`weekly_sales`) for **RetailVision**, we engineered **14 leakage-free input features** from the M5 Forecasting – Accuracy dataset (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`).

## 2. Selected 14 Features

| No. | Feature Name | Data Type | Source Column(s) | Engineering Method | Importance in Demand Forecasting |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `Product_ID` | Categorical (`str`) | `item_id` | Ordinal-encoded in `ColumnTransformer` | Captures item-specific baseline demand |
| 2 | `Store_ID` | Categorical (`str`) | `store_id` | Ordinal-encoded in `ColumnTransformer` | Captures store-level volume differences |
| 3 | `Product_Category` | Categorical (`str`) | `cat_id` | Ordinal-encoded in `ColumnTransformer` | Captures category-level seasonality (`FOODS`, `HOBBIES`, `HOUSEHOLD`) |
| 4 | `Selling_Price` | Numerical (`float32`) | `sell_price` | Direct weekly selling price | Price elasticity directly affects purchase volume |
| 5 | `Price_Change_Percentage` | Numerical (`float32`) | `sell_price` | `(price_t - price_{t-1}) / price_{t-1}` | Captures short-term price increases or reductions |
| 6 | `Week_Number` | Numerical (`int16`) | `date` | ISO week of year (`1–52`) | Captures annual seasonal cycles |
| 7 | `Month` | Numerical (`int8`) | `month` | Calendar month (`1–12`) | Captures monthly shopping patterns |
| 8 | `Festival_Flag` | Binary (`int8`) | `event_name_1` | `1` if any event occurs in the week, else `0` | Holidays drive demand spikes |
| 9 | `Festival_Type` | Categorical (`str`) | `event_type_1` | First event type in week (`None`, `Cultural`, `National`, `Religious`, `Sporting`) | Different holiday types impact categories differently |
| 10 | `Price_Drop_Indicator` | Binary (`int8`) | `sell_price` | `1` if `Price_Change_Percentage < -0.02`, else `0` | **Transparent proxy** for `Promotion_Flag` |
| 11 | `Previous_Week_Sales` | Numerical (`float32`) | `weekly_sales` | `shift(1)` grouped by `(item_id, store_id)` | Strongest short-term autoregressive signal |
| 12 | `Previous_2_Week_Sales` | Numerical (`float32`) | `weekly_sales` | `shift(2)` grouped by `(item_id, store_id)` | Captures recent 2-week momentum |
| 13 | `Previous_4_Week_Average` | Numerical (`float32`) | `weekly_sales` | Rolling mean of `shift(1)` over 4 weeks | Smooths weekly noise into a monthly baseline |
| 14 | `Previous_Year_Sales` | Numerical (`float32`) | `weekly_sales` | `shift(52)` grouped by `(item_id, store_id)` | Captures year-over-year seasonality |

## 3. Missing Feature Limitations & Leakage Prevention
- **No Promotional Flag in M5**: `Price_Drop_Indicator` is explicitly labelled as an observed price-drop proxy (>2% week-over-week reduction), not a verified promotional campaign.
- **No Customer Footfall**: M5 does not record store footfall; no synthetic footfall was fabricated.
- **Zero Target Leakage**: All sales lag features use `shift(1)` or greater, ensuring no future observations leak into training or evaluation.
