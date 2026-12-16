# Academic Project Report
## Case Study No. 135: RetailVision – AI-Based Customer Purchase Forecasting

**Institution:** ITM Skills University – School of Future Tech  
**Program:** B.Tech CSE (2024–28)  
**Course:** LLMs, RAG & Agentic AI  
**Topic:** Regression, Customer Analytics, Feature Engineering and Predictive Modelling (CO2)  
**Industry:** Retail and E-Commerce  

---

## 1. Executive Summary
**RetailVision** is an end-to-end machine learning system designed to forecast weekly product demand. In the university case study, RetailVision manages 120 retail outlets across India and seeks to prevent both overstocking and stockouts. In this implementation, we built a complete, leakage-free forecasting pipeline and interactive Streamlit dashboard using the local **M5 Forecasting – Accuracy** dataset (`3,049` products, `10` stores, `1,941` daily observations aggregated to `6,719,161` weekly records), trained three regression models (**Linear Regression**, **Random Forest**, and **Gradient Boosting**), and evaluated them chronologically on unseen test data.

---

## 2. Task 135.1 – Problem Identification

### Why is Product Demand Forecasting a Regression Problem?
Product demand forecasting is a **supervised regression problem** because:
1. **Continuous Numerical Target**: The target variable—weekly units sold (`weekly_sales`)—is a non-negative numerical quantity (0 or greater) rather than a discrete class label.
2. **Functional Mapping**: The goal is to learn a mapping from historical numerical and categorical predictors (price, calendar/festival indicators, and lagged sales) to an exact expected demand volume.
3. **Distance-Based Error Metrics**: Model accuracy is measured by how close the predicted quantity is to the actual quantity using regression metrics such as **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)**, rather than classification accuracy.

---

## 3. Task 135.2 – Feature Engineering

### (a) Five Key Features Influencing Product Sales
1. **`Previous_Week_Sales` (Lag-1 Sales)**: Captures immediate short-term demand momentum and item popularity.
2. **`Previous_4_Week_Average` (4-Week Rolling Mean)**: Smooths out single-week volatility to represent the recent baseline demand.
3. **`Selling_Price`**: Reflects price elasticity—higher prices generally reduce unit demand, while lower prices increase it.
4. **`Festival_Flag` / `Festival_Type`**: Captures demand spikes during holidays and cultural/national events.
5. **`Previous_Year_Sales` (Lag-52 Sales)**: Captures annual seasonality (e.g., recurring seasonal peaks).

*(Our full pipeline engineers **14 leakage-free features** documented in `reports/feature_engineering.md`.)*

### (b) Representing Festival Seasons and Discount Offers
- **Festival Seasons**: Represented using a binary indicator **`Festival_Flag`** (`1` if a calendar event occurs during the week, `0` otherwise) paired with a categorical feature **`Festival_Type`** (`None`, `Cultural`, `National`, `Religious`, `Sporting`) derived from `calendar.csv`.
- **Discount Offers**: Because the M5 dataset provides weekly `sell_price` without explicit original MSRP or promotional flags, we represent price reductions transparently using:
  - **`Price_Change_Percentage`**: Week-over-week percentage change in `sell_price`.
  - **`Price_Drop_Indicator`**: A binary proxy (`1` when `Price_Change_Percentage < -0.02`, i.e., a >2% price drop), explicitly documented as an observed price-drop proxy rather than a verified promotional campaign.

### (c) Why Historical Sales Should Be Considered
Historical sales are the strongest predictors of future demand because:
1. **Autocorrelation & Momentum**: Products that sold well last week or over the past month tend to continue selling at similar rates.
2. **Seasonality**: Year-over-year lags (`Previous_Year_Sales`) capture recurring annual cycles.
3. **Zero Target Leakage**: By computing all lag features strictly from past observations (`shift >= 1` grouped by `(item_id, store_id)`), the model learns genuine temporal patterns without peeking at future data.

---

## 4. Task 135.3 – Model Evaluation

### Experimental Setup (M5 Dataset)
- **Dataset**: `5,136,472` weekly records with 14 features after lag-window alignment.
- **Chronological Split**: 70% Train, 15% Validation (hyperparameter tuning), 15% Test (untouched final evaluation).
- **Note on Dataset Scale**: The university case study benchmarks (MAE 65–125) were measured on aggregated outlet data (120 outlets, 2,500 products), whereas our implementation predicts granular `(item_id, store_id)` weekly unit sales in M5.

### Model Comparison Results

| Model | Actual Test MAE (M5) | Actual Test RMSE (M5) | University Benchmark MAE | University Benchmark RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | 3.6019 | 8.2889 | 125 | 190 |
| **Random Forest** | **3.4603** | **8.2055** | 82 | 130 |
| **Gradient Boosting** | 3.4879 | 8.2813 | 65 | 105 |

### (a) Best-Performing Model
- In our **M5 implementation**, **Random Forest** achieved the lowest Test MAE (**3.4603**) and lowest Test RMSE (**8.2055**), making it the best-performing model on unseen test data.
- In the **university benchmark table**, **Gradient Boosting** achieved the lowest error (MAE 65, RMSE 105). Both results demonstrate that non-linear tree ensembles outperform Linear Regression.

### (b) Difference Between MAE and RMSE
- **Mean Absolute Error (MAE)**:
  `MAE = (1 / n) × Σ |Actual - Predicted|`
  Measures the average absolute magnitude of prediction errors in the same units as the target (units sold), treating all errors linearly.
- **Root Mean Squared Error (RMSE)**:
  `RMSE = √[(1 / n) × Σ (Actual - Predicted)²]`
  Squares each error before averaging and taking the square root, also returning a value in units sold.

### (c) Why RMSE Is More Sensitive to Large Prediction Errors
Because RMSE **squares** the residuals `(Actual - Predicted)²` before averaging, large errors (outliers, such as sudden holiday demand spikes) are penalized quadratically rather than linearly. Consequently, a few large misses will disproportionately increase RMSE compared to MAE.

---

## 5. Task 135.4 – Business Application

Accurate demand forecasting directly improves retail operations:
1. **Reduced Overstocking & Holding Costs**: Ordering aligned with predicted demand prevents excess inventory from tying up capital and warehouse space.
2. **Fewer Stockouts & Shortage Costs**: Anticipating demand spikes (e.g., during festivals or price drops) ensures high-demand items remain available.
3. **Improved Product Availability & Customer Satisfaction**: Consistent shelf availability builds customer trust and prevents lost sales.
4. **Data-Driven Replenishment**: Our `Inventory Insights` module (`src/business_analysis.py`) calculates target stock, expected shortages, and suggested replenishment quantities while comparing a static mean baseline (Scenario A) against RetailVision forecasts (Scenario B).

---

## 6. System Architecture & Deliverables
- **Source Code**: `src/` (`data_loader.py`, `eda.py`, `preprocessing.py`, `feature_engineering.py`, `model_training.py`, `model_evaluation.py`, `forecasting.py`, `business_analysis.py`)
- **Interactive Application**: 6-page Streamlit dashboard (`app/dashboard.py`)
- **Saved Models**: `models/` (`linear_regression.pkl`, `random_forest.pkl`, `gradient_boosting.pkl`, `best_model.pkl`)
- **Academic Deliverables**:
  - `reports/feature_engineering.md` (Feature Selection Plan)
  - `reports/model_comparison.md` (Regression Model Comparison)
  - `reports/business_proposal.md` (Retail Demand Forecasting Proposal)
- **Verification**: All 5 automated unit and integration tests in `tests/test_retailvision.py` passed (`python3 -m unittest discover -s tests -v`).

---

## 7. Step-by-Step Code Implementation Walkthrough

This section explains how the end-to-end pipeline is implemented in the codebase and where each step lives.

### Step 1: Loading the Raw Data (`src/data_loader.py`)
- **`get_dataset_paths()`**: Verifies that `m5-forecasting-accuracy/` and all required CSV files (`calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv`) are present.
- **`load_calendar()`, `load_sell_prices()`, `load_sales_wide()`**: Load the raw files using memory-efficient data types (`float32`, `int32`, `category`) without modifying the original dataset.

### Step 2: Exploratory Data Analysis (`src/eda.py`)
- **`run_eda()`**: Calculates dataset dimensions (`3,049` products, `10` stores, `1,941` days), checks missing values and duplicates, generates 8 visualizations in `artifacts/`, and writes `reports/dataset_analysis.md`.

### Step 3: Daily-to-Weekly Preprocessing (`src/preprocessing.py`)
- **`aggregate_daily_to_weekly()`**: Groups the 1,941 daily columns (`d_1`–`d_1941`) by week (`wm_yr_wk`) and sums them horizontally—reducing ~59M daily rows to `6,719,161` weekly records.
- **`build_weekly_calendar()`**: Aggregates daily holiday/event flags to the weekly level and merges them with `sell_prices.csv`, saving `data/processed/weekly_sales_processed.parquet`.

### Step 4: Feature Engineering (`src/feature_engineering.py`)
- **`create_features()`**: Builds **14 leakage-free features** (`Product_ID`, `Store_ID`, `Product_Category`, `Selling_Price`, `Price_Change_Percentage`, `Week_Number`, `Month`, `Festival_Flag`, `Festival_Type`, `Price_Drop_Indicator`, `Previous_Week_Sales`, `Previous_2_Week_Sales`, `Previous_4_Week_Average`, `Previous_Year_Sales`).
- All sales lag features use `.shift(1)` or greater grouped by `(item_id, store_id)` so no future data leaks into training. Saves `data/processed/weekly_features.parquet` (`5,136,472` rows).

### Step 5: Model Training & Selection (`src/model_training.py`)
- **`chronological_split()`**: Splits the data by time (`70%` Train, `15%` Validation, `15%` Test) instead of random splitting.
- **`build_preprocessor()`**: Encodes categorical columns (`OrdinalEncoder`) and scales numerical columns (`StandardScaler`) inside a scikit-learn `Pipeline` fitted only on training data.
- **`train_all_models()`**: Trains **Linear Regression**, **Random Forest**, and **Gradient Boosting**, tunes hyperparameters on the validation set, evaluates on the untouched test set, and saves all models in `models/`.

### Step 6: Model Evaluation (`src/model_evaluation.py`)
- **`generate_evaluation_plots()`**: Generates MAE/RMSE comparison charts, Actual vs. Predicted scatter plots, residual distributions, and feature importance charts in `artifacts/`.

### Step 7: Forecasting & Inventory Simulation (`src/forecasting.py`, `src/business_analysis.py`)
- **`forecast_future_weeks()`**: Uses recursive forecasting—predicting week 1, then feeding that prediction into `Previous_Week_Sales` to predict week 2, and so on.
- **`calculate_inventory_plan()` & `simulate_inventory_scenarios()`**: Computes target stock, expected shortages, suggested replenishment, and compares Scenario A (static mean ordering) vs. Scenario B (RetailVision).

### Step 8: Interactive Dashboard & Automated Tests (`app/dashboard.py`, `tests/test_retailvision.py`)
- **`app/dashboard.py`**: 6-page Streamlit application (*Executive Dashboard*, *Sales Analytics*, *Demand Forecasting*, *Model Comparison*, *Inventory Insights*, *About & Methodology*).
- **`tests/test_retailvision.py`**: 5 automated unit and integration tests verifying data loading, zero-leakage feature engineering, forecasting, and inventory calculations.
