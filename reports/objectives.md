# RetailVision – Case Study Objectives Guide (`objectives.md`)

Based on **ITM Skills University Case Study No. 135** (`LLM_ProblemSource.jpeg`), here is how each of the **3 Objectives** is achieved in your project, and exactly how to demonstrate each one to the panelists in **both the Frontend and the Code**.

---

## Objective 1: Understand Regression-Based Forecasting

### Answer (According to RetailVision)
Product demand forecasting predicts a continuous numerical quantity (`weekly_sales` >= 0) for each product and store. We implemented and compared three regression algorithms—**Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor**—trained chronologically on historical M5 weekly data (`70%` train, `15%` validation, `15%` test) to forecast future weekly demand without data leakage.

### How to Show It to Panelists
- **In Frontend (`http://localhost:8501`):**
  1. Open **Demand Forecasting** page (`app/dashboard.py`).
  2. Select any Store (e.g., `CA_1`), Product, Forecast Horizon (`1–12 weeks`), and Model (`best_model`, `linear_regression`, `random_forest`, `gradient_boosting`).
  3. Click **Generate Forecast** to show live recursive predictions plotted against historical sales.
- **In Code:**
  - `src/model_training.py` → `chronological_split()` and `train_all_models()` (trains all 3 regression models and saves `.pkl` files in `models/`).
  - `src/forecasting.py` → `forecast_future_weeks()` (generates multi-week predictions using the saved model).

---

## Objective 2: Perform Feature Engineering

### Answer (According to RetailVision)
Raw daily sales (`d_1` to `d_1941`) cannot be fed directly into a weekly regression model. We aggregated daily sales into `6,719,161` weekly records and engineered **14 leakage-free features** (`5,136,472` rows):
- **Identifiers:** `Product_ID`, `Store_ID`, `Product_Category`
- **Price Features:** `Selling_Price`, `Price_Change_Percentage`, `Price_Drop_Indicator` (proxy for promotions)
- **Calendar & Festival Features:** `Week_Number`, `Month`, `Festival_Flag`, `Festival_Type`
- **Historical Sales Lags:** `Previous_Week_Sales`, `Previous_2_Week_Sales`, `Previous_4_Week_Average`, `Previous_Year_Sales`

### How to Show It to Panelists
- **In Frontend (`http://localhost:8501`):**
  1. Open **Sales Analytics** page to show how Store, Category, Festival weeks, and Price affect weekly sales.
  2. Open **Model Comparison** page and point to the **Feature Importance** chart (`eval_feature_importance_gradient_boosting.png`), which proves which engineered features (like `Previous_Week_Sales` and `Previous_4_Week_Average`) drive predictions the most.
- **In Code:**
  - `src/preprocessing.py` → `aggregate_daily_to_weekly()` and `build_weekly_calendar()`.
  - `src/feature_engineering.py` → `create_features()` (computes all 14 features using `.shift(1)` or greater to prevent future data leakage).
  - `reports/feature_engineering.md` (full documentation table of all 14 features).

---

## Objective 3: Interpret Model Evaluation Metrics

### Answer (According to RetailVision)
We evaluated all three models on the untouched test set using **MAE** (average absolute error) and **RMSE** (square root of average squared error, which penalizes large errors more heavily):
- **Linear Regression:** Test MAE = `3.6019`, Test RMSE = `8.2889`
- **Random Forest (Best):** Test MAE = `3.4603`, Test RMSE = `8.2055`
- **Gradient Boosting:** Test MAE = `3.4879`, Test RMSE = `8.2813`

Random Forest achieved the lowest MAE and RMSE, so it was automatically selected as `best_model.pkl`.

### How to Show It to Panelists
- **In Frontend (`http://localhost:8501`):**
  1. Open **Executive Dashboard** to show the best model (`Random Forest`), Test MAE (`3.4603`), and Test RMSE (`8.2055`) at the top.
  2. Open **Model Comparison** page to show the side-by-side comparison table (Actual M5 results vs. University Benchmarks), **MAE & RMSE Comparison** chart, **Actual vs. Predicted** scatter plot, and **Residual Distribution** plot.
- **In Code:**
  - `src/model_training.py` → `train_all_models()` (computes `mean_absolute_error` and `root_mean_squared_error`, saves `artifacts/model_metrics.json`).
  - `src/model_evaluation.py` → `generate_evaluation_plots()` (generates all evaluation charts in `artifacts/`).

---

## Case Study Outcomes

Based on **ITM Skills University Case Study No. 135** (`LLM_ProblemSource.jpeg`), here is how each of the **3 Outcomes** is demonstrated in RetailVision:

### Outcome 1: Students Can Identify Regression Applications
- **Answer (According to RetailVision):**  
  Predicting weekly product demand (`weekly_sales`) is a real-world regression application because the output is a continuous number (`>= 0`) rather than a category. RetailVision applies three regression models (**Linear Regression**, **Random Forest**, **Gradient Boosting**) to predict exact unit demand.
- **How to Show It to Panelists:**
  - **In Frontend (`http://localhost:8501`):** Open **Demand Forecasting** → select a Store, Product, and Horizon → click **Generate Forecast** to show continuous numerical predictions.
  - **In Code:** `src/model_training.py` (`train_all_models()`) and `src/forecasting.py` (`forecast_future_weeks()`).

---

### Outcome 2: Students Understand Forecasting Errors
- **Answer (According to RetailVision):**  
  We measure forecasting errors using **MAE** (average absolute error) and **RMSE** (which squares errors and therefore penalizes large misses/outliers more heavily). On unseen M5 test data, **Random Forest** achieved the lowest error (**MAE: 3.4603**, **RMSE: 8.2055**).
- **How to Show It to Panelists:**
  - **In Frontend (`http://localhost:8501`):** Open **Model Comparison** → show the **MAE & RMSE Comparison** chart, **Actual vs. Predicted** scatter plot, and **Residual Distribution** plot.
  - **In Code:** `src/model_training.py` (`mean_absolute_error`, `root_mean_squared_error`) and `src/model_evaluation.py` (`generate_evaluation_plots()`).

---

### Outcome 3: Students Can Connect ML Predictions to Business Decisions
- **Answer (According to RetailVision):**  
  Forecasts are only useful when they drive action. RetailVision converts predicted weekly demand into **target stock**, **expected shortages**, **potential excess**, and **suggested replenishment quantities**, and simulates **Scenario A (No Forecasting)** vs. **Scenario B (RetailVision)** to show estimated holding and shortage cost savings.
- **How to Show It to Panelists:**
  - **In Frontend (`http://localhost:8501`):** Open **Inventory Insights** → enter Current Inventory, Lead Time, Safety Stock %, and Holding/Shortage Costs → show the live replenishment metrics and the **Estimated Inventory Cost Comparison** bar chart.
  - **In Code:** `src/business_analysis.py` (`calculate_inventory_plan()` and `simulate_inventory_scenarios()`).
