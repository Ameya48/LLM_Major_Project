# RetailVision – Retail Demand Forecasting Proposal (Deliverable 3)

## 1. Executive Summary
**RetailVision** addresses weekly product demand forecasting using historical sales, pricing, and calendar data from the M5 Forecasting – Accuracy dataset. By replacing static rule-of-thumb ordering with machine learning forecasts, retail planners can reduce both overstocking (holding costs) and stockouts (lost sales).

## 2. Business Problem
Retailers face high inventory carrying costs when overstocking slow-moving items and lost revenue plus customer dissatisfaction when understocking high-demand items—especially around holidays and price changes.

## 3. Proposed Solution
An end-to-end Python & Streamlit system (`src/` + `app/dashboard.py`) that:
1. Aggregates daily sales into weekly demand records.
2. Engineers 14 leakage-free features (lags, rolling averages, price changes, calendar/festival indicators).
3. Trains and compares Linear Regression, Random Forest, and Gradient Boosting chronologically.
4. Deploys the best model in an interactive 6-page Streamlit dashboard with inventory replenishment simulation.

## 4. Dataset & Limitations
- **Dataset**: M5 Forecasting – Accuracy (`3,049` products, `10` US stores, `1,941` days).
- **Limitations**: Does not contain 120 Indian outlets, customer footfall, or verified promotional discount percentages.

## 5. Inventory Management Application & Business Benefits
Using `src/business_analysis.py` and the **Inventory Insights** dashboard page:
- **Reduced Overstocking**: Aligns replenishment with predicted demand + configurable safety stock.
- **Fewer Shortages**: Accounts for supplier lead time and seasonal/festival spikes.
- **Improved Availability & Satisfaction**: Keeps fast-moving items in stock.
- **Transparent Simulation**: Compares Scenario A (static mean ordering) vs. Scenario B (RetailVision) using user-supplied unit holding and shortage costs.

## 6. Future Improvements
- Incorporate LightGBM/XGBoost for faster full-dataset tree training.
- Add probabilistic quantile forecasts (P10/P50/P90) for risk-aware safety stock sizing.
- Integrate live POS and inventory feeds when deployed in production.
