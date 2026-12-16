# RetailVision – Regression Model Comparison Report (Deliverable 2)

## 1. Introduction
This report evaluates three regression algorithms—**Linear Regression**, **Random Forest Regression**, and **Gradient Boosting Regression**—for weekly product demand forecasting on the M5 Forecasting – Accuracy dataset.

## 2. Dataset & Chronological Split Methodology
- **Featured Dataset**: `5,136,472` weekly `(item_id, store_id)` records with 14 leakage-free features.
- **Chronological Split**:
  - **Train**: First 70% of weeks (Linear Regression trained on full training set; Random Forest and Gradient Boosting trained on a deterministic `200,000`-row sample with `random_state=42` for CPU efficiency).
  - **Validation**: Next 15% of weeks (used for hyperparameter selection).
  - **Test**: Final 15% of weeks (untouched until final evaluation).

## 3. Model Results vs. University Benchmarks

| Model | Actual Test MAE | Actual Test RMSE | University Benchmark MAE | University Benchmark RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | **3.6019** | **8.2889** | 125 | 190 |
| **Random Forest** | **3.4603** | **8.2055** | 82 | 130 |
| **Gradient Boosting** | **3.4879** | **8.2813** | 65 | 105 |

> **Note on Scale Difference**: The university benchmarks (MAE 65–125) reflect aggregated/higher-volume outlet data (120 outlets, 2,500 products), whereas our implementation predicts granular weekly unit sales per `(item_id, store_id)` in M5 (where many items sell 0–10 units/week).

## 4. Best Model Identification
- **Best Performing Model**: **Random Forest** achieved the lowest Test MAE (**3.4603**) and lowest Test RMSE (**8.2055**), outperforming both Gradient Boosting (MAE 3.4879) and Linear Regression (MAE 3.6019).
- **Why Tree Ensembles Outperform Linear Regression**: Demand responds non-linearly to price changes, festival indicators, and lag interactions, which decision-tree ensembles capture naturally without manual interaction terms.

## 5. Evaluation Visualizations
Saved in `artifacts/`:
- `eval_error_comparison.png`
- `eval_actual_vs_predicted.png`
- `eval_residuals.png`
- `eval_feature_importance_random_forest.png`
- `eval_feature_importance_gradient_boosting.png`
