"""RetailVision – AI-Based Customer Purchase Forecasting Streamlit Dashboard."""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.forecasting import forecast_future_weeks, load_trained_model
from src.business_analysis import (
    InventoryAssumptions,
    calculate_inventory_plan,
    simulate_inventory_scenarios,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

st.set_page_config(
    page_title="RetailVision – Demand Forecasting",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_summary_and_metrics():
    with open(ARTIFACTS_DIR / "eda_summary.json") as f:
        eda = json.load(f)
    with open(ARTIFACTS_DIR / "model_metrics.json") as f:
        metrics = json.load(f)
    return eda, metrics


@st.cache_data
def load_weekly_features():
    path = PROCESSED_DIR / "weekly_features.parquet"
    if not path.exists():
        st.error(f"Processed dataset not found at {path}. Run preprocessing and feature engineering first.")
        st.stop()
    return pd.read_parquet(path)


@st.cache_data
def load_eval_sample():
    return pd.read_parquet(ARTIFACTS_DIR / "test_predictions_sample.parquet")


def main():
    st.sidebar.title("RETAILVISION")
    st.sidebar.caption("AI-Based Customer Purchase Forecasting")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Executive Dashboard",
            "Sales Analytics",
            "Demand Forecasting",
            "Model Comparison",
            "Inventory Insights",
            "About & Methodology",
        ],
    )

    eda, metrics = load_summary_and_metrics()
    best_model_name = metrics["best_model"]
    best_mae = metrics["results"][best_model_name]["test_mae"]
    best_rmse = metrics["results"][best_model_name]["test_rmse"]

    if page == "Executive Dashboard":
        st.title("RetailVision – Executive Dashboard")
        st.markdown("Overview of historical M5 retail sales and best-performing forecasting model.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Products", f"{eda['n_products']:,}")
        c2.metric("Total Stores", f"{eda['n_stores']}")
        c3.metric("Total Historical Units Sold", f"{eda['total_units_sold']:,}")
        avg_weekly = eda["total_units_sold"] / max(1, eda["n_days"] / 7.0)
        c4.metric("Avg Network Weekly Sales", f"{avg_weekly:,.0f}")

        c5, c6, c7 = st.columns(3)
        c5.metric("Best Regression Model", best_model_name)
        c6.metric("Test MAE", f"{best_mae:.4f}")
        c7.metric("Test RMSE", f"{best_rmse:.4f}")

        st.subheader("Key Visual Highlights")
        col_a, col_b = st.columns(2)
        with col_a:
            st.image(str(ARTIFACTS_DIR / "eda_top10_products.png"), caption="Top 10 Products by Total Sales")
        with col_b:
            st.image(str(ARTIFACTS_DIR / "eda_category_sales.png"), caption="Sales by Product Category")

    elif page == "Sales Analytics":
        st.title("Sales Analytics")
        df = load_weekly_features()

        stores = ["All"] + sorted(df["Store_ID"].unique().tolist())
        cats = ["All"] + sorted(df["Product_Category"].unique().tolist())
        f1, f2 = st.columns(2)
        sel_store = f1.selectbox("Filter by Store", stores)
        sel_cat = f2.selectbox("Filter by Category", cats)

        filtered = df
        if sel_store != "All":
            filtered = filtered[filtered["Store_ID"] == sel_store]
        if sel_cat != "All":
            filtered = filtered[filtered["Product_Category"] == sel_cat]

        weekly_trend = filtered.groupby("week_start", as_index=False)["weekly_sales"].sum()
        fig_w = px.line(weekly_trend, x="week_start", y="weekly_sales", title="Weekly Sales Trend")
        st.plotly_chart(fig_w, use_container_width=True)

        col1, col2 = st.columns(2)
        store_agg = filtered.groupby("Store_ID", as_index=False)["weekly_sales"].sum()
        col1.plotly_chart(
            px.bar(store_agg, x="Store_ID", y="weekly_sales", title="Store-Wise Sales"),
            use_container_width=True,
        )
        cat_agg = filtered.groupby("Product_Category", as_index=False)["weekly_sales"].sum()
        col2.plotly_chart(
            px.bar(cat_agg, x="Product_Category", y="weekly_sales", title="Category-Wise Sales"),
            use_container_width=True,
        )

        col3, col4 = st.columns(2)
        fest_agg = filtered.groupby("Festival_Flag", as_index=False)["weekly_sales"].mean()
        fest_agg["Week Type"] = fest_agg["Festival_Flag"].map({1: "Festival / Event Week", 0: "Regular Week"})
        col3.plotly_chart(
            px.bar(fest_agg, x="Week Type", y="weekly_sales", title="Average Weekly Sales: Festival vs Regular"),
            use_container_width=True,
        )
        sample_p = filtered.sample(n=min(3000, len(filtered)), random_state=42)
        col4.plotly_chart(
            px.scatter(sample_p, x="Selling_Price", y="weekly_sales", opacity=0.4, title="Price vs Weekly Sales (Sample)"),
            use_container_width=True,
        )

    elif page == "Demand Forecasting":
        st.title("Demand Forecasting")
        df = load_weekly_features()

        c1, c2, c3, c4 = st.columns(4)
        sel_store = c1.selectbox("Select Store", sorted(df["Store_ID"].unique().tolist()))
        store_items = sorted(df.loc[df["Store_ID"] == sel_store, "Product_ID"].unique().tolist())
        sel_item = c2.selectbox("Select Product", store_items)
        horizon = c3.slider("Forecast Horizon (Weeks)", min_value=1, max_value=12, value=4)
        model_choice = c4.selectbox(
            "Select Model",
            ["best_model", "linear_regression", "random_forest", "gradient_boosting"],
        )

        hist = df[(df["Store_ID"] == sel_store) & (df["Product_ID"] == sel_item)].sort_values("wm_yr_wk")
        last_price = float(hist["Selling_Price"].iloc[-1])
        assumed_price = st.number_input("Assumed Selling Price ($)", min_value=0.01, value=round(last_price, 2), step=0.10)

        if st.button("Generate Forecast", type="primary"):
            model = load_trained_model(model_choice)
            fc_df = forecast_future_weeks(hist, model=model, n_weeks=horizon, assumed_price=assumed_price)

            st.subheader(f"Forecasted Weekly Demand ({model_choice})")
            st.dataframe(fc_df, use_container_width=True)

            recent_hist = hist.tail(26)[["week_start", "weekly_sales"]].rename(
                columns={"week_start": "Date", "weekly_sales": "Units"}
            )
            recent_hist["Type"] = "Historical"
            fc_plot = fc_df.rename(columns={"Week_Start": "Date", "Predicted_Weekly_Sales": "Units"})[["Date", "Units"]]
            fc_plot["Date"] = pd.to_datetime(fc_plot["Date"])
            fc_plot["Type"] = "Forecast"

            combined = pd.concat([recent_hist, fc_plot], ignore_index=True)
            fig = px.line(combined, x="Date", y="Units", color="Type", markers=True, title="Historical vs. Forecasted Weekly Demand")
            st.plotly_chart(fig, use_container_width=True)

    elif page == "Model Comparison":
        st.title("Model Comparison & Evaluation")
        rows = []
        for m_name, vals in metrics["results"].items():
            bench = metrics["university_benchmarks"][m_name]
            rows.append({
                "Model": m_name,
                "Actual Test MAE": vals["test_mae"],
                "Actual Test RMSE": vals["test_rmse"],
                "University Benchmark MAE": bench["mae"],
                "University Benchmark RMSE": bench["rmse"],
            })
        comp_df = pd.DataFrame(rows)
        st.dataframe(comp_df, use_container_width=True)

        st.info(
            f"**Best Model Selected:** {best_model_name} (Test MAE: {best_mae:.4f}, Test RMSE: {best_rmse:.4f}). "
            "Note: University benchmarks were measured on a different scale/dataset (120 outlets, 2,500 products); "
            "actual M5 results are reported directly from unseen test data."
        )

        col1, col2 = st.columns(2)
        col1.image(str(ARTIFACTS_DIR / "eval_error_comparison.png"), caption="MAE & RMSE Comparison")
        col2.image(str(ARTIFACTS_DIR / "eval_actual_vs_predicted.png"), caption="Actual vs Predicted")

        col3, col4 = st.columns(2)
        col3.image(str(ARTIFACTS_DIR / "eval_residuals.png"), caption="Residual Distribution")
        col4.image(str(ARTIFACTS_DIR / "eval_feature_importance_gradient_boosting.png"), caption="Feature Importance (Gradient Boosting)")

    elif page == "Inventory Insights":
        st.title("Inventory Insights & Business Simulation")
        st.caption("Note: M5 does not contain actual inventory levels or financial costs. All costs below are illustrative estimates based on your inputs.")

        c1, c2, c3 = st.columns(3)
        forecast_demand = c1.number_input("Forecasted Weekly Demand (Units)", min_value=0.0, value=25.0, step=1.0)
        current_inv = c2.number_input("Current Available Inventory (Units)", min_value=0.0, value=18.0, step=1.0)
        lead_time = c3.number_input("Supplier Lead Time (Weeks)", min_value=1, max_value=8, value=1)

        c4, c5, c6 = st.columns(3)
        safety_pct = c4.slider("Safety Stock (%)", min_value=0, max_value=50, value=15) / 100.0
        hold_cost = c5.number_input("Holding Cost / Unit ($)", min_value=0.1, value=1.50, step=0.1)
        short_cost = c6.number_input("Shortage Cost / Unit ($)", min_value=0.1, value=6.00, step=0.5)

        assumptions = InventoryAssumptions(
            current_inventory=current_inv,
            lead_time_weeks=lead_time,
            safety_stock_pct=safety_pct,
            holding_cost_per_unit=hold_cost,
            shortage_cost_per_unit=short_cost,
        )
        plan = calculate_inventory_plan(forecast_demand, assumptions)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Target Stock", f"{plan['target_stock']} units")
        m2.metric("Expected Shortage", f"{plan['expected_shortage']} units")
        m3.metric("Potential Excess", f"{plan['potential_excess']} units")
        m4.metric("Suggested Replenishment", f"{plan['suggested_replenishment']} units")

        st.subheader("Scenario Simulation: No Forecasting vs. RetailVision")
        sample = load_eval_sample()
        sim = simulate_inventory_scenarios(
            actual_demand=sample["actual"].to_numpy(),
            predicted_demand=sample[best_model_name].to_numpy(),
            assumptions=assumptions,
        )
        sim_df = pd.DataFrame([
            {"Scenario": "A: No Forecasting (Static Mean)", **sim["scenario_a_no_forecast"]},
            {"Scenario": f"B: RetailVision ({best_model_name})", **sim["scenario_b_retailvision"]},
        ])
        st.dataframe(sim_df, use_container_width=True)

        fig_sim = go.Figure(data=[
            go.Bar(name="Estimated Holding Cost ($)", x=sim_df["Scenario"], y=sim_df["estimated_holding_cost"]),
            go.Bar(name="Estimated Shortage Cost ($)", x=sim_df["Scenario"], y=sim_df["estimated_shortage_cost"]),
        ])
        fig_sim.update_layout(barmode="group", title="Estimated Inventory Cost Comparison ($)")
        st.plotly_chart(fig_sim, use_container_width=True)

    elif page == "About & Methodology":
        st.title("About & Methodology")
        st.markdown("""
### RetailVision – AI-Based Customer Purchase Forecasting
- **Case Study**: ITM Skills University Case Study No. 135
- **Dataset**: M5 Forecasting – Accuracy (`3,049` products, `10` stores, `1,941` daily observations aggregated to weekly demand)
- **Dataset Limitations**: M5 does not contain 120 Indian outlets, customer footfall, or explicit promotional discount percentages. `Price_Drop_Indicator` is used as a transparent proxy for price reductions.
- **Feature Engineering**: 14 leakage-free features including product/store/category identifiers, selling price, price change %, calendar week/month, festival flags, and historical sales lags (1-week, 2-week, 4-week rolling average, 52-week lag).
- **Models**: Linear Regression (baseline), Random Forest Regressor, and Gradient Boosting Regressor, evaluated chronologically on unseen test weeks using MAE and RMSE.
        """)


if __name__ == "__main__":
    main()
