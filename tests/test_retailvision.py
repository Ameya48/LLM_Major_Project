"""Automated unit and integration tests for RetailVision."""

import unittest
import numpy as np
import pandas as pd

from src.data_loader import get_dataset_paths, load_calendar
from src.feature_engineering import FEATURE_COLUMNS, create_features
from src.forecasting import forecast_future_weeks, load_trained_model
from src.business_analysis import InventoryAssumptions, calculate_inventory_plan, simulate_inventory_scenarios


class TestRetailVision(unittest.TestCase):
    def test_dataset_paths_exist(self):
        paths = get_dataset_paths()
        for name, path in paths.items():
            self.assertTrue(path.exists(), f"Missing dataset file: {name}")

    def test_calendar_loading(self):
        cal = load_calendar()
        self.assertIn("wm_yr_wk", cal.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(cal["date"]))

    def test_feature_engineering_no_leakage(self):
        # Create synthetic chronological weekly series for 1 item-store
        n = 60
        df = pd.DataFrame({
            "id": ["ITEM_1_CA_1"] * n,
            "item_id": ["ITEM_1"] * n,
            "cat_id": ["FOODS"] * n,
            "store_id": ["CA_1"] * n,
            "wm_yr_wk": list(range(11101, 11101 + n)),
            "weekly_sales": list(range(10, 10 + n)),
            "sell_price": [5.0] * n,
            "week_number": [(i % 52) + 1 for i in range(n)],
            "month": [((i // 4) % 12) + 1 for i in range(n)],
            "festival_flag": [0] * n,
            "festival_type": ["None"] * n,
            "week_start": pd.date_range("2012-01-01", periods=n, freq="W"),
        })
        feat = create_features(df, drop_na_lags=True)
        self.assertEqual(len(feat), n - 52)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, feat.columns)
        # Verify lag 1 strictly equals previous week's sales (no future leakage)
        first_row = feat.iloc[0]
        self.assertEqual(first_row["Previous_Week_Sales"], first_row["weekly_sales"] - 1)
        self.assertEqual(first_row["Previous_Year_Sales"], first_row["weekly_sales"] - 52)

    def test_model_load_and_forecast(self):
        model = load_trained_model("best_model")
        n = 55
        hist = pd.DataFrame({
            "wm_yr_wk": list(range(11101, 11101 + n)),
            "week_start": pd.date_range("2012-01-01", periods=n, freq="W"),
            "weekly_sales": [15.0] * n,
            "Product_ID": ["FOODS_1_001"] * n,
            "Store_ID": ["CA_1"] * n,
            "Product_Category": ["FOODS"] * n,
            "Selling_Price": [2.50] * n,
        })
        fc = forecast_future_weeks(hist, model=model, n_weeks=4)
        self.assertEqual(len(fc), 4)
        self.assertTrue((fc["Predicted_Weekly_Sales"] >= 0).all())

    def test_inventory_calculations(self):
        assumptions = InventoryAssumptions(current_inventory=10.0, lead_time_weeks=1, safety_stock_pct=0.2)
        plan = calculate_inventory_plan(forecast_demand=20.0, assumptions=assumptions)
        self.assertEqual(plan["expected_shortage"], 10.0)
        self.assertEqual(plan["suggested_replenishment"], 14.0)

        sim = simulate_inventory_scenarios(
            actual_demand=np.array([10.0, 20.0, 30.0]),
            predicted_demand=np.array([11.0, 19.0, 29.0]),
            assumptions=assumptions,
        )
        self.assertIn("scenario_a_no_forecast", sim)
        self.assertIn("scenario_b_retailvision", sim)


if __name__ == "__main__":
    unittest.main()
