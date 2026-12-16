"""Inventory planning and business impact simulation for RetailVision."""

from dataclasses import dataclass
import numpy as np


@dataclass
class InventoryAssumptions:
    """User-configurable inventory cost and service-level assumptions."""
    current_inventory: float
    lead_time_weeks: int = 1
    safety_stock_pct: float = 0.15
    holding_cost_per_unit: float = 1.50
    shortage_cost_per_unit: float = 6.00


def calculate_inventory_plan(
    forecast_demand: float,
    assumptions: InventoryAssumptions,
) -> dict:
    """Calculate expected shortage, excess inventory, and suggested replenishment."""
    if forecast_demand < 0 or assumptions.current_inventory < 0:
        raise ValueError("Demand and inventory must be non-negative.")

    lead_demand = forecast_demand * max(1, assumptions.lead_time_weeks)
    safety_stock = lead_demand * max(0.0, assumptions.safety_stock_pct)
    target_stock = lead_demand + safety_stock

    expected_shortage = max(0.0, lead_demand - assumptions.current_inventory)
    potential_excess = max(0.0, assumptions.current_inventory - target_stock)
    suggested_replenishment = max(0.0, target_stock - assumptions.current_inventory)

    return {
        "forecast_demand": round(forecast_demand, 2),
        "lead_time_demand": round(lead_demand, 2),
        "safety_stock": round(safety_stock, 2),
        "target_stock": round(target_stock, 2),
        "expected_shortage": round(expected_shortage, 2),
        "potential_excess": round(potential_excess, 2),
        "suggested_replenishment": round(suggested_replenishment, 2),
    }


def simulate_inventory_scenarios(
    actual_demand: np.ndarray,
    predicted_demand: np.ndarray,
    assumptions: InventoryAssumptions,
) -> dict:
    """
    Compare Scenario A (naive static average / no forecasting) vs Scenario B (RetailVision).

    Note: All financial costs are illustrative estimates based on user-supplied unit costs,
    not actual RetailVision financial records.
    """
    actual = np.asarray(actual_demand, dtype=float)
    pred = np.asarray(predicted_demand, dtype=float)
    if len(actual) == 0:
        raise ValueError("Demand arrays cannot be empty.")

    # Scenario A: Static naive rule (overall mean without demand forecasting)
    naive_order = np.full_like(actual, fill_value=float(np.mean(actual)) * (1 + assumptions.safety_stock_pct))
    # Scenario B: RetailVision forecast + safety stock
    rv_order = pred * (1 + assumptions.safety_stock_pct)

    def _metrics(order_qty: np.ndarray) -> dict:
        overstock = np.maximum(0.0, order_qty - actual)
        understock = np.maximum(0.0, actual - order_qty)
        holding_cost = float(np.sum(overstock) * assumptions.holding_cost_per_unit)
        shortage_cost = float(np.sum(understock) * assumptions.shortage_cost_per_unit)
        return {
            "total_overstock_units": round(float(np.sum(overstock)), 2),
            "total_understock_units": round(float(np.sum(understock)), 2),
            "estimated_holding_cost": round(holding_cost, 2),
            "estimated_shortage_cost": round(shortage_cost, 2),
            "total_estimated_cost": round(holding_cost + shortage_cost, 2),
            "avg_replenishment_qty": round(float(np.mean(order_qty)), 2),
        }

    return {
        "scenario_a_no_forecast": _metrics(naive_order),
        "scenario_b_retailvision": _metrics(rv_order),
    }
