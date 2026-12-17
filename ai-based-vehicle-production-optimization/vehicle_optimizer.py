"""AI-Based Vehicle Production Optimization (base project).

1. Machine learning forecasts next month's demand for each vehicle model.
2. Optimization picks how many of each to build for the highest profit.

Run:  python vehicle_optimizer.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent
TEST_MONTHS = 6


def load_data(folder=BASE_DIR):
    folder = Path(folder)
    sales = pd.read_csv(folder / "sales_history.csv")
    vehicles = pd.read_csv(folder / "vehicles.csv", index_col="model")
    resources = pd.read_csv(folder / "resources.csv", index_col="resource")

    missing = set(vehicles.index) - set(sales.columns)
    if missing:
        raise ValueError(f"No sales history for: {', '.join(missing)}")
    absent = set(resources.index) - set(vehicles.columns)
    if absent:
        raise ValueError(f"vehicles.csv has no column for: {', '.join(absent)}")
    if len(sales) < 24:
        raise ValueError("At least 24 months of sales history are needed")
    if sales[list(vehicles.index)].isna().any().any():
        raise ValueError("Sales history has empty values")
    return sales, vehicles, resources


# -------------------------------------------------------------- AI forecasting

def features(month_numbers):
    """Trend plus yearly seasonality."""
    t = np.asarray(month_numbers, dtype=float)
    angle = 2 * np.pi * t / 12
    return np.column_stack([t, np.sin(angle), np.cos(angle)])


def forecast_demand(sales, models):
    """Return next month's forecast and the test error for each model.

    The error is measured on the last months, which are hidden from training.
    It is compared with a naive guess: "same as the previous month".
    """
    months = np.arange(len(sales))
    rows = []
    for name in models:
        units = sales[name].to_numpy(dtype=float)

        test = LinearRegression().fit(
            features(months[:-TEST_MONTHS]), units[:-TEST_MONTHS])
        predicted = test.predict(features(months[-TEST_MONTHS:]))
        error = np.mean(np.abs(predicted - units[-TEST_MONTHS:]))
        naive = np.mean(np.abs(np.diff(units)[-TEST_MONTHS:]))

        final = LinearRegression().fit(features(months), units)
        demand = max(0, round(float(final.predict(features([len(sales)]))[0])))
        rows.append({"model": name, "forecast_demand": demand,
                     "test_error": round(float(error), 1),
                     "naive_error": round(float(naive), 1)})
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------- Optimization

def optimize_production(demand, vehicles, resources):
    """Maximise profit with whole vehicles, within demand and resources."""
    usage = vehicles[list(resources.index)].to_numpy(dtype=float).T
    result = milp(
        c=-vehicles["profit"].to_numpy(dtype=float),   # milp minimises
        constraints=LinearConstraint(
            usage, ub=resources["available"].to_numpy(dtype=float)),
        bounds=Bounds(0, demand.loc[vehicles.index].to_numpy(dtype=float)),
        integrality=np.ones(len(vehicles)),
    )
    if not result.success:
        raise ValueError(f"Optimization failed: {result.message}")

    units = np.round(result.x).astype(int)
    plan = pd.DataFrame({
        "demand": demand.loc[vehicles.index],
        "produce": units,
        "unmet": demand.loc[vehicles.index] - units,
        "profit": units * vehicles["profit"],
    }, index=vehicles.index)

    used = usage @ units
    utilisation = pd.DataFrame({
        "used": used.round(1),
        "available": resources["available"],
        "utilisation_%": (100 * used / resources["available"]).round(1),
    }, index=resources.index)
    return plan, utilisation


def run(folder=BASE_DIR):
    sales, vehicles, resources = load_data(folder)
    forecast = forecast_demand(sales, vehicles.index)
    plan, utilisation = optimize_production(
        forecast["forecast_demand"], vehicles, resources)

    print("\n=== Demand forecast for next month ===")
    print(forecast.to_string())
    print("\n=== Recommended production plan ===")
    print(plan.to_string())
    print(f"\nTotal profit: {plan['profit'].sum():,.0f}")
    print("\n=== Resource utilisation ===")
    print(utilisation.to_string())

    plan.to_csv(Path(folder) / "production_plan.csv")
    print("\nPlan saved to production_plan.csv")


if __name__ == "__main__":
    try:
        run()
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}")
