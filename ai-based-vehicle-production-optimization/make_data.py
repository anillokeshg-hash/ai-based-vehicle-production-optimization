"""Creates made-up (synthetic) sample data for the project."""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
t = np.arange(48)
season = np.sin(2 * np.pi * t / 12)

sales = {"month": pd.date_range("2022-12-01", periods=48, freq="MS").strftime("%Y-%m")}
for model, base, growth, swing in [("Hatchback", 400, 2.0, 40),
                                   ("Sedan", 300, 1.0, 25),
                                   ("SUV", 250, 4.0, 35)]:
    noise = rng.normal(0, 12, len(t))
    sales[model] = (base + growth * t + swing * season + noise).round().astype(int)
pd.DataFrame(sales).to_csv("sales_history.csv", index=False)
