from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


LEVEL_HIGH = "high"
LEVEL_WARNING = "warning"
LEVEL_HEALTHY = "healthy"


def _level_from_drop(drop_pct: float) -> str:
    if drop_pct >= 20:
        return LEVEL_HIGH
    if drop_pct >= 10:
        return LEVEL_WARNING
    return LEVEL_HEALTHY


def detect_sales_risks(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect business risks from sales/profit trends and discount pressure."""
    risks: list[dict[str, Any]] = []
    if df.empty or df["Month"].nunique() < 2:
        return [{"level": LEVEL_WARNING, "message": "Insufficient historical data for full risk detection."}]

    latest_month = df["Month"].max()
    prev_month = latest_month - pd.offsets.MonthBegin(1)

    latest = df[df["Month"] == latest_month]
    prev = df[df["Month"] == prev_month]

    if not prev.empty and not latest.empty:
        cat_prev = prev.groupby(["Category", "Region"], as_index=False)["Sales"].sum().rename(columns={"Sales": "prev_sales"})
        cat_latest = latest.groupby(["Category", "Region"], as_index=False)["Sales"].sum().rename(columns={"Sales": "latest_sales"})
        merged = cat_prev.merge(cat_latest, on=["Category", "Region"], how="inner")
        if not merged.empty:
            merged["drop_pct"] = np.where(
                merged["prev_sales"] > 0,
                ((merged["prev_sales"] - merged["latest_sales"]) / merged["prev_sales"]) * 100,
                0,
            )
            worst = merged.sort_values("drop_pct", ascending=False).iloc[0]
            level = _level_from_drop(float(worst["drop_pct"]))
            msg = (
                f"{worst['Category']} sales dropped {worst['drop_pct']:.1f}% in the {worst['Region']} region."
                if worst["drop_pct"] > 0
                else f"{worst['Category']} sales are stable in {worst['Region']}."
            )
            risks.append({"level": level, "message": msg})

    region_month = df.groupby(["Month", "Region"], as_index=False)["Profit"].sum()
    if not region_month.empty:
        latest_region = region_month[region_month["Month"] == latest_month]
        prev_region = region_month[region_month["Month"] == prev_month]
        reg = prev_region.merge(latest_region, on="Region", suffixes=("_prev", "_latest"))
        if not reg.empty:
            reg["drop_pct"] = np.where(
                reg["Profit_prev"] != 0,
                ((reg["Profit_prev"] - reg["Profit_latest"]) / reg["Profit_prev"].abs()) * 100,
                0,
            )
            worst_reg = reg.sort_values("drop_pct", ascending=False).iloc[0]
            level = _level_from_drop(float(max(worst_reg["drop_pct"], 0)))
            if worst_reg["drop_pct"] > 0:
                msg = f"Profit in {worst_reg['Region']} region declined by {worst_reg['drop_pct']:.1f}% month-over-month."
            else:
                msg = f"Profit in {worst_reg['Region']} region remains healthy."
                level = LEVEL_HEALTHY
            risks.append({"level": level, "message": msg})

    disc = df.groupby("Sub-Category", as_index=False).agg(avg_discount=("Discount", "mean"), total_profit=("Profit", "sum"))
    risky_disc = disc[(disc["avg_discount"] >= 0.25) & (disc["total_profit"] < 0)].sort_values("avg_discount", ascending=False)
    if not risky_disc.empty:
        row = risky_disc.iloc[0]
        risks.append(
            {
                "level": LEVEL_HIGH,
                "message": f"High discounts detected in {row['Sub-Category']} (avg {row['avg_discount']:.0%}) with negative profit.",
            }
        )
    else:
        risks.append({"level": LEVEL_HEALTHY, "message": "No severe discount-driven loss pockets detected."})

    monthly = df.groupby("Month", as_index=False).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    if len(monthly) >= 4:
        x = np.arange(len(monthly)).reshape(-1, 1)
        profit_model = LinearRegression().fit(x, monthly["Profit"])
        profit_slope = float(profit_model.coef_[0])
        if profit_slope < 0:
            risks.append({"level": LEVEL_WARNING, "message": "Negative overall profit trend detected across recent months."})
        else:
            risks.append({"level": LEVEL_HEALTHY, "message": "Overall profit trend is positive."})

        mean_sales = monthly["Sales"].mean()
        std_sales = monthly["Sales"].std(ddof=0)
        latest_sales = monthly["Sales"].iloc[-1]
        prev_sales = monthly["Sales"].iloc[-2]

        sudden_drop = (latest_sales < mean_sales - 1.3 * std_sales) or (prev_sales > 0 and latest_sales < 0.75 * prev_sales)
        if sudden_drop:
            drop_pct = ((prev_sales - latest_sales) / prev_sales) * 100 if prev_sales else 0
            risks.append({"level": LEVEL_HIGH, "message": f"Sudden revenue drop detected: latest month sales down {drop_pct:.1f}% versus previous month."})
        else:
            risks.append({"level": LEVEL_HEALTHY, "message": "No sudden revenue anomalies detected in the latest month."})

    return risks
