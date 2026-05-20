from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from utils.preprocessing import detect_column_roles


def _time_series_frame(df: pd.DataFrame) -> pd.DataFrame:
    if {"Month", "Sales"}.issubset(df.columns):
        if "Profit" in df.columns:
            return df.groupby("Month", as_index=False).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
        return df.groupby("Month", as_index=False).agg(Sales=("Sales", "sum"))

    roles = detect_column_roles(df)
    date_column = roles["date_column"]
    numeric_columns = list(roles["numeric_columns"])
    if not date_column or not numeric_columns:
        return pd.DataFrame(columns=["Month", "Sales", "Profit"])

    temp = df.copy()
    temp[date_column] = pd.to_datetime(temp[date_column], errors="coerce")
    temp = temp.dropna(subset=[date_column])
    if temp.empty:
        return pd.DataFrame(columns=["Month", "Sales", "Profit"])

    sales_column = numeric_columns[0]
    monthly = temp.assign(Month=temp[date_column].dt.to_period("M").dt.to_timestamp()).groupby("Month", as_index=False).agg(Sales=(sales_column, "sum"))

    if "Profit" in temp.columns:
        profit_monthly = temp.assign(Month=temp[date_column].dt.to_period("M").dt.to_timestamp()).groupby("Month", as_index=False).agg(Profit=("Profit", "sum"))
        return monthly.merge(profit_monthly, on="Month", how="left")

    monthly["Profit"] = monthly["Sales"]
    return monthly


def generate_ai_insights(df: pd.DataFrame) -> list[str]:
    """Generate dynamic, business-friendly insights from filtered sales data."""
    insights: list[str] = []
    if df.empty:
        return ["No insights available because the selected filters returned zero records."]

    cat_profit = df.groupby("Category", as_index=False)["Profit"].sum().sort_values("Profit", ascending=False)
    if not cat_profit.empty:
        top = cat_profit.iloc[0]
        insights.append(f"{top['Category']} category generates the highest total profit in the selected scope.")

    time_frame = _time_series_frame(df)

    if {"Region", "Sales"}.issubset(df.columns) and not time_frame.empty:
        if "Month" in df.columns:
            region_month = df.groupby(["Month", "Region"], as_index=False)["Sales"].sum()
        else:
            date_column = detect_column_roles(df)["date_column"]
            if date_column:
                temp = df.copy()
                temp[date_column] = pd.to_datetime(temp[date_column], errors="coerce")
                temp = temp.dropna(subset=[date_column])
                region_month = (
                    temp.assign(Month=temp[date_column].dt.to_period("M").dt.to_timestamp())
                    .groupby(["Month", "Region"], as_index=False)["Sales"]
                    .sum()
                )
            else:
                region_month = pd.DataFrame()
    else:
        region_month = pd.DataFrame()

    if not region_month.empty:
        stability = (
            region_month.groupby("Region")
            .agg(avg_sales=("Sales", "mean"), std_sales=("Sales", "std"))
            .fillna(0)
        )
        stability["cv"] = np.where(stability["avg_sales"] > 0, stability["std_sales"] / stability["avg_sales"], np.inf)
        stable_region = stability.sort_values("cv").index[0]
        insights.append(f"{stable_region} region shows the most stable sales pattern with lower volatility than peers.")

    monthly = time_frame
    if len(monthly) >= 4:
        monthly["Margin"] = np.where(monthly["Sales"] > 0, monthly["Profit"] / monthly["Sales"], 0)
        x = np.arange(len(monthly)).reshape(-1, 1)
        sales_slope = float(LinearRegression().fit(x, monthly["Sales"]).coef_[0])
        margin_slope = float(LinearRegression().fit(x, monthly["Margin"]).coef_[0])

        if sales_slope > 0 and margin_slope < 0:
            insights.append("Profit margins are decreasing despite increasing sales, indicating rising cost or discount pressure.")
        elif sales_slope > 0 and margin_slope > 0:
            insights.append("Sales and profit margins are both improving, signaling efficient growth.")

    subcat = (
        df.groupby("Sub-Category", as_index=False)
        .agg(avg_discount=("Discount", "mean"), profit=("Profit", "sum"))
        .sort_values(["avg_discount", "profit"], ascending=[True, False])
    )
    if not subcat.empty:
        safer = subcat.iloc[0]
        insights.append(
            f"{safer['Sub-Category']} appears low risk with controlled discounts ({safer['avg_discount']:.0%}) and healthy profitability."
        )

    avg_order = float(df["Sales"].mean()) if not df.empty else 0
    insights.append(f"Average order value is ${avg_order:,.2f}; tracking this KPI helps identify pricing and bundle opportunities.")

    return insights[:6]
