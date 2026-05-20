from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def monthly_sales_series(df: pd.DataFrame) -> pd.DataFrame:
    if {"Month", "Sales"}.issubset(df.columns):
        monthly = (
            df.groupby("Month", as_index=False)["Sales"]
            .sum()
            .sort_values("Month")
            .rename(columns={"Month": "ds", "Sales": "y"})
        )
        return monthly

    if {"ds", "y"}.issubset(df.columns):
        monthly = df[["ds", "y"]].copy().sort_values("ds")
        monthly["ds"] = pd.to_datetime(monthly["ds"], errors="coerce")
        return monthly.dropna(subset=["ds", "y"]).reset_index(drop=True)

    if {"Order Date", "Sales"}.issubset(df.columns):
        temp = df.copy()
        temp["Order Date"] = pd.to_datetime(temp["Order Date"], errors="coerce")
        temp = temp.dropna(subset=["Order Date", "Sales"])
        monthly = (
            temp.assign(Month=temp["Order Date"].dt.to_period("M").dt.to_timestamp())
            .groupby("Month", as_index=False)["Sales"]
            .sum()
            .sort_values("Month")
            .rename(columns={"Month": "ds", "Sales": "y"})
        )
        return monthly

    return pd.DataFrame(columns=["ds", "y"])


def forecast_sales_linear_regression(df: pd.DataFrame, periods: int = 1) -> tuple[pd.DataFrame, float]:
    """Forecast future monthly sales using linear regression on time index."""
    monthly = monthly_sales_series(df)

    if monthly.empty:
        return pd.DataFrame(columns=["ds", "actual", "predicted", "series"]), 0.0

    monthly = monthly.copy().reset_index(drop=True)
    monthly["t"] = np.arange(len(monthly))

    model = LinearRegression()
    model.fit(monthly[["t"]], monthly["y"])

    future_t = np.arange(len(monthly) + periods)
    start_date = pd.to_datetime(monthly["ds"].min(), errors="coerce")
    if pd.isna(start_date):
        start_date = pd.Timestamp.today().to_period("M").to_timestamp()
    future_ds = pd.date_range(start=start_date, periods=len(future_t), freq="MS")

    predicted = model.predict(future_t.reshape(-1, 1))
    predicted = np.maximum(predicted, 0)

    actual_df = pd.DataFrame(
        {
            "ds": monthly["ds"],
            "actual": monthly["y"],
            "predicted": predicted[: len(monthly)],
            "series": "Actual",
        }
    )

    forecast_df = pd.DataFrame(
        {
            "ds": future_ds[-periods:],
            "actual": [np.nan] * periods,
            "predicted": predicted[-periods:],
            "series": "Forecast",
        }
    )

    output = pd.concat([actual_df, forecast_df], ignore_index=True)

    current = monthly["y"].iloc[-1] if len(monthly) > 0 else 0
    next_val = forecast_df["predicted"].iloc[-1] if not forecast_df.empty else current
    growth_pct = float(((next_val - current) / current) * 100) if current > 0 else 0.0

    return output, growth_pct
