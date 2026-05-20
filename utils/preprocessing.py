from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS: list[str] = [
    "Order Date",
    "Sales",
    "Profit",
    "Discount",
    "Category",
    "Sub-Category",
    "Region",
    "Customer Name",
    "Product Name",
    "Quantity",
    "Segment",
    "Ship Mode",
]

DATE_COLUMN_HINTS = ["date", "order date", "created", "created at", "timestamp", "time"]
ID_COLUMN_HINTS = ["id", "code", "sku", "serial", "number"]


def _random_choice(rng: np.random.Generator, values: Iterable[str], size: int) -> np.ndarray:
    return rng.choice(np.array(list(values), dtype=object), size=size, replace=True)


def generate_synthetic_sales_data(rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic ecommerce-like sales data for analytics demos."""
    rng = np.random.default_rng(seed)

    regions = ["East", "West", "Central", "South"]
    categories = {
        "Furniture": ["Chairs", "Tables", "Bookcases", "Furnishings"],
        "Office Supplies": ["Binders", "Paper", "Storage", "Appliances"],
        "Technology": ["Phones", "Accessories", "Machines", "Copiers"],
    }
    segments = ["Consumer", "Corporate", "Home Office"]
    ship_modes = ["Standard Class", "Second Class", "First Class", "Same Day"]

    date_index = pd.date_range("2022-01-01", "2026-04-30", freq="D")
    order_dates = rng.choice(date_index, size=rows, replace=True)

    category = _random_choice(rng, categories.keys(), rows)
    sub_category = np.array([
        rng.choice(categories[c]) for c in category
    ])
    region = _random_choice(rng, regions, rows)
    segment = _random_choice(rng, segments, rows)
    ship_mode = _random_choice(rng, ship_modes, rows)

    quantity = rng.integers(1, 8, size=rows)

    base_sales = rng.gamma(shape=4.2, scale=65.0, size=rows)
    category_multiplier = np.where(category == "Technology", 1.30, np.where(category == "Furniture", 1.10, 0.95))
    regional_multiplier = np.where(region == "West", 1.08, np.where(region == "South", 0.94, 1.0))

    month = pd.to_datetime(order_dates).month
    seasonal_multiplier = 1 + 0.15 * np.sin((month - 1) / 12 * 2 * np.pi)

    sales = base_sales * category_multiplier * regional_multiplier * seasonal_multiplier * quantity

    discount_base = rng.uniform(0.0, 0.35, size=rows)
    extra_discount = np.where(sub_category == "Tables", rng.uniform(0.05, 0.25, size=rows), 0.0)
    discount = np.clip(discount_base + extra_discount, 0.0, 0.6)

    margin = rng.normal(loc=0.22, scale=0.08, size=rows)
    margin -= np.where(category == "Furniture", 0.04, 0.0)
    margin -= discount * 0.85
    profit = sales * margin

    # Add mild downward pressure for selected regions/categories to create risk signals.
    date_ord = pd.to_datetime(order_dates).view("int64")
    normalized_time = (date_ord - date_ord.min()) / (date_ord.max() - date_ord.min() + 1)
    profit -= np.where(region == "South", normalized_time * 35, 0)
    sales -= np.where(category == "Furniture", normalized_time * 10, 0)

    customer_name = np.array([f"Customer {i:04d}" for i in rng.integers(1, 550, size=rows)])
    product_name = np.array([f"{sub_category[i]} Model {rng.integers(100, 999)}" for i in range(rows)])

    df = pd.DataFrame(
        {
            "Order Date": pd.to_datetime(order_dates).normalize(),
            "Sales": np.round(np.maximum(sales, 5), 2),
            "Profit": np.round(profit, 2),
            "Discount": np.round(discount, 2),
            "Category": category,
            "Sub-Category": sub_category,
            "Region": region,
            "Customer Name": customer_name,
            "Product Name": product_name,
            "Quantity": quantity,
            "Segment": segment,
            "Ship Mode": ship_mode,
        }
    )
    return df.sort_values("Order Date").reset_index(drop=True)


def _validate_schema(df: pd.DataFrame) -> bool:
    return all(col in df.columns for col in REQUIRED_COLUMNS)


def ensure_dataset(csv_path: str | Path, min_rows: int = 200) -> pd.DataFrame:
    """Load dataset and generate synthetic data if file is missing or invalid."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if csv_path.exists():
        try:
            existing = pd.read_csv(csv_path)
            if _validate_schema(existing) and len(existing) >= min_rows:
                existing["Order Date"] = pd.to_datetime(existing["Order Date"], errors="coerce")
                existing = existing.dropna(subset=["Order Date"]).copy()
                return preprocess_data(existing)
        except Exception:
            pass

    generated = generate_synthetic_sales_data(rows=3200)
    generated.to_csv(csv_path, index=False)
    return preprocess_data(generated)


def load_any_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load any CSV file without forcing the sales schema fallback."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    cleaned = clean_dataset(df)

    normalized_columns = {str(column).strip().lower(): column for column in cleaned.columns}
    if "order date" in normalized_columns and "sales" in normalized_columns:
        sales_ready = preprocess_data(cleaned.rename(columns={normalized_columns.get("order date"): "Order Date"}))

        rename_candidates = {
            "sales": "Sales",
            "profit": "Profit",
            "discount": "Discount",
            "category": "Category",
            "sub-category": "Sub-Category",
            "sub category": "Sub-Category",
            "region": "Region",
            "customer name": "Customer Name",
            "product name": "Product Name",
            "quantity": "Quantity",
            "segment": "Segment",
            "ship mode": "Ship Mode",
        }

        rename_map = {
            original: rename_candidates[key]
            for key, original in normalized_columns.items()
            if key in rename_candidates and original != rename_candidates[key]
        }
        if rename_map:
            sales_ready = sales_ready.rename(columns=rename_map)

        return sales_ready

    return cleaned


def detect_column_roles(df: pd.DataFrame) -> dict[str, list[str] | str | None]:
    """Infer useful analytical columns for generic datasets."""
    columns = list(df.columns)
    lower_map = {column: str(column).strip().lower() for column in columns}

    date_candidates = [
        column
        for column, lowered in lower_map.items()
        if any(hint in lowered for hint in DATE_COLUMN_HINTS)
    ]
    if not date_candidates:
        date_candidates = [column for column in columns if pd.api.types.is_datetime64_any_dtype(df[column])]

    numeric_columns = [column for column in columns if pd.api.types.is_numeric_dtype(df[column])]
    categorical_columns = [
        column
        for column in columns
        if column not in numeric_columns and column not in date_candidates
    ]

    if not date_candidates:
        date_candidate = None
    else:
        date_candidate = date_candidates[0]

    return {
        "date_column": date_candidate,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dates and numeric columns while preserving arbitrary dataset structure."""
    clean_df = df.copy()
    clean_df = clean_df.replace({"": np.nan, " ": np.nan})

    for column in clean_df.columns:
        if clean_df[column].dtype == object:
            clean_df[column] = clean_df[column].astype(str).str.strip()

    roles = detect_column_roles(clean_df)
    date_column = roles["date_column"]
    if date_column:
        clean_df[date_column] = pd.to_datetime(clean_df[date_column], errors="coerce")

    for column in roles["numeric_columns"]:
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")

    clean_df = clean_df.dropna(how="all").reset_index(drop=True)
    return clean_df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enrich sales data with standard business metrics."""
    clean_df = df.copy()

    clean_df["Order Date"] = pd.to_datetime(clean_df["Order Date"], errors="coerce")
    clean_df = clean_df.dropna(subset=["Order Date", "Sales", "Profit"]).copy()

    numeric_cols = ["Sales", "Profit", "Discount", "Quantity"]
    for col in numeric_cols:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

    clean_df = clean_df.dropna(subset=numeric_cols).copy()
    clean_df = clean_df[clean_df["Sales"] >= 0].copy()

    clean_df["Year"] = clean_df["Order Date"].dt.year
    clean_df["Month"] = clean_df["Order Date"].dt.to_period("M").dt.to_timestamp()
    clean_df["Profit Margin"] = np.where(clean_df["Sales"] > 0, clean_df["Profit"] / clean_df["Sales"], 0)

    return clean_df.sort_values("Order Date").reset_index(drop=True)


def apply_filters(
    df: pd.DataFrame,
    regions: list[str] | None = None,
    categories: list[str] | None = None,
    years: list[int] | None = None,
    segments: list[str] | None = None,
) -> pd.DataFrame:
    """Apply dashboard-level filters and return a safe copy."""
    filt = df.copy()

    if regions:
        filt = filt[filt["Region"].isin(regions)]
    if categories:
        filt = filt[filt["Category"].isin(categories)]
    if years:
        filt = filt[filt["Year"].isin(years)]
    if segments:
        filt = filt[filt["Segment"].isin(segments)]

    return filt.copy()
