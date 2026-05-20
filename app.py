from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.forecasting import forecast_sales_linear_regression
from utils.insights import generate_ai_insights
from utils.preprocessing import apply_filters, clean_dataset, detect_column_roles, ensure_dataset, load_any_csv
from utils.risk_detection import detect_sales_risks


st.set_page_config(
    page_title="SalesIQ Dashboard",
    page_icon="SIQ",
    layout="wide",
    initial_sidebar_state="expanded",
)


THEME = {
    "bg": "#090f1f",
    "panel": "rgba(255, 255, 255, 0.08)",
    "panel_border": "rgba(255, 255, 255, 0.2)",
    "text": "#ebf0ff",
    "muted": "#9da8c8",
    "accent": "#22d3ee",
    "accent_alt": "#34d399",
    "danger": "#ef4444",
    "warning": "#f59e0b",
    "healthy": "#22c55e",
}


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

        .stApp {{
            background:
                radial-gradient(circle at 8% 12%, rgba(34, 211, 238, 0.18), transparent 34%),
                radial-gradient(circle at 85% 16%, rgba(52, 211, 153, 0.17), transparent 30%),
                linear-gradient(155deg, #060b18 0%, #0a1428 52%, #121c34 100%);
            color: {THEME['text']};
            font-family: 'Outfit', 'Segoe UI', sans-serif;
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(190deg, #0b1223 0%, #121a2f 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}

        [data-testid="stSidebar"] * {{
            color: {THEME['text']} !important;
        }}

        .block-container {{
            padding-top: 3.0rem;
            padding-bottom: 1.5rem;
        }}

        .siq-title {{
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: 0.3px;
            line-height: 1.25;
            margin-top: 0.35rem;
            margin-bottom: 0.2rem;
        }}

        .siq-subtitle {{
            color: {THEME['muted']};
            margin-bottom: 1.2rem;
        }}

        .brand-badge {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 14px 14px;
            border-radius: 16px;
            background: linear-gradient(140deg, rgba(34, 211, 238, 0.16), rgba(52, 211, 153, 0.14));
            border: 1px solid rgba(180, 245, 255, 0.22);
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
            margin: 0.4rem 0 1rem 0;
        }}

        .brand-mark {{
            width: 44px;
            height: 44px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            color: #06121e;
            background: linear-gradient(135deg, #22d3ee 0%, #34d399 100%);
            flex-shrink: 0;
        }}

        .brand-copy {{
            line-height: 1.15;
        }}

        .brand-copy strong {{
            display: block;
            font-size: 0.98rem;
            letter-spacing: 0.2px;
        }}

        .brand-copy span {{
            color: {THEME['muted']};
            font-size: 0.78rem;
        }}

        .card {{
            position: relative;
            background: {THEME['panel']};
            border: 1px solid {THEME['panel_border']};
            backdrop-filter: blur(12px);
            border-radius: 14px;
            padding: 16px 16px 14px 16px;
            min-height: 112px;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
            transition: transform 0.25s ease, box-shadow 0.25s ease;
            animation: reveal 0.45s ease;
        }}

        .card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 16px 34px rgba(0, 0, 0, 0.36);
        }}

        .metric-tag {{
            display: inline-block;
            background: linear-gradient(140deg, rgba(34, 211, 238, 0.2), rgba(52, 211, 153, 0.2));
            color: #bff7ff;
            border: 1px solid rgba(180, 245, 255, 0.36);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.7px;
            padding: 2px 7px;
            border-radius: 999px;
            margin-bottom: 7px;
        }}

        .metric-label {{
            color: {THEME['muted']};
            font-size: 0.86rem;
            margin-top: 0.12rem;
        }}

        .metric-value {{
            font-size: 1.5rem;
            font-weight: 700;
            letter-spacing: 0.2px;
        }}

        .section-card {{
            background: {THEME['panel']};
            border: 1px solid {THEME['panel_border']};
            border-radius: 14px;
            padding: 14px;
            margin-bottom: 12px;
            backdrop-filter: blur(10px);
        }}

        .alert {{
            border-radius: 12px;
            padding: 12px 14px;
            border: 1px solid transparent;
            margin-bottom: 9px;
            font-size: 0.95rem;
        }}

        .alert-high {{
            background: rgba(239, 68, 68, 0.14);
            border-color: rgba(239, 68, 68, 0.55);
        }}

        .alert-warning {{
            background: rgba(245, 158, 11, 0.16);
            border-color: rgba(245, 158, 11, 0.52);
        }}

        .alert-healthy {{
            background: rgba(34, 197, 94, 0.14);
            border-color: rgba(34, 197, 94, 0.45);
        }}

        .insight {{
            border-left: 4px solid rgba(34, 211, 238, 0.8);
            background: rgba(8, 17, 32, 0.58);
            border-radius: 8px;
            padding: 9px 12px;
            margin-bottom: 7px;
        }}

        @keyframes reveal {{
            from {{
                opacity: 0;
                transform: translateY(8px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0px);
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data(dataset_path: Path) -> pd.DataFrame:
    if dataset_path.name == "sales_data.csv":
        return ensure_dataset(dataset_path)
    return load_any_csv(dataset_path)


def hash_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_duplicate_datasets(selected_path: Path) -> list[str]:
    selected_path = Path(selected_path)
    if not selected_path.exists():
        return []

    selected_hash = hash_file(selected_path)
    duplicates: list[str] = []
    for csv_path in Path("dataset").glob("*.csv"):
        if csv_path == selected_path:
            continue
        try:
            if hash_file(csv_path) == selected_hash:
                duplicates.append(csv_path.name)
        except OSError:
            continue
    return duplicates


def calc_growth_pct(df: pd.DataFrame) -> float:
    if {"Month", "Sales"}.issubset(df.columns):
        monthly = df.groupby("Month", as_index=False)["Sales"].sum().sort_values("Month")
        if len(monthly) < 2:
            return 0.0
        current, previous = monthly["Sales"].iloc[-1], monthly["Sales"].iloc[-2]
        return float(((current - previous) / previous) * 100) if previous else 0.0

    roles = detect_column_roles(df)
    date_column = roles["date_column"]
    numeric_columns = list(roles["numeric_columns"])
    if not date_column or not numeric_columns:
        return 0.0

    time_metric = numeric_columns[0]
    temp = df[[date_column, time_metric]].copy().dropna()
    if temp.empty:
        return 0.0

    temp[date_column] = pd.to_datetime(temp[date_column], errors="coerce")
    temp = temp.dropna(subset=[date_column])
    if temp.empty:
        return 0.0

    monthly = temp.assign(Month=temp[date_column].dt.to_period("M").dt.to_timestamp()).groupby("Month", as_index=False)[time_metric].sum().sort_values("Month")
    if len(monthly) < 2:
        return 0.0
    current, previous = monthly[time_metric].iloc[-1], monthly[time_metric].iloc[-2]
    return float(((current - previous) / previous) * 100) if previous else 0.0


def render_kpi_card(tag: str, label: str, value: str) -> str:
    return (
        "<div class='card'>"
        f"<div class='metric-tag'>{tag}</div>"
        f"<div class='metric-value'>{value}</div>"
        f"<div class='metric-label'>{label}</div>"
        "</div>"
    )


def section_header(title: str, subtitle: str | None = None) -> None:
    st.markdown("<div style='height: 0.25rem;'></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='siq-title'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='siq-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


def build_sidebar() -> tuple[str, Path]:
    st.sidebar.markdown("## SalesIQ Dashboard")
    st.sidebar.markdown(
        """
        <div class="brand-badge">
            <div class="brand-mark">SIQ</div>
            <div class="brand-copy">
                <strong>SalesIQ</strong>
                <span>AI analytics workspace</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_dir = Path("dataset")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    dataset_files = sorted(dataset_dir.glob("*.csv"))
    dataset_options = [Path("dataset") / "sales_data.csv"]
    dataset_options.extend(path for path in dataset_files if path.name != "sales_data.csv")

    st.sidebar.markdown("### Dataset")
    selected_dataset_name = st.sidebar.selectbox(
        "Choose dataset",
        options=[path.name for path in dataset_options],
        index=0,
    )
    selected_dataset_path = dataset_dir / selected_dataset_name

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Risk Intelligence", "Forecasting", "AI Insights", "Data Explorer"],
    )
    return page, selected_dataset_path


def build_filters(df: pd.DataFrame) -> dict[str, object]:
    roles = detect_column_roles(df)
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Filters")

    if all(column in df.columns for column in ["Region", "Category", "Year", "Segment"]):
        regions = sorted(df["Region"].dropna().unique().tolist())
        categories = sorted(df["Category"].dropna().unique().tolist())
        years = sorted(df["Year"].dropna().unique().tolist())
        segments = sorted(df["Segment"].dropna().unique().tolist())

        return {
            "mode": "sales",
            "regions": st.sidebar.multiselect("Region", regions, default=regions),
            "categories": st.sidebar.multiselect("Category", categories, default=categories),
            "years": st.sidebar.multiselect("Year", years, default=years),
            "segments": st.sidebar.multiselect("Segment", segments, default=segments),
        }

    selected_filters: dict[str, list[str]] = {}
    categorical_columns = list(roles["categorical_columns"])
    for column in categorical_columns[:3]:
        unique_values = sorted(df[column].dropna().astype(str).unique().tolist())
        if unique_values:
            selected_filters[column] = st.sidebar.multiselect(column, unique_values, default=unique_values)

    return {
        "mode": "generic",
        "categorical_filters": selected_filters,
        "date_column": roles["date_column"],
    }


def apply_generic_filters(df: pd.DataFrame, selected_filters: dict[str, list[str]]) -> pd.DataFrame:
    filtered = df.copy()
    for column, values in selected_filters.items():
        if column in filtered.columns and values:
            filtered = filtered[filtered[column].astype(str).isin(values)]
    return filtered.copy()


def pick_primary_columns(df: pd.DataFrame) -> dict[str, str | None]:
    roles = detect_column_roles(df)
    date_column = roles["date_column"]
    numeric_columns = list(roles["numeric_columns"])
    categorical_columns = list(roles["categorical_columns"])

    return {
        "date": date_column,
        "primary_numeric": numeric_columns[0] if numeric_columns else None,
        "secondary_numeric": numeric_columns[1] if len(numeric_columns) > 1 else None,
        "primary_category": categorical_columns[0] if categorical_columns else None,
        "secondary_category": categorical_columns[1] if len(categorical_columns) > 1 else None,
    }


def render_generic_summary(df: pd.DataFrame) -> None:
    roles = detect_column_roles(df)
    numeric_columns = list(roles["numeric_columns"])
    categorical_columns = list(roles["categorical_columns"])
    date_column = roles["date_column"]

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Dataset Overview")

    metrics = st.columns(4)
    with metrics[0]:
        st.metric("Rows", f"{len(df):,}")
    with metrics[1]:
        st.metric("Columns", f"{len(df.columns):,}")
    with metrics[2]:
        st.metric("Numeric Columns", f"{len(numeric_columns):,}")
    with metrics[3]:
        st.metric("Categorical Columns", f"{len(categorical_columns):,}")

    if date_column:
        st.caption(f"Date column detected: {date_column}")
    else:
        st.caption("No date column detected; charts will focus on distributions and category breakdowns.")

    st.markdown("</div>", unsafe_allow_html=True)


def render_dynamic_kpis(df: pd.DataFrame) -> None:
    roles = detect_column_roles(df)
    numeric_columns = list(roles["numeric_columns"])
    date_column = roles["date_column"]
    categorical_columns = list(roles["categorical_columns"])

    cards = []
    cards.append(("ROWS", "Rows", f"{len(df):,}"))
    cards.append(("COLS", "Columns", f"{len(df.columns):,}"))

    if numeric_columns:
        first_numeric = numeric_columns[0]
        cards.append(("NUM", f"Avg {first_numeric}", f"{df[first_numeric].mean():,.2f}"))
        cards.append(("MAX", f"Max {first_numeric}", f"{df[first_numeric].max():,.2f}"))
    else:
        cards.append(("NUM", "Numeric Fields", "0"))
        cards.append(("CAT", "Categorical Fields", f"{len(categorical_columns):,}"))

    if date_column:
        cards.append(("DATE", "Date Field", str(date_column)))
    else:
        cards.append(("DATE", "Date Field", "None"))

    columns = st.columns(5)
    for column, (tag, label, value) in zip(columns, cards[:5]):
        with column:
            st.markdown(render_kpi_card(tag, label, value), unsafe_allow_html=True)


def render_generic_charts(df: pd.DataFrame) -> None:
    roles = detect_column_roles(df)
    numeric_columns = list(roles["numeric_columns"])
    categorical_columns = list(roles["categorical_columns"])
    date_column = roles["date_column"]

    left, right = st.columns(2)
    if date_column and numeric_columns:
        time_column = numeric_columns[0]
        time_series = (
            df.dropna(subset=[date_column, time_column])
            .groupby(pd.Grouper(key=date_column, freq="M"), as_index=False)[time_column]
            .sum()
        )
        with left:
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader(f"Trend of {time_column}")
            fig = px.line(time_series, x=date_column, y=time_column, markers=True)
            fig.update_traces(line=dict(width=3, color=THEME["accent"]))
            fig.update_layout(template="plotly_dark", height=360, margin=dict(l=16, r=16, t=18, b=12))
            st.plotly_chart(fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
    elif numeric_columns:
        with left:
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader(f"Distribution of {numeric_columns[0]}")
            fig = px.histogram(df, x=numeric_columns[0], nbins=30, color_discrete_sequence=[THEME["accent"]])
            fig.update_layout(template="plotly_dark", height=360, margin=dict(l=16, r=16, t=18, b=12))
            st.plotly_chart(fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    if len(numeric_columns) >= 2:
        with right:
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader("Numeric Relationship")
            fig = px.scatter(df, x=numeric_columns[0], y=numeric_columns[1])
            fig.update_layout(template="plotly_dark", height=360, margin=dict(l=16, r=16, t=18, b=12))
            st.plotly_chart(fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)
    elif categorical_columns:
        with right:
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader(f"Top values in {categorical_columns[0]}")
            counts = df[categorical_columns[0]].fillna("Unknown").value_counts().head(10).reset_index()
            counts.columns = [categorical_columns[0], "Count"]
            fig = px.bar(counts.sort_values("Count"), x="Count", y=categorical_columns[0], orientation="h", color="Count", color_continuous_scale="Viridis")
            fig.update_layout(template="plotly_dark", height=360, margin=dict(l=16, r=16, t=18, b=12), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)


def generate_generic_insights(df: pd.DataFrame) -> list[str]:
    roles = detect_column_roles(df)
    numeric_columns = list(roles["numeric_columns"])
    categorical_columns = list(roles["categorical_columns"])
    insights: list[str] = []

    if numeric_columns:
        metric = numeric_columns[0]
        mean_value = df[metric].mean()
        max_value = df[metric].max()
        insights.append(f"{metric} is the most informative numeric field in this dataset, with an average of {mean_value:,.2f}.")
        insights.append(f"The maximum recorded {metric} is {max_value:,.2f}, indicating a meaningful upper range to monitor.")

    if categorical_columns:
        category = categorical_columns[0]
        top_value = df[category].fillna("Unknown").mode(dropna=True)
        if not top_value.empty:
            insights.append(f"{category} is dominated by {top_value.iloc[0]!s}, which may shape the overall dataset behavior.")

    if len(numeric_columns) >= 2:
        corr = df[numeric_columns[:2]].corr(numeric_only=True).iloc[0, 1]
        if pd.notna(corr):
            if abs(corr) >= 0.7:
                insights.append(f"{numeric_columns[0]} and {numeric_columns[1]} move together strongly (correlation {corr:.2f}).")
            else:
                insights.append(f"{numeric_columns[0]} and {numeric_columns[1]} have only a weak relationship (correlation {corr:.2f}).")

    if not insights:
        insights.append("This dataset has limited structure for automatic insight generation, but it is still ready for filtering and export.")

    return insights[:5]


def main() -> None:
    inject_css()

    with st.spinner("Loading sales intelligence engine..."):
        df = load_data(Path("dataset") / "sales_data.csv")

    page, dataset_path = build_sidebar()

    with st.spinner(f"Loading {dataset_path.name}..."):
        df = load_data(dataset_path)

    duplicates = find_duplicate_datasets(dataset_path)

    filter_config = build_filters(df)

    if filter_config["mode"] == "sales":
        filtered = apply_filters(
            df,
            regions=filter_config["regions"],
            categories=filter_config["categories"],
            years=filter_config["years"],
            segments=filter_config["segments"],
        )
    else:
        filtered = apply_generic_filters(df, filter_config["categorical_filters"])

    if filtered.empty:
        st.warning("No records match the selected filters. Adjust filters to continue.")
        return

    roles = detect_column_roles(filtered)
    numeric_columns = list(roles["numeric_columns"])
    categorical_columns = list(roles["categorical_columns"])
    date_column = roles["date_column"]
    column_map = pick_primary_columns(filtered)

    section_header("SalesIQ Dashboard", "AI-powered sales analytics and predictive business intelligence")

    dataset_note = [f"Selected dataset: {dataset_path.name}", f"Rows: {len(df):,}", f"Columns: {len(df.columns):,}"]
    if duplicates:
        dataset_note.append(f"Identical to: {', '.join(duplicates)}")
        st.warning(
            f"{dataset_path.name} has the same contents as {', '.join(duplicates)}. The numbers will match because the files are duplicates.")
    else:
        st.info(f"{dataset_note[0]} | {dataset_note[1]} | {dataset_note[2]}")

    if {"Sales", "Profit"}.issubset(filtered.columns):
        total_sales = filtered["Sales"].sum()
        total_profit = filtered["Profit"].sum()
        total_orders = len(filtered)
        avg_order_value = filtered["Sales"].mean()
        growth_pct = calc_growth_pct(filtered)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(render_kpi_card("SLS", "Total Sales", f"${total_sales:,.0f}"), unsafe_allow_html=True)
        with c2:
            st.markdown(render_kpi_card("PFT", "Total Profit", f"${total_profit:,.0f}"), unsafe_allow_html=True)
        with c3:
            st.markdown(render_kpi_card("ORD", "Total Orders", f"{total_orders:,}"), unsafe_allow_html=True)
        with c4:
            st.markdown(render_kpi_card("AOV", "Avg Order Value", f"${avg_order_value:,.2f}"), unsafe_allow_html=True)
        with c5:
            growth_color = "#22c55e" if growth_pct >= 0 else "#ef4444"
            st.markdown(
                render_kpi_card("GRW", "Growth %", f"<span style='color:{growth_color}'>{growth_pct:+.2f}%</span>"),
                unsafe_allow_html=True,
            )
    else:
        render_dynamic_kpis(filtered)

    if {"Month", "Sales"}.issubset(filtered.columns):
        monthly_sales = filtered.groupby("Month", as_index=False)["Sales"].sum().sort_values("Month")
    else:
        monthly_sales = pd.DataFrame(columns=["Month", "Sales"])

    profit_by_region = (
        filtered.groupby("Region", as_index=False)["Profit"].sum().sort_values("Profit", ascending=False)
        if {"Region", "Profit"}.issubset(filtered.columns)
        else pd.DataFrame(columns=["Region", "Profit"])
    )
    sales_by_category = (
        filtered.groupby("Category", as_index=False)["Sales"].sum().sort_values("Sales", ascending=False)
        if {"Category", "Sales"}.issubset(filtered.columns)
        else pd.DataFrame(columns=["Category", "Sales"])
    )
    top_products = (
        filtered.groupby("Product Name", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
        .head(10)
        if {"Product Name", "Sales"}.issubset(filtered.columns)
        else pd.DataFrame(columns=["Product Name", "Sales"])
    )

    forecast_df, forecast_growth = forecast_sales_linear_regression(filtered, periods=1) if {"Month", "Sales"}.issubset(filtered.columns) else (pd.DataFrame(columns=["ds", "actual", "predicted", "series"]), 0.0)
    risks = detect_sales_risks(filtered) if {"Month", "Sales", "Profit"}.issubset(filtered.columns) else []
    insights = generate_ai_insights(filtered) if {"Category", "Sub-Category", "Profit", "Discount", "Sales"}.issubset(filtered.columns) else generate_generic_insights(filtered)

    if page == "Overview":
        if not {"Sales", "Profit"}.issubset(filtered.columns):
            render_generic_summary(filtered)
            render_generic_charts(filtered)
        else:
            left, right = st.columns([1.5, 1])

            with left:
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.subheader("Monthly Sales Trend")
                fig = px.line(monthly_sales, x="Month", y="Sales", markers=True)
                fig.update_traces(line=dict(width=3, color=THEME["accent"]))
                fig.update_layout(template="plotly_dark", height=360, margin=dict(l=16, r=16, t=18, b=12))
                st.plotly_chart(fig, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

            with right:
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.subheader("Profit by Region")
                fig = px.bar(profit_by_region, x="Region", y="Profit", color="Profit", color_continuous_scale="Tealgrn")
                fig.update_layout(template="plotly_dark", height=360, margin=dict(l=16, r=16, t=18, b=12), coloraxis_showscale=False)
                st.plotly_chart(fig, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

            row2_col1, row2_col2 = st.columns([1, 1.5])

            with row2_col1:
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.subheader("Sales by Category")
                fig = px.pie(sales_by_category, values="Sales", names="Category", hole=0.62)
                fig.update_traces(textposition="inside", textinfo="percent+label")
                fig.update_layout(template="plotly_dark", height=350, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
                st.plotly_chart(fig, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

            with row2_col2:
                st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                st.subheader("Top 10 Products by Sales")
                fig = px.bar(top_products.sort_values("Sales"), x="Sales", y="Product Name", orientation="h", color="Sales", color_continuous_scale="Viridis")
                fig.update_layout(template="plotly_dark", height=350, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
                st.plotly_chart(fig, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

    elif page == "Risk Intelligence":
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("AI Sales Risk Detector")
        st.caption("Automated detection of dataset-specific risks and patterns")

        if risks:
            for risk in risks:
                level = risk.get("level", "warning")
                if level not in {"high", "warning", "healthy"}:
                    level = "warning"
                st.markdown(f"<div class='alert alert-{level}'>{risk.get('message', '')}</div>", unsafe_allow_html=True)
        else:
            st.info("This dataset does not expose the sales fields needed for sales-specific risk detection, so the risk page is intentionally minimal.")

        st.markdown("</div>", unsafe_allow_html=True)

    elif page == "Forecasting":
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Sales Forecasting")
        if {"Month", "Sales"}.issubset(filtered.columns):
            st.caption("Linear Regression model projecting next-month revenue")

            hist = forecast_df[forecast_df["series"] == "Actual"]
            fut = forecast_df[forecast_df["series"] == "Forecast"]

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=hist["ds"],
                    y=hist["actual"],
                    mode="lines+markers",
                    name="Actual Sales",
                    line=dict(color=THEME["accent"], width=3),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_df["ds"],
                    y=forecast_df["predicted"],
                    mode="lines",
                    name="Predicted Trend",
                    line=dict(color=THEME["accent_alt"], width=3, dash="dash"),
                )
            )
            fig.update_layout(template="plotly_dark", height=430, margin=dict(l=16, r=16, t=14, b=12))
            st.plotly_chart(fig, width="stretch")

            if not fut.empty:
                next_month = pd.to_datetime(fut["ds"].iloc[0]).strftime("%B %Y")
                next_pred = fut["predicted"].iloc[0]
                st.info(f"Forecast for {next_month}: ${next_pred:,.2f} ({forecast_growth:+.2f}% vs latest month)")
        else:
            st.info("Forecasting is only available for datasets with a date column and a numeric sales-like column.")

        st.markdown("</div>", unsafe_allow_html=True)

    elif page == "AI Insights":
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Smart AI Insights Generator")
        st.caption("Automatically generated strategic signals based on current filtered data")

        for item in insights:
            st.markdown(f"<div class='insight'>{item}</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Data Explorer")
        st.caption("Inspect and export filtered sales records")

        csv_data = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Filtered Data to CSV",
            data=csv_data,
            file_name="salesiq_filtered_data.csv",
            mime="text/csv",
        )

        st.dataframe(filtered.sort_values("Order Date", ascending=False), width="stretch", height=460)
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
