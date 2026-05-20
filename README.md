# SalesIQ Dashboard

SalesIQ Dashboard is an AI-powered sales analytics and business intelligence app built with Streamlit.

Repository: https://github.com/Pantham1230/SalesIQ-dashboard

## Overview

This project combines descriptive analytics, risk detection, forecasting, and automated business insights in one modern dashboard UI.

It is designed for:

- Portfolio demonstrations
- Internship/project showcases
- Quick retail/superstore KPI analysis
- Multi-dataset side-by-side demo scenarios

## Core Features

- KPI cards for Sales, Profit, Orders, AOV, and Growth
- Sales risk detection (decline, discount pressure, profit weakness)
- Forecasting via Linear Regression
- Auto-generated insights from current filters
- Dataset selector from the `dataset/` folder
- Duplicate dataset detection warning
- CSV export of filtered data
- Dark glassmorphism dashboard design

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn
- Pillow

## Project Structure

```text
SalesIQ/
├── app.py
├── requirements.txt
├── .gitignore
├── assets/
│   └── logo.png
├── dataset/
│   ├── sales_data.csv
│   ├── retail_growth.csv
│   ├── tech_focus.csv
│   ├── furniture_pressure.csv
│   ├── office_stable.csv
│   └── discount_heavy.csv
├── screenshots/
│   ├── Dashboard.jpeg
│   ├── Trends & Profits.jpeg
│   ├── Forecasts.jpeg
│   ├── AI insights.jpeg
│   ├── data visualization.jpeg
│   └── dataset.jpeg
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── risk_detection.py
│   ├── forecasting.py
│   └── insights.py
└── README.md
```

## Quick Start

1. Clone the repository:

```bash
git clone https://github.com/Pantham1230/SalesIQ-dashboard.git
cd SalesIQ-dashboard
```

2. Create and activate virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the app:

```bash
python -m streamlit run app.py
```

## Dataset Behavior

- Put CSV files in the `dataset/` folder.
- Select any dataset from the sidebar dropdown.
- If sales-style columns are present, the app uses full sales intelligence mode.
- If columns differ, the app switches to generic analytics mode.
- If files are duplicates, the app shows a warning that results may match.

### Sales Columns (recommended)

- `Order Date`
- `Sales`
- `Profit`
- `Discount`
- `Category`
- `Sub-Category`
- `Region`
- `Customer Name`
- `Product Name`
- `Quantity`
- `Segment`
- `Ship Mode`

## Demo Datasets Included

The following generated files are included to produce visibly different dashboard outcomes:

- `retail_growth.csv`
- `tech_focus.csv`
- `furniture_pressure.csv`
- `office_stable.csv`
- `discount_heavy.csv`

## Screenshots

### Dashboard
![Dashboard](screenshots/Dashboard.jpeg)

### Trends and Profits
![Trends and Profits](screenshots/Trends%20%26%20Profits.jpeg)

### Forecasts
![Forecasts](screenshots/Forecasts.jpeg)

### AI Insights
![AI Insights](screenshots/AI%20insights.jpeg)

### Data Visualization
![Data Visualization](screenshots/data%20visualization.jpeg)

### Dataset View
![Dataset View](screenshots/dataset.jpeg)

## Future Improvements

- Prophet-based forecasting option
- What-if scenario simulator
- PDF report export
- Cloud deployment pipeline

## License

For educational and portfolio use.
