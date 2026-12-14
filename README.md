# Fremont Bridge bicycle forecasting

Analysis and 7-day forecast of bicycle crossings on Seattle's Fremont Bridge, using hourly counts from 1 January 2023 to 30 November 2026.

| Task | Question | Report |
|---|---|---|
| 1. Insights | What does the data show, and how were missing values treated? | [Task1_Data_Insights_Report.pdf](reports/Task1_Data_Insights_Report.pdf) |
| 2. Forecast | How many crossings are expected each day from 1 to 7 December 2026? | [Task2_Forecast_Report.pdf](reports/Task2_Forecast_Report.pdf) |

## Key results

- **The data has hidden faults.** A counter outage from 12 to 18 November 2026 is recorded as zeros. The counter's behaviour also changed abruptly in July 2025 and January 2026, and 75 days have hourly values that look estimated.
- **The forecast is 14,663 crossings for the week,** from a Ridge Regression model using only the Total column. See the [daily forecast](reports/results/task2_forecast_1-7_Dec_2026.csv).
- **Ridge beats the seasonal naive baseline** (same weekday last week) over a rolling one-year back-test:

| Model | MAE (crossings per day) | WAPE |
|---|---|---|
| Ridge Regression | 580 | 16.8% |
| Seasonal naive | 784 | 22.7% |

The reports cover the method, assumptions and limitations.

## Folder structure

```
├── Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv   Raw data
├── requirements.txt
├── data/
│   └── fremont_hourly_clean.csv    Cleaned hourly data, with imputed hours flagged
├── src/
│   ├── data_prep.py                Cleans the data and tests the imputation method
│   ├── task1_report.py             Task 1 charts and PDF
│   ├── task2_forecast.py           Task 2 model, back-test and forecast
│   └── task2_report.py             Task 2 charts and PDF
└── reports/
    ├── Task1_Data_Insights_Report.pdf
    ├── Task2_Forecast_Report.pdf
    ├── figures/                    Charts used in the reports
    └── results/                    Task 2 forecast, metrics, back-test and tuning (CSV)
```

## Setup

Requires Python 3.11 or later (developed with 3.13). From the project folder:

```
pip install -r requirements.txt
```

## Reproduce the reports

```
python src/data_prep.py
python src/task1_report.py
python src/task2_forecast.py
python src/task2_report.py
```

Run `task2_forecast.py` before `task2_report.py`, which reads its results. Each script overwrites its earlier output.

## Data source

[Fremont Bridge bicycle counter](https://cos-data.seattle.gov/d/65db-xm6k), City of Seattle open data portal.
