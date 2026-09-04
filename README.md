# Mumbai Urban Intelligence & Forecasting Platform

An end-to-end air quality analytics platform for Mumbai, built from real public
data. The project covers ingestion, cleaning, exploratory analysis, time-series
forecasting, and an explainable environmental risk score, delivered through a
6-page Power BI dashboard.

## Project Objective

Answer real analytical questions about Mumbai's air quality using real,
verified public data:

- How does Mumbai's air quality vary by season and by location?
- Which monitoring stations are consistently the most polluted?
- Can PM2.5/AQI be forecast, and does a real model beat a naive baseline?
- How are weather variables (rainfall, humidity, wind) associated with AQI?
- Can a transparent, explainable risk score combine AQI and weather into a
  single daily risk classification?

## Data Sources

| Source | Data | Coverage |
|---|---|---|
| [data.opencity.in](https://data.opencity.in) (CPCB/MPCB) | Hourly AQI readings, 5 Mumbai stations | 2017–2023 |
| [Open-Meteo Historical Weather API](https://open-meteo.com) | Temperature, rainfall, humidity, wind | 2017–2023 |

Stations covered: Bandra MPCB, Borivali East MPCB, Chakala Andheri East IITM,
Chembur MPCB, Colaba MPCB.

**Data quality notes discovered during verification:**
- Bandra MPCB stopped transmitting entirely in 2022–2023 (0% coverage) — the
  station was excluded from forecasting and yearly-trend analysis for those years.
- Stations came online at different times (2017–2020) — station-years with
  fewer than 300 reliable days are flagged as partial and excluded from
  annual comparisons to avoid bias.
- ~40% of raw hourly readings in some stations were missing due to sensor
  downtime. Gaps ≤3 hours were linearly interpolated; longer gaps were left
  as missing and days with <75% hourly coverage were marked unreliable.

## Pipeline Architecture

```
Raw CSVs (CPCB/MPCB) ──┐
                        ├─→ Ingestion (parse_aqi_wide.py) ─→ Long-format hourly data
Open-Meteo API ─────────┘
                                    │
                                    ▼
                        Cleaning (clean_aqi.py)
                        - outlier removal
                        - short-gap interpolation
                        - hourly → daily aggregation
                        - AQI category labeling
                        - partial-year flagging
                                    │
                                    ▼
                        Clean daily dataset
                          │              │              │
                          ▼              ▼              ▼
                 EDA (eda_aqi.py)  Forecasting     Risk Scoring
                 6 charts          (forecast_aqi.py) (risk_score.py)
                                   Baseline + ARIMA   Explainable score
                          │              │              │
                          └──────────────┴──────────────┘
                                    │
                                    ▼
                         Power BI Dashboard (6 pages)
```

## Key Findings

- **Seasonal pattern**: January is the worst month for AQI (avg ~164),
  August is the best (avg ~56) — a ~66% swing driven by monsoon rainfall.
- **Station comparison**: Chakala Andheri East IITM is consistently the most
  polluted station; Borivali East MPCB is consistently the cleanest.
- **Category distribution**: Mumbai air is predominantly Satisfactory to
  Moderate (~70% of reliable days); Severe days are extremely rare (<0.1%).
- **Weather association**: Rainfall shows a clear negative association with
  AQI. This is an association, not a proven causal effect — monsoon season
  also brings other simultaneous changes (wind, reduced construction, etc.),
  so causation cannot be isolated from this data alone.
- **Forecasting**: An ARIMA(2,1,2) model, validated on a held-out 2-year
  test period (2022–2023) with a rolling forecast, achieved an MAE of 39.9
  and RMSE of 51.6, a ~10.3% improvement over a seasonal-naive baseline.

## Forecasting Methodology

- **Baseline**: Seasonal naive (same day, previous year) — the minimum bar
  any model must beat.
- **Model**: ARIMA(2,1,2), refit every 30 days on a rolling basis to
  simulate realistic deployment.
- **Validation**: Time-based split — train on 2019–2021, test on 2022–2023.
  No random shuffling, since AQI is temporally autocorrelated and a random
  split would leak future information into training (data leakage).
- **Metrics**: MAE and RMSE, not accuracy — this is a regression problem,
  not classification.

## Risk Score Methodology

The **Mumbai Environmental Risk Score** is a project-developed analytical
score (not an official health or government risk assessment) that combines:

- **AQI component** (0–50 pts) — based on official CPCB AQI breakpoints
- **Wind penalty** (–10 to 0 pts) — higher wind speed disperses pollutants,
  reducing the score
- **Humidity addition** (0 to 10 pts) — higher humidity worsens breathing
  impact, increasing the score

Total score maps to: LOW / MODERATE / HIGH / VERY HIGH. Full logic is in
[`risk_score.py`](src/ingestion/risk_score.py).

## Dashboard

6-page Power BI dashboard (`dashboard/MUMBAIPROJECT.pbix`):

1. **Executive Overview** — headline KPIs, AQI trend, station comparison
2. **Air Quality Analysis** — monthly seasonality, AQI category distribution
3. **Forecasting** — model comparison (baseline vs ARIMA), improvement %
4. **Spatial Analysis** — Mumbai map with stations sized by average AQI
5. **Weather Impact** — rainfall and humidity vs AQI scatter plots
6. **Insights** — DAX-calculated automated findings (worst/best month,
   worst station, % days Poor or worse)

## Repository Structure

```
mumbai-urban-intelligence-platform/
├── dashboard/
│   └── MUMBAIPROJECT.pbix
├── data/
│   └── processed/
│       ├── mumbai_aqi_all_stations.csv
│       ├── mumbai_aqi_daily_clean.csv
│       ├── mumbai_risk_scores.csv
│       ├── mumbai_weather_daily.csv
│       └── mumbai_weather_hourly.csv
├── outputs/
│   ├── eda_charts/
│   ├── forecast_charts/
│   └── risk_charts/
├── src/
│   └── ingestion/
│       ├── parse_aqi_wide.py       # Ingestion: wide-format CSV → long format
│       ├── clean_aqi.py            # Cleaning: outliers, gaps, daily aggregation
│       ├── fetch_weather.py        # Weather ingestion (Open-Meteo API)
│       ├── run_fetch_weather_local.py
│       ├── eda_aqi.py              # Exploratory analysis + chart generation
│       ├── forecast_aqi.py         # Baseline + ARIMA forecasting
│       └── risk_score.py           # Environmental risk scoring
├── requirements.txt
└── README.md
```

## Tech Stack

- **Python**: pandas, numpy, statsmodels (ARIMA), matplotlib, seaborn, requests
- **Power BI**: DAX measures, relationships, map visuals
- **Data engineering**: custom parsers for non-standard wide-format CSVs,
  gap-aware interpolation, time-series-safe train/test splitting

## Limitations & Honest Caveats

- Weather-AQI relationships shown are associations, not proven causal effects.
- The risk score is a project-developed analytical tool for demonstration
  purposes, not a validated health or government risk assessment.
- Forecasting uses AQI history only — no real-time inputs like traffic,
  industrial activity, or fire events, which limits day-level precision.
  The model is positioned for directional trend forecasting, not precise
  daily predictions.
- Some stations have partial coverage in certain years; these are flagged
  in the data (`is_partial_year`) and excluded from annual comparisons.

## Setup

```bash
pip install -r requirements.txt

# Run the full pipeline in order:
python src/ingestion/run_fetch_weather_local.py
python src/ingestion/clean_aqi.py
python src/ingestion/eda_aqi.py
python src/ingestion/forecast_aqi.py
python src/ingestion/risk_score.py
```

## Author

Harsh Pawar
