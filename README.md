# Mumbai Urban Intelligence

An air quality analysis of Mumbai, built in Python with a Power BI dashboard. It cleans daily Air Quality Index (AQI) readings from several monitoring stations, explores how AQI varies by month, station and year, compares two forecasting models on held-out data, and produces an explainable daily risk score.

## Questions

1. How does AQI vary by month, station and year in Mumbai?
2. Can a simple ARIMA model forecast daily AQI better than a seasonal-naive baseline?
3. Which days carry the highest health-risk score, based on AQI, wind and humidity?

## Data sources

- **AQI:** Daily station readings in wide CSV format (one row per day, one column per hour), from the CPCB and MPCB monitoring network. The raw files are not included in the repository.
- **Weather:** Hourly and daily historical weather from the Open-Meteo historical API, which serves ERA5 reanalysis data. This is modelled data, not measurements from a weather station. The local fetch script was run on the author's laptop.

## Data methodology

Each raw file is reshaped from wide to long format, with one row per station-hour. Values are then handled as follows:

- **Missing hours:** Gaps of up to 3 consecutive hours are linearly interpolated. Longer gaps stay missing.
- **Outliers:** Values outside 0 to 500 are removed.
- **Daily AQI:** A day is aggregated only if it has at least 18 of 24 valid hours. Days below that threshold are not reliable and are excluded from analysis.
- **Partial years:** A station-year with fewer than 300 reliable days is flagged as partial and excluded from the EDA scope.
- **Observed vs imputed:** Every row carries an `is_missing` flag, so that analysis can be restricted to observed values.

## Pipeline

Run the steps in this order from the project root:

~~~bash
python src/ingestion/parse_aqi_wide.py        # reshape raw CSVs to long format
python src/ingestion/run_fetch_weather_local.py  # fetch Open-Meteo weather
python src/ingestion/clean_aqi.py             # hourly -> daily, flags, reliability
python src/ingestion/eda_aqi.py               # charts and key findings
python src/ingestion/forecast_aqi.py          # ARIMA vs seasonal naive
python src/ingestion/risk_score.py            # daily risk scores