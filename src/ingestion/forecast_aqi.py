"""
forecast_aqi.py
---------------
Time-series forecasting for Mumbai AQI, using the Colaba MPCB station.

STATION CHOICE:
  Colaba MPCB has reliable readings across the 2022-2023 test period.

OBSERVED vs IMPUTED:
  Every day is tracked as observed (a real reliable reading) or missing.
  Missing days are never scored. Filled values are used only as ARIMA
  input, never as ground truth.

BASELINE (Seasonal Naive):
  Prediction = the OBSERVED AQI exactly one year earlier. If that day
  was not observed, the prediction is blank. No filling.

ARIMA PROTOCOL:
  ARIMA(2,1,2), refit every 30 days. Each block is forecast from data
  available at the start of that block (30-day-ahead forecasts).

VALIDATION:
  Time-based split. Train = before 2022-01-01, Test = 2022-01-01 onward.
  Both models are scored on exactly the same observed test dates.

METRICS:
  MAE  - Mean Absolute Error (average error in AQI units)
  RMSE - Root Mean Square Error (penalises large errors more)
"""

import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")

FORECAST_STATION = "Colaba_MPCB"
TEST_START = pd.Timestamp("2022-01-01")

OUTPUT_DIR = Path("outputs/forecast_charts")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Load the daily series, keeping observed and missing days distinct
# ---------------------------------------------------------------------------

def prepare_series() -> pd.Series:
    """
    Return a complete daily series for the forecast station.

    Days with no reliable reading are NaN. Nothing is filled here, so
    the observed/missing distinction is preserved for evaluation.
    """
    df = pd.read_csv(
        "data/processed/mumbai_aqi_daily_clean.csv",
        parse_dates=["date"]
    )

    obs = (
        df[
            (df["station_name"] == FORECAST_STATION) &
            (df["is_reliable"])
        ]
        [["date", "aqi_daily"]]
        .set_index("date")
        .sort_index()["aqi_daily"]
    )

    full_range = pd.date_range(obs.index.min(), obs.index.max(), freq="D")
    raw = obs.reindex(full_range)

    print(f"  Forecast station: {FORECAST_STATION}")
    print(f"  Daily range: {raw.index.min().date()} -> {raw.index.max().date()} "
          f"({len(raw)} days)")
    print(f"  Observed days: {raw.notna().sum()}")
    print(f"  Missing days : {raw.isna().sum()}")
    print(f"  Mean observed AQI: {raw.mean():.1f}")

    return raw


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def train_test_split_ts(raw: pd.Series):
    train = raw[raw.index < TEST_START]
    test  = raw[raw.index >= TEST_START]

    print(f"\n  Train: {train.index.min().date()} -> {train.index.max().date()} "
          f"({len(train)} days, {train.notna().sum()} observed)")
    print(f"  Test : {test.index.min().date()} -> {test.index.max().date()} "
          f"({len(test)} days, {test.notna().sum()} observed)")

    return train, test


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def evaluate(actual: pd.Series, predicted: pd.Series, model_name: str,
             dates: pd.DatetimeIndex) -> dict:
    """
    Compute MAE and RMSE on the given dates only.
    The caller decides the dates, so both models use identical ones.
    """
    a = actual.loc[dates]
    p = predicted.loc[dates]

    mae  = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))

    print(f"\n  [{model_name}]  (n = {len(dates)} dates)")
    print(f"    MAE  : {mae:.1f} AQI points")
    print(f"    RMSE : {rmse:.1f} AQI points")

    return {"model": model_name, "MAE": round(mae, 1),
            "RMSE": round(rmse, 1), "n_dates": len(dates)}


# ---------------------------------------------------------------------------
# Model 1: Seasonal Naive baseline
# ---------------------------------------------------------------------------

def seasonal_naive_forecast(raw: pd.Series, test: pd.Series) -> pd.Series:
    """
    Prediction for each test date = the OBSERVED AQI one calendar year
    earlier. If that day was not observed, the prediction is NaN.
    """
    predictions = {}
    for date in test.index:
        last_year = date - pd.DateOffset(years=1)
        predictions[date] = raw.get(last_year, np.nan)

    pred = pd.Series(predictions, dtype=float)
    print(f"  Seasonal naive predictions available: {pred.notna().sum()} of {len(pred)}")
    return pred


# ---------------------------------------------------------------------------
# Model 2: ARIMA
# ---------------------------------------------------------------------------

def arima_forecast(raw: pd.Series, test: pd.Series) -> pd.Series:
    """
    ARIMA(2,1,2), refit every 30 days, forecasting each 30-day block
    from the history available before that block starts.

    The model input fills gaps by linear interpolation. That input is
    used only to fit the model. Filled values are never scored.
    """
    from statsmodels.tsa.arima.model import ARIMA

    predictions = {}
    test_dates  = test.index.tolist()
    chunk_size  = 30

    print(f"  Running ARIMA rolling forecast ({len(test_dates)} days)...")

    for i in range(0, len(test_dates), chunk_size):
        chunk = test_dates[i : i + chunk_size]

        # Everything strictly before this block, including observed test
        # days from earlier blocks. Unobserved days stay NaN here.
        history = raw.loc[: chunk[0] - pd.Timedelta(days=1)]
        model_input = (
            history.interpolate(method="linear", limit_direction="both")
                   .ffill()
                   .bfill()
                   .to_numpy(dtype=float)
        )

        fitted = ARIMA(model_input, order=(2, 1, 2)).fit()
        fcast  = np.asarray(fitted.forecast(steps=len(chunk)))

        for date, val in zip(chunk, fcast):
            predictions[date] = float(np.clip(val, 0, 500))

        if (i // chunk_size) % 3 == 0:
            print(f"    ... processed {min(i+chunk_size, len(test_dates))}"
                  f"/{len(test_dates)} days")

    print(f"  ARIMA blocks fitted: {len(range(0, len(test_dates), chunk_size))}")
    return pd.Series(predictions, dtype=float)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_forecast_comparison(
    train: pd.Series,
    test: pd.Series,
    naive_pred: pd.Series,
    arima_pred: pd.Series,
    metrics: list,
):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    ax = axes[0]
    train_obs = train.dropna()
    train_tail = train_obs[train_obs.index >= train_obs.index.max() - pd.Timedelta(days=180)]
    test_obs = test.dropna()

    ax.plot(train_tail.index, train_tail.values,
            color="gray", linewidth=1, alpha=0.7, label="Training data")
    ax.plot(test_obs.index, test_obs.values,
            color="black", linewidth=1.5, label="Actual (observed test days)")
    ax.plot(naive_pred.dropna().index, naive_pred.dropna().values,
            color="#FF9800", linewidth=1.5,
            linestyle="--", label="Seasonal Naive", alpha=0.9)
    ax.plot(arima_pred.index, arima_pred.values,
            color="#2196F3", linewidth=1.5,
            label="ARIMA (2,1,2)", alpha=0.9)

    ax.axvline(test.index.min(), color="red", linewidth=1,
               linestyle=":", alpha=0.7, label="Train/Test split")
    ax.set_title("Mumbai AQI Forecast - Colaba MPCB (2022-2023 Test Period)",
                 fontweight="bold", pad=12)
    ax.set_ylabel("Daily AQI")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 350)

    ax2 = axes[1]
    models = [m["model"] for m in metrics]
    maes   = [m["MAE"]   for m in metrics]
    rmses  = [m["RMSE"]  for m in metrics]

    x     = np.arange(len(models))
    width = 0.35
    ax2.bar(x - width/2, maes,  width, label="MAE",  color="#2196F3", alpha=0.8)
    ax2.bar(x + width/2, rmses, width, label="RMSE", color="#F44336", alpha=0.8)

    for i, (mae, rmse) in enumerate(zip(maes, rmses)):
        ax2.text(i - width/2, mae  + 1, f"{mae:.1f}",  ha="center", fontsize=10)
        ax2.text(i + width/2, rmse + 1, f"{rmse:.1f}", ha="center", fontsize=10)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Error (AQI points)")
    ax2.set_title("Model Comparison - Lower is Better (observed dates only)",
                  fontweight="bold", pad=12)
    ax2.legend()

    plt.tight_layout()
    path = OUTPUT_DIR / "07_forecast_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 55)
    print(f"  FORECASTING PIPELINE - {FORECAST_STATION}")
    print("=" * 55)

    print("\n[1] Preparing data...")
    raw = prepare_series()

    print("\n[2] Splitting train/test...")
    train, test = train_test_split_ts(raw)

    print("\n[3] Running Seasonal Naive baseline...")
    naive_pred = seasonal_naive_forecast(raw, test)

    print("\n[4] Running ARIMA model...")
    arima_pred = arima_forecast(raw, test)

    # Score only on test days that are observed AND have both predictions
    observed_test = test.dropna().index
    valid_dates = (
        observed_test
        .intersection(naive_pred.dropna().index)
        .intersection(arima_pred.dropna().index)
    )
    excluded = len(test) - len(valid_dates)
    print(f"\n  Test days: {len(test)}")
    print(f"  Scored days (observed + both predictions): {len(valid_dates)}")
    print(f"  Excluded days: {excluded}")

    print("\n[5] Evaluating models on identical observed dates...")
    metrics = []
    metrics.append(evaluate(raw, naive_pred, "Seasonal Naive", valid_dates))
    metrics.append(evaluate(raw, arima_pred, "ARIMA (2,1,2)", valid_dates))

    print("\n[6] Plotting...")
    plot_forecast_comparison(train, test, naive_pred, arima_pred, metrics)

    metrics_df = pd.DataFrame(metrics).assign(station=FORECAST_STATION)
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    print("\n" + "=" * 55)
    print("  FORECASTING COMPLETE")
    print(f"  Station: {FORECAST_STATION}")
    print("  Results in: outputs/forecast_charts/")
    print("=" * 55)