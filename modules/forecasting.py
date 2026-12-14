"""Predictive analytics: chronological time-series forecasting.

Uses a chronological (never shuffled) train/test split to prevent leakage,
and compares a time-feature regression model against a naive last-value
baseline. Forecasts are estimates, not guarantees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.validators import require_column


def _time_features(dates: pd.Series, origin: pd.Timestamp) -> pd.DataFrame:
    t = (dates - origin).dt.days.astype(float)
    return pd.DataFrame({
        "t": t, "month": dates.dt.month, "dayofweek": dates.dt.dayofweek,
        "day": dates.dt.day,
    })


def forecast(df: pd.DataFrame, date_col: str, target: str, horizon: int = 30,
             model_name: str = "Random Forest", seed: int = 42):
    require_column(df, date_col); require_column(df, target)
    if not (1 <= int(horizon) <= 365):
        raise ValueError("Forecast horizon must be between 1 and 365 periods.")
    data = df[[date_col, target]].copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce", format="mixed")
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna().sort_values(date_col).reset_index(drop=True)
    if len(data) < 24:
        raise ValueError(f"Forecasting needs at least 24 dated observations (got {len(data)}).")
    if data[date_col].nunique() < 12:
        raise ValueError("Forecasting needs a sufficiently varied date range (at least 12 distinct dates).")

    # Infer the dominant step so future dates continue the series' cadence.
    deltas = data[date_col].diff().dropna()
    step = deltas.mode().iloc[0] if len(deltas.mode()) else pd.Timedelta(days=1)
    if pd.isna(step) or step == pd.Timedelta(0):
        step = pd.Timedelta(days=1)

    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    origin = data[date_col].iloc[0]
    Xtr, Xte = _time_features(train[date_col], origin), _time_features(test[date_col], origin)

    if str(model_name).lower().startswith("linear"):
        est = LinearRegression()
    else:
        est = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
    est.fit(Xtr, train[target])
    pred_test = est.predict(Xte)
    naive_pred = np.repeat(train[target].iloc[-1], len(test))
    def _metrics(actual, pred):
        mse = mean_squared_error(actual, pred)
        return {"MAE": float(mean_absolute_error(actual, pred)), "RMSE": float(np.sqrt(mse)),
                "R2": float(r2_score(actual, pred)) if len(actual) > 2 and np.std(actual) > 0 else float("nan")}
    metrics = _metrics(test[target].values, pred_test)
    baseline = _metrics(test[target].values, naive_pred)

    future_dates = pd.date_range(start=data[date_col].iloc[-1] + step, periods=int(horizon), freq=step)
    Xfut = _time_features(pd.Series(future_dates), origin)
    future_pred = est.predict(Xfut)
    future_df = pd.DataFrame({"date": future_dates, "forecast": np.round(future_pred, 4)})
    history = data.rename(columns={date_col: "date", target: "actual"}).copy()
    history["predicted"] = np.round(est.predict(_time_features(history["date"], origin)), 4)
    return {
        "date_col": date_col, "target": target, "model_name": model_name,
        "metrics": metrics, "baseline_metrics": baseline,
        "history": history, "future": future_df, "step": str(step),
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "limitations": "Chronological 80/20 split. Time-feature models capture trend/seasonality "
                       "only from calendar fields; they cannot foresee shocks, promotions or regime changes.",
    }
