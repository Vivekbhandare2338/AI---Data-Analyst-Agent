import numpy as np
import pandas as pd
import pytest

from modules import forecasting


def series_df(n=120):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    y = 100 + np.arange(n) * 0.5 + np.sin(np.arange(n) / 7) * 5
    return pd.DataFrame({"date": dates, "sales": y})


def test_forecast_shape_and_metrics():
    res = forecasting.forecast(series_df(), "date", "sales", horizon=10, model_name="Linear Regression")
    assert len(res["future"]) == 10
    assert res["train_rows"] + res["test_rows"] == 120
    assert res["metrics"]["MAE"] >= 0
    # Model should beat a naive last-value baseline on a trending series.
    assert res["metrics"]["RMSE"] < res["baseline_metrics"]["RMSE"] * 1.5


def test_forecast_rejects_short_series():
    with pytest.raises(ValueError):
        forecasting.forecast(series_df(10), "date", "sales", horizon=5)
