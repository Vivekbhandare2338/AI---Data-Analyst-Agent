import numpy as np
import pandas as pd

from modules import eda_engine


def sample_df():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, 50)
    return pd.DataFrame({"x": x, "y": x * 2 + rng.normal(0, 0.5, 50),
                         "cat": ["A"] * 25 + ["B"] * 25,
                         "when": pd.date_range("2024-01-01", periods=50, freq="D")})


def test_dataset_info_types():
    info = eda_engine.dataset_info(sample_df())
    assert info["rows"] == 50
    assert set(info["numeric_columns"]) == {"x", "y"}
    assert info["categorical_columns"] == ["cat"]
    assert info["date_columns"] == ["when"]


def test_descriptive_stats_known_values():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 100.0]})
    stats = eda_engine.descriptive_stats(df)
    row = stats.iloc[0]
    assert row["mean"] == pytest_close(22.0)
    assert row["median"] == 3.0
    assert row["max"] == 100.0


def pytest_close(v):
    import pytest as _p
    return _p.approx(v)


def test_correlation_detected():
    tops = eda_engine.top_correlations(sample_df(), top_n=1)
    assert tops and abs(tops[0]["correlation"]) > 0.9


def test_iqr_outliers_flag_extreme():
    df = pd.DataFrame({"v": [10.0] * 20 + [1000.0]})
    out = eda_engine.iqr_outliers(df)
    assert out["v"] >= 1
