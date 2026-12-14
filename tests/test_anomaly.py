import numpy as np
import pandas as pd
import pytest

from modules import anomaly_detection


def df_with_outliers():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(0, 1, 100), "b": rng.normal(10, 2, 100)})
    df.loc[0, ["a", "b"]] = [50, 500]
    df.loc[1, ["a", "b"]] = [-45, -400]
    return df


def test_detects_planted_outliers():
    out, summary = anomaly_detection.detect_anomalies(df_with_outliers(), ["a", "b"], contamination=0.05)
    assert summary["anomalies"] >= 2
    assert out.loc[0, "is_anomaly"] or out.loc[1, "is_anomaly"]
    assert 0 in summary["explanations"] or 1 in summary["explanations"]


def test_contamination_validation():
    with pytest.raises(ValueError):
        anomaly_detection.detect_anomalies(df_with_outliers(), ["a"], contamination=1.5)


def test_too_few_rows_rejected():
    with pytest.raises(ValueError):
        anomaly_detection.detect_anomalies(pd.DataFrame({"a": [1.0, 2.0]}), ["a"])
