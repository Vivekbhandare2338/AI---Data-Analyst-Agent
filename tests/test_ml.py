import numpy as np
import pandas as pd
import pytest

from modules import ml_engine


def regression_df(n=200):
    rng = np.random.default_rng(1)
    x1 = rng.normal(0, 1, n); x2 = rng.normal(5, 2, n)
    y = 3 * x1 + 0.5 * x2 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y, "group": rng.choice(["A", "B"], n)})


def classification_df(n=200):
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, n)
    y = np.where(x + rng.normal(0, 0.4, n) > 0, "pos", "neg")
    return pd.DataFrame({"x": x, "y": y})


def test_task_detection():
    assert ml_engine.classify_task(regression_df(), "y") == "regression"
    assert ml_engine.classify_task(classification_df(), "y") == "classification"


def test_regression_training_metrics():
    res = ml_engine.train_regression(regression_df(), "y", ["x1", "x2"], "Linear Regression")
    assert res["metrics"]["R2"] > 0.8
    assert res["metrics"]["MAE"] < 2.0
    assert res["train_rows"] + res["test_rows"] == 200


def test_classification_training_metrics():
    res = ml_engine.train_classification(classification_df(), "y", ["x"], "Logistic Regression")
    assert res["metrics"]["Accuracy"] > 0.75
    assert res["confusion_matrix"].shape == (2, 2)


def test_compare_models_returns_all():
    comp = ml_engine.compare_models(regression_df(), "y", ["x1", "x2"], n_estimators=20)
    assert len(comp["results"]) >= 2
    assert comp["best_model"] in list(comp["results"]["model"])
    assert comp["task"] == "regression"


def test_unsuitable_training_rejected():
    with pytest.raises(ValueError):
        ml_engine.train_regression(pd.DataFrame({"y": [1.0, 2.0]}), "y", [], "Linear Regression")
    with pytest.raises(ValueError):
        ml_engine.classify_task(regression_df(), "nope")
