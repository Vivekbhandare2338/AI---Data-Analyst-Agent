"""Machine learning engine: regression + classification with leak-safe pipelines.

Preprocessing (imputation, one-hot encoding, scaling where needed) is fitted
inside a sklearn Pipeline on the training split only, so test data never
leaks into preprocessing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.multiclass import type_of_target

from utils.helpers import classify_columns


def _split_features(df: pd.DataFrame, features: list):
    types = classify_columns(df)
    num = [c for c in features if c in types["numeric"]]
    cat = [c for c in features if c not in types["numeric"]]
    return num, cat


def build_preprocessor(df: pd.DataFrame, features: list, scale_for_linear: bool):
    num, cat = _split_features(df, features)
    steps = []
    if num:
        num_pipe = [("imputer", SimpleImputer(strategy="median"))]
        if scale_for_linear:
            num_pipe.append(("scaler", StandardScaler()))
        steps.append(("num", Pipeline(num_pipe), num))
    if cat:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        steps.append(("cat", cat_pipe, cat))
    if not steps:
        raise ValueError("No usable feature columns were selected.")
    return ColumnTransformer(steps)


def classify_task(df: pd.DataFrame, target: str) -> str:
    """'regression' or 'classification' based on the target's nature."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    s = df[target].dropna()
    if len(s) == 0:
        raise ValueError(f"Target column '{target}' has no non-null values.")
    nunique = s.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(s) or pd.to_numeric(s, errors="coerce").notna().mean() >= 0.9
    if is_numeric and nunique > 20:
        return "regression"
    if is_numeric and nunique > 10 and type_of_target(s) not in ("binary",):
        # Many-valued numeric with <=20 uniques is treated as classification only
        # when it looks categorical; otherwise regression if continuous spread.
        return "regression" if nunique > 10 else "classification"
    return "classification"


def _prepare(df, target, features, test_size=0.2, seed=42):
    cols = list(dict.fromkeys(list(features) + [target]))
    data = df[cols].copy()
    data = data.dropna(subset=[target])
    if len(data) < 20:
        raise ValueError(f"Not enough usable rows ({len(data)}) to train reliably. At least 20 are required.")
    X, y = data[features], data[target]
    stratify = None
    if classify_task(data, target) == "classification" and y.nunique() >= 2:
        counts = y.value_counts()
        if counts.min() >= 2:
            stratify = y
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)


def _feature_importances(model, preprocessor, features):
    try:
        names = preprocessor.get_feature_names_out()
        est = model.named_steps["model"]
        if hasattr(est, "feature_importances_"):
            imp = est.feature_importances_
            return pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False).head(15)
    except Exception:
        pass
    return pd.DataFrame(columns=["feature", "importance"])


def train_regression(df, target, features, model_name="Random Forest", n_estimators=200, seed=42):
    features = [f for f in features if f != target]
    if not features:
        raise ValueError("Select at least one feature column (different from the target).")
    X_train, X_test, y_train, y_test = _prepare(df, target, features, seed=seed)
    y_test_num = pd.to_numeric(y_test, errors="coerce")
    if y_test_num.isna().any():
        raise ValueError(f"Target '{target}' must be numeric for regression.")
    scale = model_name.lower().startswith("linear")
    pre = build_preprocessor(df, features, scale_for_linear=scale)
    if model_name == "Linear Regression":
        est = LinearRegression()
    elif model_name == "XGBoost":
        try:
            from xgboost import XGBRegressor
            est = XGBRegressor(n_estimators=min(n_estimators, 300), random_state=seed, n_jobs=-1)
        except Exception as exc:
            raise ValueError(f"XGBoost is not available in this environment ({exc}). Choose another model.") from exc
    else:
        est = RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    model = Pipeline([("preprocessor", pre), ("model", est)])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test_num, pred)
    metrics = {
        "MAE": float(mean_absolute_error(y_test_num, pred)),
        "MSE": float(mse), "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_test_num, pred)),
    }
    sample = pd.DataFrame({"actual": y_test_num.values, "predicted": np.round(pred, 4)}).head(50)
    return {"task": "regression", "model_name": model_name, "target": target, "features": features,
            "metrics": metrics, "predictions_sample": sample,
            "feature_importance": _feature_importances(model, pre, features),
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "model": model}


def train_classification(df, target, features, model_name="Random Forest", n_estimators=200, seed=42):
    features = [f for f in features if f != target]
    if not features:
        raise ValueError("Select at least one feature column (different from the target).")
    if df[target].dropna().nunique() < 2:
        raise ValueError(f"Target '{target}' needs at least 2 classes to train a classifier.")
    X_train, X_test, y_train, y_test = _prepare(df, target, features, seed=seed)
    pre = build_preprocessor(df, features, scale_for_linear=model_name.lower().startswith("logistic"))
    if model_name == "Logistic Regression":
        est = LogisticRegression(max_iter=1000)
    elif model_name == "XGBoost":
        try:
            from xgboost import XGBClassifier
            est = XGBClassifier(n_estimators=min(n_estimators, 300), random_state=seed, n_jobs=-1, eval_metric="logloss")
        except Exception as exc:
            raise ValueError(f"XGBoost is not available in this environment ({exc}). Choose another model.") from exc
    else:
        est = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    model = Pipeline([("preprocessor", pre), ("model", est)])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "Accuracy": float(accuracy_score(y_test, pred)),
        "Precision (macro)": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "Recall (macro)": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "F1 (macro)": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }
    labels = sorted(pd.unique(y_test).astype(str))
    cm = confusion_matrix(y_test.astype(str), np.asarray(pred).astype(str), labels=labels)
    sample = pd.DataFrame({"actual": y_test.values, "predicted": pred}).head(50)
    return {"task": "classification", "model_name": model_name, "target": target, "features": features,
            "metrics": metrics, "confusion_matrix": cm, "cm_labels": labels,
            "predictions_sample": sample,
            "feature_importance": _feature_importances(model, pre, features),
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "model": model}


def cross_validate(df, target, features, model_name="Random Forest", n_estimators=100, seed=42):
    task = classify_task(df, target)
    features = [f for f in features if f != target]
    data = df[list(dict.fromkeys(features + [target]))].dropna(subset=[target])
    if len(data) < 25:
        raise ValueError("Cross-validation needs at least 25 usable rows.")
    X, y = data[features], data[target]
    scale = model_name.lower().startswith(("linear", "logistic"))
    pre = build_preprocessor(data, features, scale_for_linear=scale)
    if task == "regression":
        est = LinearRegression() if scale else RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
        scoring = "r2"; cv = KFold(5, shuffle=True, random_state=seed)
    else:
        if y.nunique() < 2:
            raise ValueError("Target needs at least 2 classes.")
        est = LogisticRegression(max_iter=1000) if scale else RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
        scoring = "accuracy"; cv = KFold(5, shuffle=True, random_state=seed)
    pipe = Pipeline([("preprocessor", pre), ("model", est)])
    scores = cross_val_score(pipe, X, y, cv=cv, scoring=scoring)
    return {"task": task, "scoring": scoring, "mean_score": float(scores.mean()),
            "std_score": float(scores.std()), "fold_scores": [round(float(s), 4) for s in scores]}


def compare_models(df, target, features, n_estimators=200):
    task = classify_task(df, target)
    names = (["Linear Regression", "Random Forest", "XGBoost"] if task == "regression"
             else ["Logistic Regression", "Random Forest", "XGBoost"])
    results, errors = [], []
    for name in names:
        try:
            fn = train_regression if task == "regression" else train_classification
            r = fn(df, target, features, model_name=name, n_estimators=n_estimators)
            row = {"model": name, **r["metrics"]}
            results.append(row)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if not results:
        raise ValueError("No model could be trained. " + " ".join(errors))
    key = "R2" if task == "regression" else "F1 (macro)"
    best = max(results, key=lambda d: d.get(key, -1e18))["model"]
    return {"task": task, "results": pd.DataFrame(results), "best_model": best, "errors": errors}
