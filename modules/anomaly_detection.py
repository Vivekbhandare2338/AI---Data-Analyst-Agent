"""Anomaly detection with Isolation Forest.

Statistical anomalies are *suspicious* records for review — they are not
confirmed fraud or errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from utils.helpers import classify_columns
from utils.validators import require_column


def suitable_numeric_features(df: pd.DataFrame) -> list:
    types = classify_columns(df)
    out = []
    for c in types["numeric"]:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() >= 10 and s.nunique(dropna=True) > 1:
            out.append(c)
    return out


def _explain_row(row: pd.Series, stats: dict) -> str:
    parts = []
    for col, (mean, std) in stats.items():
        if std and pd.notna(row.get(col)):
            z = abs((float(row[col]) - mean) / std)
            if z >= 2.0:
                parts.append(f"{col} is {z:.1f}σ from its mean ({row[col]})")
    if not parts:
        parts.append("unusual feature combination (multivariate outlier)")
    return "; ".join(parts[:3])


def detect_anomalies(df: pd.DataFrame, features=None, contamination: float = 0.05, seed: int = 42):
    if not (0.0 < contamination <= 0.5):
        raise ValueError("Contamination must be between 0 and 0.5 (expected fraction of anomalies).")
    if features is None:
        features = suitable_numeric_features(df)
    features = [f for f in features if f in df.columns]
    if not features:
        raise ValueError("No suitable numeric features were found for anomaly detection.")
    for f in features:
        require_column(df, f)
    if len(df) < 20:
        raise ValueError(f"Anomaly detection needs at least 20 rows (got {len(df)}).")
    X = df[features].apply(pd.to_numeric, errors="coerce")
    imputed = SimpleImputer(strategy="median").fit_transform(X)
    scaler = StandardScaler().fit(imputed)
    Xs = scaler.transform(imputed)
    model = IsolationForest(n_estimators=200, contamination=float(contamination), random_state=seed)
    model.fit(Xs)
    scores = model.decision_function(Xs)  # lower = more anomalous
    preds = model.predict(Xs)  # -1 anomaly, 1 normal
    out = df.copy()
    out["anomaly_score"] = np.round(scores, 4)
    out["is_anomaly"] = preds == -1
    stats = {c: (float(np.nanmean(imputed[:, i])), float(np.nanstd(imputed[:, i])))
             for i, c in enumerate(features)}
    explanations = {}
    for idx in out.index[out["is_anomaly"]]:
        explanations[idx] = _explain_row(out.loc[idx], stats)
    summary = {
        "total": int(len(df)), "anomalies": int(out["is_anomaly"].sum()),
        "anomaly_pct": round(100.0 * float(out["is_anomaly"].mean()), 2) if len(df) else 0.0,
        "features": features, "contamination": float(contamination),
        "explanations": explanations,
    }
    return out, summary
