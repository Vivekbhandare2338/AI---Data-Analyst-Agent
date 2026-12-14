"""Automated exploratory data analysis engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.data_cleaning import duplicate_report, missing_report
from utils.helpers import classify_columns


def dataset_info(df: pd.DataFrame) -> dict:
    types = classify_columns(df)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4),
        "numeric_columns": types["numeric"],
        "categorical_columns": types["categorical"],
        "date_columns": types["date"],
        "boolean_columns": types["boolean"],
    }


def data_quality(df: pd.DataFrame) -> dict:
    types = classify_columns(df)
    mr = missing_report(df)
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    return {
        "missing": mr,
        "total_missing_cells": int(mr["missing_count"].sum()) if len(mr) else 0,
        "columns_with_missing": int((mr["missing_count"] > 0).sum()) if len(mr) else 0,
        "duplicates": duplicate_report(df),
        "constant_columns": constant,
        "unique_counts": {c: int(df[c].nunique(dropna=True)) for c in df.columns},
        "column_types": types,
    }


def _safe_mode(s: pd.Series):
    m = s.mode(dropna=True)
    return m.iloc[0] if len(m) else np.nan


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/median/mode/std/var/min/max/quartiles/IQR/skew/kurtosis per numeric col."""
    types = classify_columns(df)
    rows = []
    for col in types["numeric"]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        rows.append({
            "column": col, "count": int(s.count()), "mean": float(s.mean()),
            "median": float(s.median()), "mode": _safe_mode(s),
            "std": float(s.std()), "variance": float(s.var()),
            "min": float(s.min()), "max": float(s.max()),
            "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "skewness": float(s.skew()), "kurtosis": float(s.kurtosis()),
        })
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame):
    types = classify_columns(df)
    if len(types["numeric"]) < 2:
        return None
    num = df[types["numeric"]].apply(pd.to_numeric, errors="coerce")
    corr = num.corr(numeric_only=True)
    return corr


def top_correlations(df: pd.DataFrame, top_n: int = 5) -> list:
    corr = correlation_matrix(df)
    if corr is None:
        return []
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if pd.notna(v):
                pairs.append({"a": cols[i], "b": cols[j], "correlation": round(float(v), 4)})
    return sorted(pairs, key=lambda d: abs(d["correlation"]), reverse=True)[:top_n]


def iqr_outliers(df: pd.DataFrame) -> dict:
    """{column: count of values outside [Q1-1.5IQR, Q3+1.5IQR]} for numeric cols."""
    types = classify_columns(df)
    out = {}
    for col in types["numeric"]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            # Zero spread: anything different from the quartile value is outlying.
            out[col] = int((s != q1).sum())
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        out[col] = int(((s < lo) | (s > hi)).sum())
    return out


def eda_summary(df: pd.DataFrame) -> dict:
    """Bundle everything the UI / reports need in one call."""
    return {
        "info": dataset_info(df),
        "quality": data_quality(df),
        "stats": descriptive_stats(df),
        "correlation": correlation_matrix(df),
        "top_correlations": top_correlations(df),
        "iqr_outliers": iqr_outliers(df),
    }
