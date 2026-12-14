"""Shared helpers: column typing, unique names, number formatting."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def make_unique_columns(columns) -> list:
    """Rename duplicate/empty column names deterministically.

    Empty names become ``column_i``; duplicates get a ``.1``, ``.2`` suffix
    (first occurrence keeps the original name).
    """
    seen: dict = {}
    out = []
    for i, col in enumerate(columns):
        name = str(col).strip() if col is not None and str(col).strip() != "" else f"column_{i+1}"
        if name in seen:
            seen[name] += 1
            out.append(f"{name}.{seen[name]}")
        else:
            seen[name] = 0
            out.append(name)
    return out


def _looks_like_datetime(series: pd.Series) -> bool:
    """True if most non-null values parse as dates."""
    if len(series) == 0:
        return False
    sample = series.dropna().astype(str).head(50)
    if len(sample) == 0:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=False)
    return parsed.notna().mean() >= 0.8


def classify_columns(df: pd.DataFrame) -> dict:
    """Classify columns into numeric / categorical / date / boolean.

    Returns {"numeric": [...], "categorical": [...], "date": [...], "boolean": [...]}.
    Detection is schema-driven (no assumed column names).
    """
    numeric, categorical, dates, boolean = [], [], [], []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            boolean.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            dates.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        elif pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.StringDtype):
            # Try numeric coercion first (CSV often loads numbers as object).
            coerced = pd.to_numeric(s, errors="coerce")
            if coerced.notna().mean() >= 0.9 and s.notna().sum() > 0:
                numeric.append(col)
            elif _looks_like_datetime(s):
                dates.append(col)
            else:
                categorical.append(col)
        else:
            categorical.append(col)
    return {"numeric": numeric, "categorical": categorical, "date": dates, "boolean": boolean}


def infer_and_convert(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with date-like columns converted to datetime and
    object columns that are >=90% numeric converted to numeric."""
    out = df.copy()
    types = classify_columns(out)
    for col in types["date"]:
        out[col] = pd.to_datetime(out[col], errors="coerce", format="mixed")
    for col in types["numeric"]:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def format_number(value, decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(v) >= 1000:
        return f"{v:,.{decimals}f}"
    return f"{v:,.{decimals}f}"


def safe_float(value, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_name(text: str) -> str:
    """Lowercase, strip non-alphanumerics — used for fuzzy column matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()
