"""Input validation for uploads and analytical requests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def get_extension(filename: str) -> str:
    return Path(str(filename)).suffix.lower().lstrip(".")


def validate_upload(filename: str, size_bytes: int, allowed: tuple, max_mb: int = 50):
    """Return (is_ok, error_message_or_None)."""
    ext = get_extension(filename)
    if not ext:
        return False, "The file has no extension. Please upload a supported file."
    if ext not in allowed:
        return False, f"Unsupported file type '.{ext}'. Allowed: {', '.join(allowed)}."
    if size_bytes == 0:
        return False, "The uploaded file is empty (0 bytes)."
    if size_bytes > max_mb * 1024 * 1024:
        return False, f"File is too large ({size_bytes / 1024 / 1024:.1f} MB). Limit is {max_mb} MB."
    return True, None


def validate_dataframe(df: pd.DataFrame):
    """Return (is_ok, list_of_errors)."""
    errors = []
    if df is None:
        return False, ["No dataframe was provided."]
    if df.shape[0] == 0:
        errors.append("The dataset has 0 rows.")
    if df.shape[1] == 0:
        errors.append("The dataset has 0 columns.")
    if df.shape[0] > 0 and df.shape[1] > 0 and df.iloc[:, 0].isna().all() and list(df.columns) == ["column_1"]:
        errors.append("The file could not be parsed into a table.")
    return len(errors) == 0, errors


def require_column(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise ValueError(f"Column '{column}' was not found in the dataset. Available: {list(df.columns)}")


def require_numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    require_column(df, column)
    s = pd.to_numeric(df[column], errors="coerce")
    if s.notna().sum() == 0:
        raise ValueError(f"Column '{column}' has no numeric values and cannot be used for this calculation.")
    return s
