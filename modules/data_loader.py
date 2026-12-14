"""Dataset loading: CSV / Excel with encoding fallback and sheet selection.

The loader never mutates user files; it returns in-memory DataFrames.
``load_dataset_bytes`` returns the *original* parsed frame, and
``infer_and_convert`` (utils.helpers) produces a typed working copy.
"""
from __future__ import annotations

import io

import pandas as pd

from utils.helpers import infer_and_convert, make_unique_columns
from utils.validators import get_extension, validate_dataframe, validate_upload

_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1", "cp1252")


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = make_unique_columns(list(df.columns))
    ok, errors = validate_dataframe(df)
    if not ok:
        raise ValueError(" ".join(errors) if errors else "Could not parse the uploaded file.")
    return df


def load_csv_bytes(data: bytes, filename: str = "data.csv") -> pd.DataFrame:
    if not data:
        raise ValueError("The uploaded CSV file is empty.")
    last_err = None
    for enc in _ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc, low_memory=False)
            if df.shape[1] == 0:
                raise ValueError("No columns were found in the CSV file.")
            return _finalize(df)
        except Exception as exc:  # try next encoding
            last_err = exc
            continue
    raise ValueError(f"Could not read the CSV file (tried {', '.join(_ENCODINGS)}). Last error: {last_err}")


def get_excel_sheets(data: bytes, filename: str = "data.xlsx") -> list:
    ext = get_extension(filename)
    engine = "xlrd" if ext == "xls" else "openpyxl"
    xls = pd.ExcelFile(io.BytesIO(data), engine=engine)
    return list(xls.sheet_names)


def load_excel_bytes(data: bytes, filename: str = "data.xlsx", sheet_name=None) -> pd.DataFrame:
    if not data:
        raise ValueError("The uploaded Excel file is empty.")
    ext = get_extension(filename)
    engine = "xlrd" if ext == "xls" else "openpyxl"
    if sheet_name is None:
        df = pd.read_excel(io.BytesIO(data), engine=engine)
    else:
        df = pd.read_excel(io.BytesIO(data), engine=engine, sheet_name=sheet_name)
    return _finalize(df)


def load_dataset_bytes(data: bytes, filename: str, sheet_name=None, max_mb: int = 50) -> pd.DataFrame:
    """Validate + load a CSV/XLSX/XLS upload. Returns the original parsed frame."""
    ok, err = validate_upload(filename, len(data), ("csv", "xlsx", "xls"), max_mb=max_mb)
    if not ok:
        raise ValueError(err)
    ext = get_extension(filename)
    if ext == "csv":
        return load_csv_bytes(data, filename)
    return load_excel_bytes(data, filename, sheet_name=sheet_name)


def load_typed(data: bytes, filename: str, sheet_name=None, max_mb: int = 50) -> pd.DataFrame:
    """Load and return a type-inferred working copy (dates/numerics converted)."""
    return infer_and_convert(load_dataset_bytes(data, filename, sheet_name=sheet_name, max_mb=max_mb))


def load_sample(path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return infer_and_convert(_finalize(df))
