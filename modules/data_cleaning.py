"""Data cleaning operations. All functions return new frames; the original
uploaded dataframe held by the app is never mutated implicitly."""
from __future__ import annotations

import pandas as pd

from utils.helpers import classify_columns
from utils.validators import require_column


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        rows.append({
            "column": col,
            "missing_count": miss,
            "missing_pct": round(100.0 * miss / n, 2) if n else 0.0,
            "dtype": str(df[col].dtype),
        })
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)


def duplicate_report(df: pd.DataFrame) -> dict:
    dup_mask = df.duplicated(keep=False)
    return {
        "duplicate_rows": int(df.duplicated().sum()),
        "rows_in_duplicate_groups": int(dup_mask.sum()),
        "duplicate_pct": round(100.0 * df.duplicated().mean(), 2) if len(df) else 0.0,
    }


def drop_duplicates(df: pd.DataFrame, subset=None) -> pd.DataFrame:
    if subset:
        for c in subset:
            require_column(df, c)
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def handle_missing(df: pd.DataFrame, strategies: dict) -> pd.DataFrame:
    """strategies: {column: 'mean'|'median'|'mode'|'constant:<value>'|'drop_rows'|'leave'}"""
    out = df.copy()
    drop_idx = set()
    for col, strat in strategies.items():
        require_column(out, col)
        if strat in (None, "leave"):
            continue
        if strat == "drop_rows":
            drop_idx.update(out.index[out[col].isna()].tolist())
        elif strat == "mean":
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].fillna(out[col].mean())
        elif strat == "median":
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].fillna(out[col].median())
        elif strat == "mode":
            modes = out[col].mode(dropna=True)
            fill = modes.iloc[0] if len(modes) else ""
            out[col] = out[col].fillna(fill)
        elif str(strat).startswith("constant:"):
            out[col] = out[col].fillna(str(strat).split(":", 1)[1])
        else:
            raise ValueError(f"Unknown missing-value strategy '{strat}' for column '{col}'.")
    if drop_idx:
        out = out.drop(index=list(drop_idx))
    return out.reset_index(drop=True)


def rename_column(df: pd.DataFrame, old: str, new: str) -> pd.DataFrame:
    require_column(df, old)
    new = str(new).strip()
    if not new:
        raise ValueError("New column name cannot be empty.")
    if new in df.columns and new != old:
        raise ValueError(f"A column named '{new}' already exists.")
    return df.rename(columns={old: new})


def filter_dataframe(df: pd.DataFrame, column: str, operator: str, value) -> pd.DataFrame:
    require_column(df, column)
    s = df[column]
    numeric_val = pd.to_numeric(s, errors="coerce")
    use_numeric = pd.api.types.is_numeric_dtype(s) or numeric_val.notna().mean() >= 0.8
    lhs = numeric_val if use_numeric else s.astype(str)
    rhs = float(value) if use_numeric else str(value)
    ops = {
        "==": lhs == rhs, "=": lhs == rhs, "!=": lhs != rhs,
        ">": lhs > rhs, ">=": lhs >= rhs, "<": lhs < rhs, "<=": lhs <= rhs,
        "contains": s.astype(str).str.contains(str(value), case=False, na=False),
    }
    if operator not in ops:
        raise ValueError(f"Unsupported operator '{operator}'. Use one of: {', '.join(ops)}")
    return df.loc[ops[operator]].reset_index(drop=True)


def drop_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    require_column(df, column)
    return df.drop(columns=[column])


def numeric_columns(df: pd.DataFrame) -> list:
    return classify_columns(df)["numeric"]
