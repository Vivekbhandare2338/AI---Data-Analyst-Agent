"""Dynamic dashboard generation: schema-driven KPI + chart suggestions.

Nothing here assumes a particular dataset. KPIs are only produced when the
underlying column actually exists; otherwise the reason is reported.
"""
from __future__ import annotations

import pandas as pd

from utils.helpers import classify_columns

REVENUE_HINTS = ("revenue", "sales amount", "total sales", "amount", "income", " turnover")
PROFIT_HINTS = ("profit", "margin amount", "net income")
ORDER_HINTS = ("order id", "order number", "order")
SALARY_HINTS = ("salary", "pay", "wage", "compensation")
SCORE_HINTS = ("score", "marks", "grade", "percentage")


def _find(df: pd.DataFrame, hints, prefer_numeric=True):
    types = classify_columns(df)
    pool = types["numeric"] if prefer_numeric else list(df.columns)
    lowered = {c.lower(): c for c in pool}
    for hint in hints:
        for low, orig in lowered.items():
            if hint.strip() in low:
                return orig
    return None


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def detect_kpis(df: pd.DataFrame) -> list:
    """Return [{label, value, format, source_column, note}]. Only real columns."""
    types = classify_columns(df)
    kpis = [{"label": "Total Records", "value": int(len(df)), "format": "int",
             "source_column": None, "note": "Rows in the dataset."}]
    kpis.append({"label": "Total Columns", "value": int(df.shape[1]), "format": "int",
                 "source_column": None, "note": "Fields per record."})

    revenue = _find(df, REVENUE_HINTS)
    if revenue and revenue not in ("Quantity",):
        kpis.append({"label": f"Total {revenue.title()}", "value": float(_num(df, revenue).sum()),
                     "format": "currency", "source_column": revenue, "note": f"Sum of '{revenue}'."})
        kpis.append({"label": f"Average {revenue.title()}", "value": float(_num(df, revenue).mean()),
                     "format": "currency", "source_column": revenue, "note": f"Mean of '{revenue}'."})
    profit = _find(df, PROFIT_HINTS)
    if profit and profit != revenue:
        kpis.append({"label": f"Total {profit.title()}", "value": float(_num(df, profit).sum()),
                     "format": "currency", "source_column": profit, "note": f"Sum of '{profit}'."})
    salary = _find(df, SALARY_HINTS)
    if salary and salary != revenue:
        kpis.append({"label": f"Average {salary.title()}", "value": float(_num(df, salary).mean()),
                     "format": "currency", "source_column": salary, "note": f"Mean of '{salary}'."})
        kpis.append({"label": f"Total {salary.title()} (Payroll)", "value": float(_num(df, salary).sum()),
                     "format": "currency", "source_column": salary, "note": f"Sum of '{salary}'."})
    score = _find(df, SCORE_HINTS)
    if score and score not in (revenue, profit, salary):
        kpis.append({"label": f"Average {score.title()}", "value": float(_num(df, score).mean()),
                     "format": "number", "source_column": score, "note": f"Mean of '{score}'."})

    order_col = _find(df, ORDER_HINTS, prefer_numeric=False)
    # An ID-like column: many unique values, name contains id/order.
    id_like = [c for c in df.columns if ("id" in c.lower() or "order" in c.lower())]
    if id_like:
        c = id_like[0]
        kpis.append({"label": f"Unique {c} Values", "value": int(df[c].nunique(dropna=True)),
                     "format": "int", "source_column": c, "note": f"Distinct values of '{c}'."})
        if revenue and _num(df, revenue).sum():
            kpis.append({"label": "Average Value per Record (proxy AOV)",
                         "value": float(_num(df, revenue).sum() / max(df[c].nunique(dropna=True), 1)),
                         "format": "currency", "source_column": revenue,
                         "note": f"Total '{revenue}' divided by unique '{c}' count."})

    # Generic fallback KPIs: top numeric columns by spread (only if not already covered).
    covered = {k["source_column"] for k in kpis if k["source_column"]}
    candidates = [c for c in types["numeric"] if c not in covered]
    ranked = []
    for c in candidates:
        s = _num(df, c).dropna()
        if len(s) and s.std() > 0:
            ranked.append((float(s.std() / (abs(s.mean()) + 1e-9)), c))
    for _, c in sorted(ranked, reverse=True)[:2]:
        kpis.append({"label": f"Avg {c}", "value": float(_num(df, c).mean()), "format": "number",
                     "source_column": c, "note": f"Mean of '{c}'."})
    # De-duplicate by label, cap at 8.
    seen, out = set(), []
    for k in kpis:
        if k["label"] not in seen:
            seen.add(k["label"]); out.append(k)
    return out[:8]


def unavailable_metrics(df: pd.DataFrame) -> list:
    """Explain why common business metrics cannot be calculated."""
    missing = []
    if not _find(df, REVENUE_HINTS):
        missing.append("Revenue — no revenue/sales/amount-like numeric column was detected.")
    if not _find(df, PROFIT_HINTS):
        missing.append("Profit — no profit-like numeric column was detected.")
    types = classify_columns(df)
    if not types["date"]:
        missing.append("Time trends — no date-like column was detected, so monthly/weekly trends cannot be built.")
    if not types["categorical"] and not types["boolean"]:
        missing.append("Segment breakdowns — no categorical column was detected.")
    return missing


def suggest_charts(df: pd.DataFrame) -> list:
    """Chart specs only where the schema supports them."""
    types = classify_columns(df)
    numeric, cats, dates = types["numeric"], types["categorical"], types["date"]
    specs = []
    money = _find(df, REVENUE_HINTS) or (numeric[0] if numeric else None)

    if dates and money:
        specs.append({"title": f"{money} over time", "type": "line", "x": dates[0], "y": money, "agg": "sum"})
    for cat in cats[:2]:
        if money:
            specs.append({"title": f"{money} by {cat}", "type": "bar", "x": cat, "y": money, "agg": "sum", "limit": 15})
        specs.append({"title": f"Record count by {cat}", "type": "bar", "x": cat, "y": None, "agg": "count", "limit": 15})
    if cats and money:
        specs.append({"title": f"Share of {money} by {cats[0]}", "type": "donut", "x": cats[0], "y": money, "agg": "sum"})
    if len(numeric) >= 2:
        specs.append({"title": f"{numeric[1]} vs {numeric[0]}", "type": "scatter", "x": numeric[0], "y": numeric[1]})
    if numeric:
        specs.append({"title": f"Distribution of {numeric[0]}", "type": "histogram", "x": numeric[0], "y": None})
        specs.append({"title": f"{numeric[0]} distribution (box)", "type": "box", "x": None, "y": numeric[0]})
    if len(cats) >= 2:
        specs.append({"title": f"{cats[0]} × {cats[1]} counts", "type": "heatmap", "x": cats[0], "y": cats[1], "agg": "count"})
    return specs[:8]


def aggregate(df: pd.DataFrame, x: str, y: str = None, agg: str = "sum", groupby: str = None,
              sort_desc: bool = True, limit: int = 20) -> pd.DataFrame:
    """Grouped aggregation used by the custom dashboard (real computed data)."""
    data = df.copy()
    if agg == "count" or y is None:
        keys = [x] + ([groupby] if groupby and groupby != x else [])
        grouped = data.groupby(keys, dropna=True).size().reset_index(name="count")
        value_col = "count"
    else:
        data[y] = pd.to_numeric(data[y], errors="coerce")
        keys = [x] + ([groupby] if groupby and groupby != x else [])
        grouped = data.groupby(keys, dropna=True)[y].agg(agg).reset_index()
        value_col = y
    grouped = grouped.sort_values(value_col, ascending=not sort_desc)
    return grouped.head(int(limit)).reset_index(drop=True)
