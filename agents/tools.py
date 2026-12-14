"""Controlled analytical tools for the AI agent.

Every number the agent reports comes from these functions executing real
pandas/scikit-learn operations. No eval()/exec() of LLM-generated code
exists anywhere in this project. Tool inputs are validated with Pydantic.
"""
from __future__ import annotations

import re

import pandas as pd
from pydantic import BaseModel, Field

from modules import eda_engine
from modules.dashboard_generator import aggregate as dash_aggregate
from utils.helpers import classify_columns, format_number, normalize_name

_SYNONYMS = {
    "revenue": ["revenue", "sales", "amount", "turnover", "income", "earning"],
    "salary": ["salary", "salaries", "pay", "wage", "compensation"],
    "profit": ["profit", "profits", "margin"],
    "score": ["score", "scores", "marks", "grade", "result"],
    "price": ["price", "cost", "rate"],
    "quantity": ["quantity", "units", "qty", "count of items"],
    "date": ["date", "time", "month", "day", "year"],
    "category": ["category", "categories", "segment"],
    "department": ["department", "dept"],
    "region": ["region", "area", "territory", "location"],
    "product": ["product", "item"],
    "customer": ["customer", "client"],
    "employee": ["employee", "staff"],
    "student": ["student"],
}


# --------------------------------------------------------------------------
# Pydantic tool schemas
# --------------------------------------------------------------------------
class DatasetSummaryInput(BaseModel):
    focus: str = Field(default="overview", description="overview | quality | insights")


class ColumnInformationInput(BaseModel):
    column: str | None = Field(default=None, description="Optional specific column")


class StatisticalAnalysisInput(BaseModel):
    column: str
    statistic: str = Field(default="mean", description="mean|median|sum|min|max|std|count")


class AggregationInput(BaseModel):
    value_column: str | None = None
    agg: str = Field(default="sum", description="sum|mean|count|median|min|max")
    groupby_column: str | None = None
    top_n: int = Field(default=5, ge=1, le=100)
    date_trend: bool = False


class FilteringInput(BaseModel):
    column: str
    operator: str = "=="
    value: str


class CorrelationInput(BaseModel):
    column_a: str
    column_b: str


class VisualizationInput(BaseModel):
    chart_type: str = "bar"
    x_column: str | None = None
    y_column: str | None = None
    agg: str = "sum"


class AnomalyDetectionInput(BaseModel):
    contamination: float = Field(default=0.05, gt=0.0, le=0.5)
    features: list | None = None


class ForecastingInput(BaseModel):
    date_column: str | None = None
    target_column: str | None = None
    horizon: int = Field(default=12, ge=1, le=365)


def _num(df, col) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _result(tool, summary, data=None, chart_spec=None, chart_data=None, success=True, error=None):
    return {"success": success, "tool": tool, "summary": summary, "data": data,
            "chart_spec": chart_spec, "chart_data": chart_data, "error": error}


# --------------------------------------------------------------------------
# Tools (each takes a validated Pydantic input + the dataframe)
# --------------------------------------------------------------------------
def dataset_summary_tool(inp: DatasetSummaryInput, df: pd.DataFrame) -> dict:
    info = eda_engine.dataset_info(df)
    types = info
    if inp.focus == "quality":
        q = eda_engine.data_quality(df)
        mr = q["missing"]
        worst = mr[mr["missing_count"] > 0].head(5) if len(mr) else mr
        lines = [f"Total missing cells: {q['total_missing_cells']} across {q['columns_with_missing']} column(s).",
                 f"Duplicate rows: {q['duplicates']['duplicate_rows']}.",
                 f"Constant columns: {q['constant_columns'] or 'none'}."]
        if len(worst):
            lines.append("Columns with most missing values: " +
                         ", ".join(f"{r.column} ({r.missing_pct}%)" for r in worst.itertuples()))
        outliers = eda_engine.iqr_outliers(df)
        flagged = {k: v for k, v in outliers.items() if v}
        if flagged:
            lines.append("Potential IQR outliers: " + ", ".join(f"{k} ({v} values)" for k, v in flagged.items()) + ".")
        return _result("dataset_summary_tool", " ".join(lines), data=mr)
    stats = eda_engine.descriptive_stats(df)
    lines = [f"The dataset has {info['rows']} records and {info['columns']} columns "
             f"({len(types['numeric_columns'])} numeric, {len(types['categorical_columns'])} categorical, "
             f"{len(types['date_columns'])} date)."]
    if len(stats):
        top = stats.sort_values("std", ascending=False).head(3)
        lines.append("Most variable numeric columns: " +
                     ", ".join(f"{r.column} (mean {format_number(r.mean)}, std {format_number(r.std)})" for r in top.itertuples()) + ".")
    tops = eda_engine.top_correlations(df, top_n=3)
    if tops:
        lines.append("Strongest correlations: " +
                     "; ".join(f"{t['a']} ↔ {t['b']} (r={t['correlation']})" for t in tops) + ".")
    if inp.focus == "insights":
        q = eda_engine.data_quality(df)
        if q["total_missing_cells"]:
            lines.append(f"Data-quality note: {q['total_missing_cells']} missing cells should be handled before modelling.")
        lines.append("Use the AI Dashboard for automatically generated KPIs and charts for this schema.")
    return _result("dataset_summary_tool", " ".join(lines),
                   chart_spec={"type": "bar", "x": types["categorical_columns"][0], "agg": "count"} if types["categorical_columns"] else None)


def column_information_tool(inp: ColumnInformationInput, df: pd.DataFrame) -> dict:
    types = classify_columns(df)
    col_type = {}
    for k, cols in types.items():
        for c in cols:
            col_type[c] = k
    if inp.column and inp.column in df.columns:
        c = inp.column
        lines = [f"Column '{c}': type={col_type.get(c)}, dtype={df[c].dtype}, "
                 f"missing={int(df[c].isna().sum())}, unique={int(df[c].nunique(dropna=True))}."]
        if col_type.get(c) == "numeric":
            s = _num(df, c)
            lines.append(f"Mean={format_number(s.mean())}, median={format_number(s.median())}, "
                         f"min={format_number(s.min())}, max={format_number(s.max())}.")
        else:
            vc = df[c].value_counts(dropna=True).head(5)
            if len(vc):
                lines.append("Top values: " + ", ".join(f"{k} ({v})" for k, v in vc.items()) + ".")
        return _result("column_information_tool", " ".join(lines))
    rows = [{"column": c, "inferred_type": col_type.get(c, "unknown"), "dtype": str(df[c].dtype),
             "missing": int(df[c].isna().sum()), "unique": int(df[c].nunique(dropna=True))} for c in df.columns]
    summary = (f"Dataset has {len(df.columns)} columns: {len(types['numeric'])} numeric "
               f"({', '.join(types['numeric'][:6]) or 'none'}), {len(types['categorical'])} categorical, "
               f"{len(types['date'])} date, {len(types['boolean'])} boolean.")
    return _result("column_information_tool", summary, data=pd.DataFrame(rows))


def statistical_analysis_tool(inp: StatisticalAnalysisInput, df: pd.DataFrame) -> dict:
    if inp.column not in df.columns:
        return _result("statistical_analysis_tool", "", success=False,
                       error=f"Column '{inp.column}' not found.")
    s = _num(df, inp.column)
    funcs = {"mean": s.mean, "median": s.median, "sum": s.sum, "min": s.min, "max": s.max,
             "std": s.std, "count": lambda: float(s.notna().sum())}
    if inp.statistic not in funcs:
        return _result("statistical_analysis_tool", "", success=False, error=f"Unknown statistic '{inp.statistic}'.")
    value = float(funcs[inp.statistic]())
    extra = ""
    chart = None
    if inp.statistic in ("max", "min"):
        idx = s.idxmax() if inp.statistic == "max" else s.idxmin()
        row = df.loc[idx]
        label_cols = classify_columns(df)["categorical"][:2]
        bits = [f"{c}={row[c]}" for c in label_cols if c in row]
        extra = f" The {'maximum' if inp.statistic == 'max' else 'minimum'} occurs at a record with " + ", ".join(bits) + "." if bits else ""
        chart = {"type": "histogram", "x": inp.column}
    return _result("statistical_analysis_tool",
                   f"The {inp.statistic} of '{inp.column}' is {format_number(value)} (based on {int(s.notna().sum())} non-null values).{extra}",
                   data=pd.DataFrame([{"column": inp.column, "statistic": inp.statistic, "value": value}]),
                   chart_spec=chart)


def aggregation_tool(inp: AggregationInput, df: pd.DataFrame) -> dict:
    types = classify_columns(df)
    if inp.date_trend:
        if not types["date"]:
            return _result("aggregation_tool", "", success=False, error="No date column was detected, so a time trend cannot be built.")
        dcol = types["date"][0]
        vcol = inp.value_column or (types["numeric"][0] if types["numeric"] else None)
        if not vcol:
            return _result("aggregation_tool", "", success=False, error="No numeric column was detected for the trend.")
        data = df.copy()
        data[dcol] = pd.to_datetime(data[dcol], errors="coerce", format="mixed")
        data = data.dropna(subset=[dcol])
        data["period"] = data[dcol].dt.to_period("M").dt.to_timestamp()
        grouped = data.groupby("period")[vcol].agg(inp.agg if inp.agg != "count" else "count").reset_index()
        grouped.columns = ["period", vcol]
        first, last = grouped[vcol].iloc[0], grouped[vcol].iloc[-1]
        change = ((last - first) / abs(first) * 100) if first else float("nan")
        summary = (f"{inp.agg} of '{vcol}' by month: first period {format_number(first)}, "
                   f"latest period {format_number(last)}"
                   + (f" (change {change:+.1f}%)." if change == change else ".")
                   + " Note: the latest month may be a partial period if the data ends mid-month.")
        return _result("aggregation_tool", summary, data=grouped,
                       chart_spec={"type": "line", "x": "period", "y": vcol, "agg": inp.agg},
                       chart_data=grouped)
    if inp.groupby_column is None:
        return _result("aggregation_tool", "", success=False, error="A grouping column is required for this aggregation.")
    if inp.agg != "count" and not inp.value_column:
        return _result("aggregation_tool", "", success=False, error="A value column is required for this aggregation.")
    grouped = dash_aggregate(df, inp.groupby_column, inp.value_column, agg=inp.agg, sort_desc=True, limit=inp.top_n)
    vcol = "count" if inp.agg == "count" else inp.value_column
    top_row = grouped.iloc[0]
    summary = (f"Top {inp.top_n} by {inp.agg} of '{vcol}' grouped by '{inp.groupby_column}': "
               + ", ".join(f"{r[inp.groupby_column]} ({format_number(r[vcol])})" for _, r in grouped.iterrows()) + ".")
    summary += f" The highest is '{top_row[inp.groupby_column]}' with {format_number(top_row[vcol])}."
    return _result("aggregation_tool", summary, data=grouped,
                   chart_spec={"type": "bar", "x": inp.groupby_column, "y": inp.value_column, "agg": inp.agg, "limit": inp.top_n},
                   chart_data=grouped)


def filtering_tool(inp: FilteringInput, df: pd.DataFrame) -> dict:
    from modules.data_cleaning import filter_dataframe
    try:
        out = filter_dataframe(df, inp.column, inp.operator, inp.value)
    except Exception as exc:
        return _result("filtering_tool", "", success=False, error=str(exc))
    summary = f"{len(out)} of {len(df)} records match {inp.column} {inp.operator} '{inp.value}'."
    if len(out) and len(out) <= 10:
        preview = out.head(10)
        summary += " Matching records: " + "; ".join(
            ", ".join(f"{c}={row[c]}" for c in list(out.columns)[:4]) for _, row in preview.iterrows()) + "."
    return _result("filtering_tool", summary, data=out.head(100))


def correlation_tool(inp: CorrelationInput, df: pd.DataFrame) -> dict:
    for c in (inp.column_a, inp.column_b):
        if c not in df.columns:
            return _result("correlation_tool", "", success=False, error=f"Column '{c}' not found.")
    a, b = _num(df, inp.column_a), _num(df, inp.column_b)
    clean = pd.concat([a, b], axis=1).dropna()
    if len(clean) < 3:
        return _result("correlation_tool", "", success=False, error="Not enough paired numeric values to compute a correlation.")
    r = float(clean.iloc[:, 0].corr(clean.iloc[:, 1]))
    strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak" if abs(r) >= 0.2 else "negligible"
    direction = "positive" if r > 0 else "negative" if r < 0 else "no"
    summary = (f"The Pearson correlation between '{inp.column_a}' and '{inp.column_b}' is r = {r:.3f} "
               f"({strength} {direction} relationship, n={len(clean)}). "
               "Correlation does not imply causation.")
    return _result("correlation_tool", summary,
                   data=pd.DataFrame([{"column_a": inp.column_a, "column_b": inp.column_b, "pearson_r": round(r, 4), "n": len(clean)}]),
                   chart_spec={"type": "scatter", "x": inp.column_a, "y": inp.column_b})


def visualization_tool(inp: VisualizationInput, df: pd.DataFrame) -> dict:
    types = classify_columns(df)
    ctype = inp.chart_type.lower()
    if ctype in ("scatter",) and inp.x_column and inp.y_column:
        spec = {"type": "scatter", "x": inp.x_column, "y": inp.y_column}
    elif ctype in ("line", "area") and inp.x_column:
        spec = {"type": ctype, "x": inp.x_column, "y": inp.y_column, "agg": inp.agg}
    elif ctype in ("pie", "donut") and inp.x_column and inp.x_column in types["categorical"] + types["boolean"]:
        spec = {"type": ctype, "x": inp.x_column, "y": inp.y_column, "agg": inp.agg}
    elif ctype == "histogram" and (inp.x_column or inp.y_column):
        spec = {"type": "histogram", "x": inp.x_column or inp.y_column}
    elif ctype == "box" and (inp.y_column or inp.x_column):
        spec = {"type": "box", "x": inp.x_column, "y": inp.y_column or inp.x_column}
    elif inp.x_column:
        spec = {"type": "bar", "x": inp.x_column, "y": inp.y_column, "agg": inp.agg}
    else:
        return _result("visualization_tool", "", success=False, error="Not enough column information to build that chart.")
    return _result("visualization_tool",
                   f"Prepared a {spec['type']} chart using columns {spec.get('x')}" +
                   (f" and {spec.get('y')}." if spec.get('y') else ". The chart is shown below."),
                   chart_spec=spec)


def anomaly_detection_tool(inp: AnomalyDetectionInput, df: pd.DataFrame) -> dict:
    from modules.anomaly_detection import detect_anomalies
    try:
        out, summary = detect_anomalies(df, features=inp.features, contamination=inp.contamination)
    except Exception as exc:
        return _result("anomaly_detection_tool", "", success=False, error=str(exc))
    expl = summary["explanations"]
    sample = "; ".join(f"row {i}: {expl[i]}" for i in list(expl)[:3])
    text = (f"Isolation Forest flagged {summary['anomalies']} of {summary['total']} records "
            f"({summary['anomaly_pct']}%) using features {', '.join(summary['features'])}. "
            f"Examples — {sample}. These are statistical anomalies for review, not confirmed errors.")
    flagged = out[out["is_anomaly"]].head(100)
    return _result("anomaly_detection_tool", text, data=flagged,
                   chart_spec={"type": "scatter", "x": summary["features"][0],
                               "y": summary["features"][1] if len(summary["features"]) > 1 else summary["features"][0]})


def forecasting_tool(inp: ForecastingInput, df: pd.DataFrame) -> dict:
    from modules.forecasting import forecast as run_forecast
    types = classify_columns(df)
    dcol = inp.date_column or (types["date"][0] if types["date"] else None)
    tcol = inp.target_column or (types["numeric"][0] if types["numeric"] else None)
    if not dcol or not tcol:
        return _result("forecasting_tool", "", success=False,
                       error="Forecasting needs a date column and a numeric target column.")
    try:
        res = run_forecast(df, dcol, tcol, horizon=inp.horizon)
    except Exception as exc:
        return _result("forecasting_tool", "", success=False, error=str(exc))
    m = res["metrics"]
    summary = (f"Time-based forecast for '{tcol}' (model: {res['model_name']}, chronological 80/20 split): "
               f"test MAE={format_number(m['MAE'])}, RMSE={format_number(m['RMSE'])}, R²={m['R2']:.3f}. "
               f"Forecasted {len(res['future'])} future periods. Forecasts are estimates, not guarantees. "
               f"{res['limitations']}")
    return _result("forecasting_tool", summary, data=res["future"],
                   chart_spec={"type": "line", "x": "date", "y": "forecast"}, chart_data=res["future"])


TOOL_REGISTRY = {
    "dataset_summary_tool": (dataset_summary_tool, DatasetSummaryInput, "Summarize the dataset or its data quality."),
    "column_information_tool": (column_information_tool, ColumnInformationInput, "Describe columns and their types."),
    "statistical_analysis_tool": (statistical_analysis_tool, StatisticalAnalysisInput, "Compute mean/median/sum/min/max/std for one numeric column."),
    "aggregation_tool": (aggregation_tool, AggregationInput, "Group-by aggregation, top-N rankings, and monthly trends."),
    "filtering_tool": (filtering_tool, FilteringInput, "Filter records by a column value."),
    "correlation_tool": (correlation_tool, CorrelationInput, "Pearson correlation between two numeric columns."),
    "visualization_tool": (visualization_tool, VisualizationInput, "Choose and prepare a chart for given columns."),
    "anomaly_detection_tool": (anomaly_detection_tool, AnomalyDetectionInput, "Detect anomalous records with Isolation Forest."),
    "forecasting_tool": (forecasting_tool, ForecastingInput, "Forecast a numeric target over time."),
}


def run_tool(tool_name: str, arguments: dict, df: pd.DataFrame) -> dict:
    """Validate arguments with Pydantic, then dispatch to the controlled tool."""
    if tool_name not in TOOL_REGISTRY:
        return _result(tool_name, "", success=False, error=f"Unknown tool '{tool_name}'.")
    fn, schema, _ = TOOL_REGISTRY[tool_name]
    try:
        validated = schema(**arguments)
    except Exception as exc:
        return _result(tool_name, "", success=False, error=f"Invalid tool arguments: {exc}")
    try:
        return fn(validated, df)
    except Exception as exc:
        return _result(tool_name, "", success=False, error=str(exc))


# --------------------------------------------------------------------------
# Intent understanding (deterministic, column-aware)
# --------------------------------------------------------------------------
def _mentioned_scored(question: str, df: pd.DataFrame) -> list:
    """[(tier, pos, column)] — tier 0 exact name, 1 token, 2 synonym hint.

    Sorting prefers lower tier, earlier position, then SHORTER column name
    (so 'categories' maps to Category, not CustomerSegment)."""
    q = normalize_name(question)
    scored = []
    for col in df.columns:
        cn = normalize_name(col)
        pos = q.find(cn)
        if pos >= 0:
            scored.append((0, pos, col))
            continue
        tokens = [t for t in cn.split() if len(t) >= 4]
        best = None
        for t in tokens:
            p = q.find(t)
            if p >= 0 and (best is None or p < best):
                best = p
        if best is not None:
            scored.append((1, best, col))
            continue
        # synonym hints
        for key, words in _SYNONYMS.items():
            if key in cn or any(w in cn for w in words):
                for w in words:
                    p = q.find(w)
                    if p >= 0:
                        scored.append((2, p, col))
                        break
    scored.sort(key=lambda t: (t[0], t[1], len(normalize_name(t[2])), t[2]))
    return scored


def _mentioned_columns(question: str, df: pd.DataFrame) -> list:
    """Columns mentioned in the question, best matches first."""
    return [c for _, _, c in _mentioned_scored(question, df)]


def _category_hint_column(q: str, types: dict):
    for word in ("categor", "department", "dept", "region", "segment", "product", "course", "group", "type"):
        if word in q:
            for c in types["categorical"]:
                if word.rstrip("s") in normalize_name(c) or word in normalize_name(c):
                    return c
    return types["categorical"][0] if types["categorical"] else None


def classify_intent(question: str, df: pd.DataFrame) -> dict:
    """Return {tool, args, needs_clarification, clarification}."""
    q = normalize_name(question)
    types = classify_columns(df)
    numeric, cats, dates = types["numeric"], types["categorical"], types["date"]
    scored = _mentioned_scored(question, df)
    mentioned = [c for _, _, c in scored]
    mention_tier = {c: t for t, _, c in scored}
    mentioned_num = [c for c in mentioned if c in numeric]
    mentioned_cat = [c for c in mentioned if c in cats]

    def first_num():
        return mentioned_num[0] if mentioned_num else (numeric[0] if len(numeric) == 1 else None)

    def clarify(what):
        options = ", ".join(numeric) if numeric else "none detected"
        return {"tool": None, "args": {}, "needs_clarification": True,
                "clarification": f"Which {what} do you mean? Numeric columns available: {options}. "
                                 "Please re-ask naming one of them, e.g. 'total of <column>'."}

    if any(w in q for w in ("anomal", "outlier", "unusual", "suspicious")):
        return {"tool": "anomaly_detection_tool", "args": {}, "needs_clarification": False}
    if any(w in q for w in ("forecast", "predict the future", "next month", "future value", "will be in", "coming months")):
        return {"tool": "forecasting_tool", "args": {"target_column": first_num()}, "needs_clarification": False}
    if any(w in q for w in ("missing", "duplicate", "data quality", "quality problem", "clean")):
        return {"tool": "dataset_summary_tool", "args": {"focus": "quality"}, "needs_clarification": False}
    if "columns" in q or "schema" in q or "column types" in q or q.strip() in ("what columns",):
        col = mentioned[0] if mentioned else None
        return {"tool": "column_information_tool", "args": {"column": col}, "needs_clarification": False}
    if any(w in q for w in ("correlation", "correlated", "relationship between")):
        pair_cols = list(mentioned_num)
        if len(pair_cols) < 2 and len(numeric) >= 2:
            pair_cols = numeric[:2]
        if len(pair_cols) >= 2:
            return {"tool": "correlation_tool", "args": {"column_a": pair_cols[0], "column_b": pair_cols[1]}, "needs_clarification": False}
        return clarify("two numeric columns for a correlation")
    if any(w in q for w in ("trend", "monthly", "over time", "by month", "per month", "growth")):
        if not dates:
            return {"tool": None, "args": {}, "needs_clarification": True,
                    "clarification": "No date-like column was detected in this dataset, so a time trend cannot be built. Date columns detected: none."}
        col = first_num()
        if col is None:
            return clarify("numeric column for the trend")
        agg = "sum" if ("total" in q or "sum" in q or "revenue" in q or "sales" in q) else "mean"
        return {"tool": "aggregation_tool", "args": {"date_trend": True, "value_column": col, "agg": agg}, "needs_clarification": False}
    m_top = re.search(r"top\s+(\d+)", q)
    if m_top or any(w in q for w in ("highest", "best performing", "top categor", "which department", "which category", "which product", "which region", "perfor")):
        top_n = int(m_top.group(1)) if m_top else 5
        group = mentioned_cat[0] if mentioned_cat else _category_hint_column(q, types)
        if not group:
            return {"tool": "aggregation_tool", "args": {}, "needs_clarification": True,
                    "clarification": "Which categorical column should I group by? Categorical columns: " + (", ".join(cats) or "none detected") + "."}
        value = first_num()
        agg = "mean" if "average" in q else "sum"
        if value is None and agg != "count":
            return clarify("numeric value column to rank by")
        return {"tool": "aggregation_tool",
                "args": {"groupby_column": group, "value_column": value, "agg": agg, "top_n": top_n},
                "needs_clarification": False}
    if "compare" in q or "versus" in q or " vs " in q:
        if len(mentioned_num) >= 2:
            return {"tool": "correlation_tool", "args": {"column_a": mentioned_num[0], "column_b": mentioned_num[1]}, "needs_clarification": False}
        group = mentioned_cat[0] if mentioned_cat else _category_hint_column(q, types)
        if group and first_num():
            return {"tool": "aggregation_tool", "args": {"groupby_column": group, "value_column": first_num(), "agg": "mean", "top_n": 10}, "needs_clarification": False}
        return clarify("columns to compare")
    if "where" in q and cats:
        # find a categorical value literally present in the question
        for c in cats:
            vals = df[c].dropna().astype(str).unique()
            for v in vals:
                if normalize_name(v) and normalize_name(v) in q:
                    return {"tool": "filtering_tool", "args": {"column": c, "operator": "==", "value": str(v)}, "needs_clarification": False}
    if any(w in q for w in ("chart", "plot", "graph", "visuali")):
        x = mentioned[0] if mentioned else (cats[0] if cats else (numeric[0] if numeric else None))
        y = mentioned_num[0] if mentioned_num else (numeric[0] if numeric else None)
        ctype = "scatter" if "scatter" in q else "line" if "line" in q else "histogram" if "histogram" in q or "distribution" in q else "pie" if "pie" in q or "donut" in q else "bar"
        return {"tool": "visualization_tool", "args": {"chart_type": ctype, "x_column": x, "y_column": y}, "needs_clarification": False}
    stat = None
    # Word-boundary matching: plain substring would match "sum" inside "summarize".
    for word, name in (("average", "mean"), ("mean", "mean"), ("median", "median"), ("total", "sum"),
                       ("sum", "sum"), ("maximum", "max"), ("highest value", "max"), ("max", "max"),
                       ("minimum", "min"), ("lowest value", "min"), ("min", "min"), ("standard deviation", "std")):
        if re.search(r"\b" + re.escape(word) + r"\b", q):
            stat = name; break
    if stat:
        col = first_num()
        if col is None:
            return clarify("numeric column")
        # "average salary by department" -> grouped. Require an explicit
        # by/per cue AND a directly-named (tier<2) categorical column, so a
        # plain "total Revenue" never groups by a synonym-matched column.
        has_group_cue = bool(re.search(r"\b(by|per|group)\b", q))
        group = mentioned_cat[0] if (has_group_cue and mentioned_cat
                                     and mention_tier.get(mentioned_cat[0], 2) < 2) else None
        if group:
            return {"tool": "aggregation_tool", "args": {"groupby_column": group, "value_column": col, "agg": stat if stat in ("mean", "sum", "median", "min", "max") else "mean", "top_n": 10}, "needs_clarification": False}
        return {"tool": "statistical_analysis_tool", "args": {"column": col, "statistic": stat}, "needs_clarification": False}
    if "how many" in q or "count" in q:
        group = mentioned_cat[0] if mentioned_cat else _category_hint_column(q, types)
        if group:
            return {"tool": "aggregation_tool", "args": {"groupby_column": group, "agg": "count", "top_n": 15}, "needs_clarification": False}
        return {"tool": "dataset_summary_tool", "args": {"focus": "overview"}, "needs_clarification": False}
    if any(w in q for w in ("summar", "overview", "insight", "about this dataset", "describe", "tell me about")):
        focus = "insights" if "insight" in q else "overview"
        return {"tool": "dataset_summary_tool", "args": {"focus": focus}, "needs_clarification": False}
    if mentioned:
        if mentioned[0] in numeric:
            return {"tool": "statistical_analysis_tool", "args": {"column": mentioned[0], "statistic": "mean"}, "needs_clarification": False}
        return {"tool": "column_information_tool", "args": {"column": mentioned[0]}, "needs_clarification": False}
    return {"tool": "dataset_summary_tool", "args": {"focus": "overview"}, "needs_clarification": False}


def digits_only_ok(dates: list) -> bool:
    return dates is not None and len(dates) > 0
