"""Plotly chart builders. Every builder returns a figure or None when the
data cannot support the requested chart (no fake placeholder charts)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.validators import require_column

_TEMPLATE = "plotly_white"
_COLOR = "#2563eb"


def _fig(fig):
    fig.update_layout(template=_TEMPLATE, margin=dict(l=40, r=20, t=50, b=40))
    return fig


def histogram(df: pd.DataFrame, column: str):
    require_column(df, column)
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) == 0:
        return None
    return _fig(px.histogram(x=s, nbins=min(50, max(10, s.nunique())), title=f"Distribution of {column}",
                             color_discrete_sequence=[_COLOR]))


def bar_chart(df: pd.DataFrame, x: str, y: str = None, agg: str = "count", color: str = None, title: str = None, sort_desc: bool = True, limit: int = 20):
    require_column(df, x)
    data = df.copy()
    if color:
        require_column(df, color)
    if agg == "count" or y is None:
        grouped = data.groupby(x, dropna=True).size().reset_index(name="count")
        value_col = "count"
    else:
        require_column(df, y)
        data[y] = pd.to_numeric(data[y], errors="coerce")
        grouped = data.groupby(x, dropna=True)[y].agg(agg).reset_index()
        value_col = y
    if sort_desc:
        grouped = grouped.sort_values(value_col, ascending=False)
    grouped = grouped.head(limit)
    ttl = title or (f"{agg} of {y} by {x}" if y else f"Count by {x}")
    kwargs = {}
    if color:
        kwargs["color"] = color
    return _fig(px.bar(grouped, x=x, y=value_col, title=ttl, color_discrete_sequence=[_COLOR], **kwargs))


def pie_chart(df: pd.DataFrame, labels: str, values: str = None, donut: bool = False, limit: int = 12):
    require_column(df, labels)
    if values is None:
        grouped = df.groupby(labels, dropna=True).size().reset_index(name="count")
        value_col = "count"
    else:
        require_column(df, values)
        grouped = df.groupby(labels, dropna=True)[values].sum(numeric_only=True).reset_index()
        value_col = values
    grouped = grouped.sort_values(value_col, ascending=False).head(limit)
    return _fig(px.pie(grouped, names=labels, values=value_col,
                       title=f"{'Donut' if donut else 'Pie'} — {value_col} by {labels}",
                       hole=0.45 if donut else 0.0))


def box_plot(df: pd.DataFrame, column: str, by: str = None):
    require_column(df, column)
    data = df.copy()
    data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=[column])
    if len(data) == 0:
        return None
    if by:
        require_column(df, by)
        return _fig(px.box(data, x=by, y=column, title=f"{column} by {by}", color_discrete_sequence=[_COLOR]))
    return _fig(px.box(y=data[column], title=f"Box plot — {column}", color_discrete_sequence=[_COLOR]))


def scatter_plot(df: pd.DataFrame, x: str, y: str, color: str = None):
    require_column(df, x); require_column(df, y)
    data = df.copy()
    data[x] = pd.to_numeric(data[x], errors="coerce")
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[x, y])
    if len(data) == 0:
        return None
    kwargs = {"color": color} if color else {}
    return _fig(px.scatter(data, x=x, y=y, title=f"{y} vs {x}", color_discrete_sequence=[_COLOR], **kwargs))


def line_chart(df: pd.DataFrame, x: str, y: str = None, agg: str = "mean", color: str = None, title: str = None):
    require_column(df, x)
    data = df.copy()
    if y is None:
        grouped = data.groupby(x, dropna=True).size().reset_index(name="count")
        value_col = "count"
    else:
        require_column(df, y)
        data[y] = pd.to_numeric(data[y], errors="coerce")
        grouped = data.groupby(x, dropna=True)[y].agg(agg).reset_index()
        value_col = y
    grouped = grouped.sort_values(x)
    kwargs = {"color": color} if color else {}
    return _fig(px.line(grouped, x=x, y=value_col, markers=True,
                        title=title or f"{agg} of {value_col} over {x}", color_discrete_sequence=[_COLOR], **kwargs))


def area_chart(df: pd.DataFrame, x: str, y: str, agg: str = "sum"):
    require_column(df, x); require_column(df, y)
    data = df.copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    grouped = data.groupby(x, dropna=True)[y].agg(agg).reset_index().sort_values(x)
    return _fig(px.area(grouped, x=x, y=y, title=f"{agg} of {y} over {x}", color_discrete_sequence=[_COLOR]))


def heatmap(df_corr: pd.DataFrame, title: str = "Correlation heatmap"):
    if df_corr is None or df_corr.size == 0:
        return None
    fig = go.Figure(data=go.Heatmap(z=df_corr.values, x=list(df_corr.columns),
                                    y=list(df_corr.index), zmin=-1, zmax=1,
                                    colorscale="RdBu_r", hovertemplate="%{y} vs %{x}<br>r=%{z:.3f}<extra></extra>"))
    fig.update_layout(title=title, template=_TEMPLATE, margin=dict(l=40, r=20, t=50, b=40))
    return fig


def crosstab_heatmap(df: pd.DataFrame, row_col: str, col_col: str, value_col: str = None, agg: str = "count"):
    require_column(df, row_col); require_column(df, col_col)
    if value_col:
        require_column(df, value_col)
        data = df.copy()
        data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
        pivot = data.pivot_table(index=row_col, columns=col_col, values=value_col, aggfunc=agg, fill_value=0)
    else:
        pivot = pd.crosstab(df[row_col], df[col_col])
    if pivot.size == 0:
        return None
    fig = go.Figure(data=go.Heatmap(z=pivot.values, x=[str(c) for c in pivot.columns],
                                    y=[str(i) for i in pivot.index], colorscale="Blues"))
    fig.update_layout(title=f"{row_col} × {col_col}", template=_TEMPLATE, margin=dict(l=40, r=20, t=50, b=40))
    return fig


def build_chart(df: pd.DataFrame, spec: dict):
    """Dispatch on spec: {type, x, y, agg, groupby/color, sort, limit}."""
    ctype = (spec.get("type") or "bar").lower()
    x, y = spec.get("x"), spec.get("y")
    agg = spec.get("agg", "sum")
    color = spec.get("groupby") or spec.get("color")
    limit = int(spec.get("limit", 20))
    if ctype in ("bar",):
        return bar_chart(df, x, y, agg=agg, color=color, sort_desc=spec.get("sort", True) != False, limit=limit)
    if ctype in ("line", "timeseries", "time-series"):
        return line_chart(df, x, y, agg=agg, color=color)
    if ctype == "area":
        return area_chart(df, x, y, agg=agg)
    if ctype in ("pie", "donut"):
        return pie_chart(df, x, y, donut=(ctype == "donut"), limit=limit)
    if ctype == "scatter":
        return scatter_plot(df, x, y, color=color)
    if ctype == "histogram":
        return histogram(df, x or y)
    if ctype == "box":
        return box_plot(df, y or x, by=color or x if x != y else None)
    if ctype == "heatmap":
        return crosstab_heatmap(df, x, y, agg=agg if y else "count")
    raise ValueError(f"Unsupported chart type '{ctype}'.")
