import pandas as pd

from modules import dashboard_generator, visualization


def sales_like():
    return pd.DataFrame({
        "OrderID": [f"O{i}" for i in range(20)],
        "OrderDate": pd.date_range("2024-01-01", periods=20, freq="ME"),
        "Category": ["A", "B"] * 10,
        "Revenue": [100.0 * (i + 1) for i in range(20)],
        "Profit": [10.0 * (i + 1) for i in range(20)],
    })


def test_kpis_are_schema_driven():
    kpis = dashboard_generator.detect_kpis(sales_like())
    labels = [k["label"] for k in kpis]
    assert any("Revenue" in l for l in labels)
    assert any("Profit" in l for l in labels)
    total = [k for k in kpis if k["label"] == "Total Revenue"][0]
    assert total["value"] == sum(100.0 * (i + 1) for i in range(20))


def test_unavailable_metrics_explained():
    df = pd.DataFrame({"a": [1, 2, 3]})
    missing = dashboard_generator.unavailable_metrics(df)
    assert any("Revenue" in m for m in missing)
    assert any("time" in m.lower() or "trend" in m.lower() for m in missing)


def test_suggested_charts_and_plotly_figs():
    df = sales_like()
    specs = dashboard_generator.suggest_charts(df)
    assert specs
    fig = visualization.build_chart(df, {"type": "bar", "x": "Category", "y": "Revenue", "agg": "sum"})
    assert fig is not None and len(fig.data) >= 1
    fig2 = visualization.build_chart(df, {"type": "line", "x": "OrderDate", "y": "Revenue", "agg": "sum"})
    assert fig2 is not None
    data = dashboard_generator.aggregate(df, "Category", "Revenue", agg="sum")
    assert len(data) == 2
