"""Agent tests run WITHOUT a live LLM (use_llm=False) — numbers must come
from the controlled tools, never from model invention."""
import pandas as pd

from agents.graph import run_agent
from agents.tools import classify_intent, run_tool
from modules import ai_agent


def sales_df():
    return pd.DataFrame({
        "OrderDate": pd.date_range("2024-01-01", periods=12, freq="ME"),
        "Category": ["Electronics", "Apparel"] * 6,
        "Revenue": [100.0, 50.0] * 6,
        "Quantity": [2, 1] * 6,
    })


def test_total_uses_real_sum():
    df = sales_df()
    res = ai_agent.answer_question(df, "What is the total Revenue?")
    assert res["tool"] == "statistical_analysis_tool"
    assert "900" in res["answer"]


def test_top_categories():
    df = sales_df()
    res = ai_agent.answer_question(df, "Top category by Revenue")
    assert "Electronics" in res["answer"]
    assert res["tool"] == "aggregation_tool"


def test_correlation_question():
    df = sales_df()
    res = ai_agent.answer_question(df, "correlation between Revenue and Quantity")
    assert "correlation" in res["answer"].lower()


def test_ambiguous_question_asks_clarification():
    df = sales_df()
    intent = classify_intent("What is the average?", df)
    assert intent["needs_clarification"] is True


def test_langgraph_agent_end_to_end():
    df = sales_df()
    res = run_agent("Summarize this dataset", df, use_llm=False)
    assert res["backend"] in ("langgraph", "sequential-fallback (langgraph package not installed)")
    assert res["tool"] == "dataset_summary_tool"
    assert "records" in res["answer"].lower()
    assert res["trace"]


def test_code_injection_question_is_not_executed():
    df = sales_df()
    # Hostile text is treated as a (nonsensical) question, never executed.
    res = ai_agent.answer_question(df, "__import__('os').system('echo pwned') — what is the total Revenue?")
    assert "pwned" not in res["answer"]
    assert res["tool"] is not None  # answered via a controlled tool or clarification


def test_plain_total_is_not_grouped_by_synonym_column():
    df = sales_df()
    df["SalesPerson"] = ["A", "B"] * 6
    intent = classify_intent("What is the total Revenue?", df)
    assert intent["tool"] == "statistical_analysis_tool"
    assert intent["args"]["statistic"] == "sum"


def test_categories_word_maps_to_category_column():
    df = sales_df()
    df["CustomerSegment"] = ["Retail", "Wholesale"] * 6
    intent = classify_intent("Top 5 Categories by Revenue", df)
    assert intent["args"]["groupby_column"] == "Category"


def test_average_by_department_groups():
    df = pd.DataFrame({"Department": ["Eng", "Sales"] * 5, "Salary": [100.0, 50.0] * 5})
    intent = classify_intent("average Salary by Department", df)
    assert intent["tool"] == "aggregation_tool"
    assert intent["args"]["groupby_column"] == "Department"


def test_tool_validation_rejects_bad_args():
    res = run_tool("statistical_analysis_tool", {"column": "Missing", "statistic": "mean"}, sales_df())
    assert res["success"] is False
