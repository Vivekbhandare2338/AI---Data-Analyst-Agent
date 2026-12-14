"""LangGraph agent state.

The dataframe itself is intentionally NOT stored in graph state (it is not
JSON-serializable and can be large). The graph is built with a dataframe
provider in closure; state carries only serializable routing/results data
plus a small dataframe *preview* reference kept outside the checkpointed
portion via the provider.
"""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    question: str
    intent_tool: str
    tool_args: dict
    needs_clarification: bool
    clarification: str
    tool_result: dict[str, Any]
    validation: dict[str, Any]
    answer: str
    chart_spec: dict | None
    chart_data: Any
    data_preview: Any
    trace: list
    iterations: int
    max_iterations: int
    error: str
    use_llm: bool
