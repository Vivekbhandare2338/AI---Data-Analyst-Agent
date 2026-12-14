"""Real LangGraph agent workflow (with an honest sequential fallback).

Workflow:
    intent_understanding -> tool_execution -> result_validation
        -> (conditional) retry-with-summary | respond -> END

The compiled LangGraph StateGraph is used when the `langgraph` package is
installed (it is in requirements.txt). If it is unavailable, the *same*
nodes run sequentially and the result reports backend="sequential-fallback"
instead of pretending LangGraph ran. The dataframe is provided via a
closure (see agents/state.py) — state itself stays serializable.

All numbers come from agents.tools; the LLM (if enabled) only narrates
verified results. There is no eval/exec of model-generated code.
"""
from __future__ import annotations

import pandas as pd

from agents.state import AgentState
from agents.tools import classify_intent, run_tool
from config.settings import get_settings

try:
    from langgraph.graph import END, StateGraph

    _HAS_LANGGRAPH = True
except Exception:  # pragma: no cover
    _HAS_LANGGRAPH = False


def _validate_result(result: dict) -> dict:
    if not result.get("success"):
        return {"passed": False, "reason": result.get("error") or "tool failed"}
    summary = result.get("summary") or ""
    if not str(summary).strip():
        return {"passed": False, "reason": "tool returned an empty summary"}
    return {"passed": True, "reason": "ok"}


def _make_nodes(df: pd.DataFrame, use_llm: bool, ollama_host: str, ollama_model: str):
    def intent_node(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        trace.append("intent_understanding: analysing question against dataset schema")
        if state.get("_force_summary"):
            state["intent_tool"] = "dataset_summary_tool"
            state["tool_args"] = {"focus": "overview"}
            state["needs_clarification"] = False
            trace.append("retry: falling back to dataset_summary_tool after a failed attempt")
        else:
            intent = classify_intent(state["question"], df)
            state["intent_tool"] = intent.get("tool")
            state["tool_args"] = intent.get("args", {})
            state["needs_clarification"] = bool(intent.get("needs_clarification"))
            state["clarification"] = intent.get("clarification", "")
            trace.append(f"intent_understanding: selected {state['intent_tool'] or 'clarification'} args={state['tool_args']}")
        state["trace"] = trace
        state["iterations"] = int(state.get("iterations", 0)) + 1
        return state

    def tool_node(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        trace.append(f"tool_execution: running {state['intent_tool']}")
        result = run_tool(state["intent_tool"], state.get("tool_args", {}), df)
        state["tool_result"] = result
        trace.append("tool_execution: " + ("succeeded" if result.get("success") else f"failed — {result.get('error')}"))
        state["trace"] = trace
        return state

    def validate_node(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        result = state.get("tool_result", {})
        state["validation"] = _validate_result(result)
        trace.append(f"result_validation: passed={state['validation']['passed']} ({state['validation']['reason']})")
        state["trace"] = trace
        return state

    def respond_node(state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        if state.get("needs_clarification"):
            state["answer"] = state.get("clarification", "Could you clarify which column you mean?")
            trace.append("respond: asking user for clarification (no calculation performed)")
        elif state.get("tool_result", {}).get("success"):
            verified = state["tool_result"]["summary"]
            state["answer"] = verified
            if use_llm:
                from modules.ai_agent import narrate_with_llm

                narration = narrate_with_llm(state["question"], verified, ollama_host, ollama_model)
                if narration:
                    state["answer"] = narration
                    trace.append(f"respond: LLM ({ollama_model}) narrated the verified result")
                else:
                    trace.append("respond: LLM unavailable, showing verified calculation")
            else:
                trace.append("respond: showing verified calculation (LLM narration off)")
            state["chart_spec"] = state["tool_result"].get("chart_spec")
            state["chart_data"] = state["tool_result"].get("chart_data")
            state["data_preview"] = state["tool_result"].get("data")
        else:
            err = state.get("tool_result", {}).get("error", "unknown error")
            state["answer"] = (f"I could not complete that request ({err}). "
                               "Try naming a specific column, e.g. 'top 5 by <column>' or 'average <column>'.")
            trace.append("respond: reporting failure honestly")
        state["trace"] = trace
        return state

    def route_after_validation(state: AgentState) -> str:
        max_iter = int(state.get("max_iterations", get_settings().agent_max_iterations))
        if state.get("validation", {}).get("passed"):
            return "respond"
        if int(state.get("iterations", 0)) < max_iter and not state.get("_force_summary"):
            return "retry_summary"
        return "respond"

    def retry_node(state: AgentState) -> AgentState:
        state["_force_summary"] = True
        return state

    return intent_node, tool_node, validate_node, respond_node, route_after_validation, retry_node


def build_graph(df: pd.DataFrame, use_llm: bool = False,
                ollama_host: str = "http://localhost:11434", ollama_model: str = "llama3.2:3b"):
    """Compile the LangGraph StateGraph. Caller checks _HAS_LANGGRAPH via run_agent."""
    intent_node, tool_node, validate_node, respond_node, route, retry_node = _make_nodes(
        df, use_llm, ollama_host, ollama_model)
    graph = StateGraph(AgentState)
    graph.add_node("intent", intent_node)
    graph.add_node("tool", tool_node)
    graph.add_node("validate", validate_node)
    graph.add_node("retry_summary", retry_node)
    graph.add_node("respond", respond_node)
    graph.set_entry_point("intent")
    graph.add_conditional_edges("intent", lambda s: "respond" if s.get("needs_clarification") else "tool",
                                {"tool": "tool", "respond": "respond"})
    graph.add_edge("tool", "validate")
    graph.add_conditional_edges("validate", route,
                                {"respond": "respond", "retry_summary": "retry_summary"})
    graph.add_edge("retry_summary", "intent")
    graph.add_edge("respond", END)
    return graph.compile()


def run_agent(question: str, df: pd.DataFrame, use_llm: bool = False,
              ollama_host: str = "http://localhost:11434", ollama_model: str = "llama3.2:3b") -> dict:
    """Run the agent. Uses compiled LangGraph when available; otherwise the
    identical node functions sequentially (labelled honestly in the result)."""
    settings = get_settings()
    init: AgentState = {"question": question, "trace": [], "iterations": 0,
                        "max_iterations": settings.agent_max_iterations, "use_llm": use_llm}
    if _HAS_LANGGRAPH:
        final = build_graph(df, use_llm, ollama_host, ollama_model).invoke(init)
        backend = "langgraph"
    else:
        intent_node, tool_node, validate_node, respond_node, route, retry_node = _make_nodes(
            df, use_llm, ollama_host, ollama_model)
        state = intent_node(dict(init))
        if not state.get("needs_clarification"):
            state = tool_node(state)
            state = validate_node(state)
            if route(state) == "retry_summary":
                state = retry_node(state)
                state = intent_node(state)
                state = tool_node(state)
                state = validate_node(state)
        state = respond_node(state)
        final = state
        backend = "sequential-fallback (langgraph package not installed)"
    return {
        "answer": final.get("answer", ""),
        "tool": final.get("intent_tool"),
        "trace": final.get("trace", []),
        "chart_spec": final.get("chart_spec"),
        "chart_data": final.get("chart_data"),
        "data": final.get("data_preview"),
        "backend": backend,
        "validation": final.get("validation", {}),
        "iterations": final.get("iterations", 0),
        "needs_clarification": bool(final.get("needs_clarification")),
        "error": None if final.get("validation", {}).get("passed", True) else final.get("validation", {}).get("reason"),
    }
