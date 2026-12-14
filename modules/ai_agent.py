"""LLM provider abstraction + verified-result narration.

Local mode: Ollama (REST API, default model llama3.2:3b).
Cloud mode: no Ollama reachable -> the app keeps working with the
controlled analytical tools; only free-text narration is disabled.

The LLM is NEVER given raw execution power. It may only re-phrase numbers
that were computed by agents.tools. Prompts instruct it not to invent or
alter numbers, and the verified rule-based answer is always shown (or used
as fallback) so a hallucinated figure can be spotted.
"""
from __future__ import annotations

import pandas as pd
import requests

from agents.tools import classify_intent, run_tool
from utils.helpers import classify_columns, format_number

OLLAMA_TIMEOUT = 120


def check_ollama(host: str = "http://localhost:11434", model: str = "llama3.2:3b") -> dict:
    host = (host or "http://localhost:11434").rstrip("/")
    try:
        r = requests.get(f"{host}/api/tags", timeout=3)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
        available = any(model.split(":")[0] in m for m in models)
        return {"available": available, "reachable": True, "models": models,
                "message": f"Ollama reachable at {host}; model '{model}' is "
                           f"{'installed' if available else 'NOT installed (run: ollama pull ' + model + ')'}. "
                           f"Installed: {', '.join(models) or 'none'}."}
    except Exception as exc:
        return {"available": False, "reachable": False, "models": [],
                "message": f"Ollama is not reachable at {host} ({exc}). "
                           "Analytical tools still work; AI narration is disabled. "
                           "Local setup: install Ollama, then run `ollama pull llama3.2:3b`."}


def ollama_chat(prompt: str, host: str, model: str, timeout: int = OLLAMA_TIMEOUT) -> str | None:
    host = (host or "http://localhost:11434").rstrip("/")
    try:
        r = requests.post(f"{host}/api/chat", json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2},
        }, timeout=timeout)
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "").strip() or None
    except Exception:
        return None


def narrate_with_llm(question: str, verified_answer: str, host: str, model: str) -> str | None:
    prompt = (
        "You are a data analyst. Below is a question and a VERIFIED answer computed from the actual dataset.\n"
        "Rewrite the verified answer as a clear, professional explanation for a business user.\n"
        "Rules: do NOT change, add, or invent any number. Do NOT claim causes that are not stated. "
        "If the verified answer asks a clarifying question, keep that question.\n\n"
        f"Question: {question}\nVerified answer: {verified_answer}\n\nYour explanation:"
    )
    return ollama_chat(prompt, host, model)


def answer_question(df: pd.DataFrame, question: str, use_llm: bool = False,
                    ollama_host: str = "http://localhost:11434", ollama_model: str = "llama3.2:3b") -> dict:
    """Direct (non-graph) path: classify intent -> run controlled tool -> answer.

    Returns {answer, verified_answer, tool, trace, chart_spec, chart_data, data, llm_used, needs_clarification}
    """
    trace = [f"Intent analysis for: \"{question}\""]
    intent = classify_intent(question, df)
    if intent.get("needs_clarification"):
        trace.append("Ambiguous request detected — asking for clarification instead of guessing.")
        return {"answer": intent["clarification"], "verified_answer": intent["clarification"],
                "tool": None, "trace": trace, "chart_spec": None, "chart_data": None, "data": None,
                "llm_used": False, "needs_clarification": True, "error": None}
    trace.append(f"Selected tool: {intent['tool']} with arguments {intent['args']}")
    result = run_tool(intent["tool"], intent["args"], df)
    if not result.get("success"):
        trace.append(f"Tool failed: {result.get('error')}")
        msg = (f"I could not complete '{question}' with {intent['tool']}: {result.get('error')} "
               "Try naming a specific column, e.g. 'average of <column>' or 'top 5 categories by <column>'.")
        return {"answer": msg, "verified_answer": msg, "tool": intent["tool"], "trace": trace,
                "chart_spec": None, "chart_data": None, "data": None, "llm_used": False,
                "needs_clarification": False, "error": result.get("error")}
    trace.append("Tool executed on the actual dataset; results validated before answering.")
    verified = result["summary"]
    answer, llm_used = verified, False
    if use_llm:
        narration = narrate_with_llm(question, verified, ollama_host, ollama_model)
        if narration:
            answer, llm_used = narration, True
            trace.append(f"LLM ({ollama_model}) re-phrased the verified result; numbers were not recomputed by the LLM.")
        else:
            trace.append("LLM unavailable — showing the verified calculation directly.")
    return {"answer": answer, "verified_answer": verified, "tool": intent["tool"], "trace": trace,
            "chart_spec": result.get("chart_spec"), "chart_data": result.get("chart_data"),
            "data": result.get("data"), "llm_used": llm_used, "needs_clarification": False, "error": None}


def suggested_questions(df: pd.DataFrame) -> list:
    types = classify_columns(df)
    numeric, cats, dates = types["numeric"], types["categorical"], types["date"]
    qs = ["Summarize this dataset.", "What data quality problems exist in this dataset?"]
    if numeric:
        qs.append(f"What is the average {numeric[0]}?")
        qs.append(f"What is the total {numeric[0]}?")
    if cats and numeric:
        qs.append(f"Which {cats[0]} has the highest {numeric[0]}?")
        qs.append(f"Top 5 {cats[0]} by {numeric[0]}")
    if dates and numeric:
        qs.append(f"What are the monthly trends of {numeric[0]}?")
    if len(numeric) >= 2:
        qs.append(f"What is the correlation between {numeric[0]} and {numeric[1]}?")
    qs.append("Find unusual records in this dataset.")
    if numeric:
        qs.append(f"Forecast the future {numeric[0]} values." if dates else f"Show a chart of {numeric[0]} values by {cats[0]}." if cats else f"Show the distribution of {numeric[0]}.")
    return qs[:8]
