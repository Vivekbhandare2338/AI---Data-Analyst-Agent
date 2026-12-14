"""SQLite persistence: analysis history, dataset metadata, chat, reports.

Uploaded datasets are NOT stored permanently; only metadata and history.
All queries are parameterized.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analysis_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    action TEXT NOT NULL,
    details TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    rows INTEGER, columns INTEGER, columns_json TEXT,
    uploaded_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT,
    question TEXT NOT NULL,
    answer TEXT,
    tool_used TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT,
    filename TEXT NOT NULL,
    report_type TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_db(db_path: str = "data/app.db") -> str:
    p = Path(db_path)
    if str(p.parent) not in ("", "."):
        p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()
    return str(p)


def _connect(db_path: str):
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def log_analysis(db_path, dataset_name, action, details=""):
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO analysis_history (dataset_name, action, details, created_at) VALUES (?, ?, ?, ?)",
            (dataset_name or "unknown", action, str(details)[:2000], _now()))
        conn.commit()
    finally:
        conn.close()


def log_dataset_metadata(db_path, dataset_name, rows, columns, column_names):
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO dataset_metadata (dataset_name, rows, columns, columns_json, uploaded_at) VALUES (?, ?, ?, ?, ?)",
            (dataset_name, int(rows), int(columns), json.dumps(list(column_names)), _now()))
        conn.commit()
    finally:
        conn.close()


def log_chat(db_path, dataset_name, question, answer, tool_used=""):
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO chat_history (dataset_name, question, answer, tool_used, created_at) VALUES (?, ?, ?, ?, ?)",
            (dataset_name or "", str(question)[:2000], str(answer)[:5000], tool_used or "", _now()))
        conn.commit()
    finally:
        conn.close()


def log_report(db_path, dataset_name, filename, report_type):
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO reports (dataset_name, filename, report_type, created_at) VALUES (?, ?, ?, ?)",
            (dataset_name or "", filename, report_type, _now()))
        conn.commit()
    finally:
        conn.close()


def fetch_history(db_path, table: str, limit: int = 50) -> list:
    allowed = {"analysis_history", "dataset_metadata", "chat_history", "reports"}
    if table not in allowed:
        raise ValueError(f"Unknown history table '{table}'.")
    conn = _connect(db_path)
    try:
        cur = conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (int(limit),))
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def clear_history(db_path):
    conn = _connect(db_path)
    try:
        for t in ("analysis_history", "dataset_metadata", "chat_history", "reports"):
            conn.execute(f"DELETE FROM {t}")
        conn.commit()
    finally:
        conn.close()
