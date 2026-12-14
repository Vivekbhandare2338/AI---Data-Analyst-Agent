"""Central application settings, loaded from environment / .env.

Defaults are safe for local development and for free-tier cloud hosting
(no GPU, no large model downloads at startup, no mandatory paid API).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is a hard dep, but never crash
    pass

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    app_name: str = "AI Data Analyst Agent"
    tagline: str = "Upload Data. Ask Questions. Discover Insights."
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    max_upload_mb: int = 50
    allowed_dataset_extensions: tuple = ("csv", "xlsx", "xls")
    allowed_document_extensions: tuple = ("pdf", "txt", "docx")
    db_path: str = "data/app.db"
    agent_max_iterations: int = 3


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    base = Settings()
    return Settings(
        app_name=base.app_name,
        tagline=base.tagline,
        ollama_host=os.getenv("OLLAMA_HOST", base.ollama_host).rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", base.ollama_model),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", str(base.max_upload_mb))),
        allowed_dataset_extensions=base.allowed_dataset_extensions,
        allowed_document_extensions=base.allowed_document_extensions,
        db_path=os.getenv("APP_DB_PATH", base.db_path),
        agent_max_iterations=base.agent_max_iterations,
    )
