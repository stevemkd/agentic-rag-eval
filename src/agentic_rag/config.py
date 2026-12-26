"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    app_name: str = "Agentic Hybrid RAG & Eval Platform"
    app_version: str = "1.0.0"

    # Retrieval defaults
    chunk_size_words: int = 120
    chunk_overlap_words: int = 24
    default_top_k: int = 4
    rrf_k: int = 60

    # Optional OpenAI-compatible LLM endpoint (works with OpenAI, Groq, Ollama, vLLM)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 20.0

    # Paths
    corpus_dir: Path = Path("data/corpus")
    eval_dataset_path: Path = Path("data/eval_dataset.json")
    trace_db_path: Path = Path("data/traces.db")

    # Guardrails
    min_retrieval_score: float = 0.08
    enable_guardrails: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            chunk_size_words=int(os.getenv("CHUNK_SIZE_WORDS", "120")),
            chunk_overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "24")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "4")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            llm_base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
            llm_api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "20.0")),
            corpus_dir=Path(os.getenv("CORPUS_DIR", "data/corpus")),
            eval_dataset_path=Path(os.getenv("EVAL_DATASET_PATH", "data/eval_dataset.json")),
            trace_db_path=Path(os.getenv("TRACE_DB_PATH", "data/traces.db")),
            min_retrieval_score=float(os.getenv("MIN_RETRIEVAL_SCORE", "0.08")),
            enable_guardrails=os.getenv("ENABLE_GUARDRAILS", "true").lower() in {"1", "true", "yes"},
        )
