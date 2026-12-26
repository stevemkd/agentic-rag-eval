"""SQLite-backed trace logger for LLM/RAG observability."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_rag.schemas import QueryResponse


class TraceStore:
    """Persists query traces for debugging latency, citations, and guardrail triggers."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    abstained INTEGER NOT NULL,
                    groundedness_score REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    provider TEXT NOT NULL,
                    query_flagged INTEGER NOT NULL,
                    citations_json TEXT NOT NULL,
                    steps_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record(self, response: QueryResponse) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    trace_id, created_at, query, intent, mode, abstained,
                    groundedness_score, latency_ms, provider, query_flagged,
                    citations_json, steps_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.trace_id,
                    datetime.now(timezone.utc).isoformat(),
                    response.query,
                    response.intent,
                    response.mode,
                    int(response.abstained),
                    response.groundedness_score,
                    response.latency_ms,
                    response.provider,
                    int(response.guardrails.query_flagged),
                    json.dumps([c.model_dump() for c in response.citations]),
                    json.dumps([s.model_dump() for s in response.steps]),
                ),
            )
            conn.commit()

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "trace_id": row["trace_id"],
                    "created_at": row["created_at"],
                    "query": row["query"],
                    "intent": row["intent"],
                    "mode": row["mode"],
                    "abstained": bool(row["abstained"]),
                    "groundedness_score": row["groundedness_score"],
                    "latency_ms": row["latency_ms"],
                    "provider": row["provider"],
                    "query_flagged": bool(row["query_flagged"]),
                    "citations": json.loads(row["citations_json"]),
                    "steps": json.loads(row["steps_json"]),
                }
            )
        return out
