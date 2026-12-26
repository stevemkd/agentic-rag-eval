"""FastAPI service exposing Hybrid Agentic RAG, SSE streaming, tracing, and evals."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from agentic_rag.agent import AgenticRAG
from agentic_rag.config import Settings
from agentic_rag.evaluator import RAGEvaluator, load_eval_dataset
from agentic_rag.schemas import (
    DocumentInput,
    EvalReport,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from agentic_rag.tracing import TraceStore


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    trace_store = TraceStore(cfg.trace_db_path)
    rag = AgenticRAG(settings=cfg, trace_store=trace_store)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if cfg.corpus_dir.exists() and rag.index.size == 0:
            rag.ingest_corpus_dir(cfg.corpus_dir)
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production-style Agentic Hybrid RAG platform with BM25 + vector RRF fusion, "
            "prompt-injection guardrails, inline citations, SQLite tracing, and an eval harness."
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": cfg.app_version,
            "indexed_chunks": rag.index.size,
            "provider": rag.provider.name,
        }

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest(documents: list[DocumentInput]) -> IngestResponse:
        if not documents:
            raise HTTPException(status_code=400, detail="Provide at least one document.")
        return rag.ingest_documents(documents)

    @app.post("/v1/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        return rag.run(payload.query, top_k=payload.top_k, mode=payload.mode)

    @app.post("/v1/query/stream")
    def query_stream(payload: QueryRequest) -> StreamingResponse:
        def event_gen() -> Iterator[str]:
            result = rag.run(payload.query, top_k=payload.top_k, mode=payload.mode)
            yield f"event: meta\ndata: {json.dumps({'trace_id': result.trace_id, 'intent': result.intent, 'mode': result.mode})}\n\n"
            for word in result.answer.split():
                yield f"event: token\ndata: {json.dumps({'token': word + ' '})}\n\n"
            yield f"event: done\ndata: {json.dumps(result.model_dump())}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/v1/traces")
    def traces(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, object]:
        return {"traces": trace_store.recent(limit=limit)}

    @app.post("/v1/eval/run", response_model=EvalReport)
    def run_eval(top_k: int = Query(default=3, ge=1, le=10)) -> EvalReport:
        if not cfg.eval_dataset_path.exists():
            raise HTTPException(status_code=404, detail="Evaluation dataset not found.")
        cases = load_eval_dataset(cfg.eval_dataset_path)
        return RAGEvaluator(rag).evaluate(cases, top_k=top_k)

    return app


app = create_app()
