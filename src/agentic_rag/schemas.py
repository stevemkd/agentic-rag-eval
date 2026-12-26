"""Pydantic schemas shared across the agent, evaluator, and FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["bm25", "vector", "hybrid_rrf"]
QueryIntent = Literal["factoid", "comparison", "multi_hop", "out_of_scope"]


class DocumentInput(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=240)
    content: str = Field(..., min_length=1)
    source: str = Field(default="manual")
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str
    token_estimate: int


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rank: int = 1


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    excerpt: str
    relevance_score: float


class ToolStep(BaseModel):
    step: str
    detail: str
    latency_ms: float


class GuardrailReport(BaseModel):
    query_flagged: bool = False
    query_flags: list[str] = Field(default_factory=list)
    sanitized_chunks: int = 0
    blocked_reason: str | None = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=12)
    mode: RetrievalMode = "hybrid_rrf"


class QueryResponse(BaseModel):
    trace_id: str
    query: str
    intent: QueryIntent
    sub_queries: list[str]
    mode: RetrievalMode
    answer: str
    abstained: bool
    citations: list[Citation]
    groundedness_score: float
    provider: str
    latency_ms: float
    guardrails: GuardrailReport
    steps: list[ToolStep]


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_indexed: int
    total_chunks: int


class EvalCase(BaseModel):
    case_id: str
    query: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    required_terms: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    category: QueryIntent = "factoid"


class ModeBenchmark(BaseModel):
    mode: RetrievalMode
    cases: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    groundedness: float
    term_coverage: float
    abstention_accuracy: float
    latency_p50_ms: float
    latency_p95_ms: float


class EvalReport(BaseModel):
    top_k: int
    dataset_size: int
    benchmarks: list[ModeBenchmark]
