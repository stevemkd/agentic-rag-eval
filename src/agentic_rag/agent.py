"""Multi-step Agentic RAG orchestrator with planning, guardrails, citations, and tracing."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

from agentic_rag.chunking import chunk_document
from agentic_rag.config import Settings
from agentic_rag.guardrails import evaluate_query_and_context
from agentic_rag.llm import LLMProvider, build_provider
from agentic_rag.retrieval import HybridIndex, tokenize
from agentic_rag.schemas import (
    Citation,
    DocumentInput,
    GuardrailReport,
    IngestResponse,
    QueryIntent,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
    ToolStep,
)
from agentic_rag.tracing import TraceStore

_COMPARE_RE = re.compile(
    r"\b(compare|versus|vs\.?|difference between|better than|trade-?offs?)\b",
    re.IGNORECASE,
)
_MULTI_HOP_RE = re.compile(
    r"\b(and how|and what|both|together|combine|step by step|pipeline)\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_HINT_RE = re.compile(
    r"\b(weather|stock price|recipe|horoscope|score of|flight|bitcoin price|president of)\b",
    re.IGNORECASE,
)


def classify_intent(query: str) -> QueryIntent:
    if _OUT_OF_SCOPE_HINT_RE.search(query):
        return "out_of_scope"
    if _COMPARE_RE.search(query):
        return "comparison"
    if _MULTI_HOP_RE.search(query):
        return "multi_hop"
    return "factoid"


def decompose_query(query: str, intent: QueryIntent) -> list[str]:
    if intent == "comparison":
        parts = re.split(r"\b(?:vs\.?|versus|and|compared to|with)\b", query, flags=re.IGNORECASE)
        cleaned = [p.strip(" ?.,") for p in parts if len(p.strip(" ?.,")) >= 4]
        if len(cleaned) >= 2:
            return [query, *cleaned[:2]]
    elif intent == "multi_hop":
        parts = re.split(r"\b(?:and how|and what|and why|and also)\b", query, flags=re.IGNORECASE)
        cleaned = [p.strip(" ?.,") for p in parts if len(p.strip(" ?.,")) >= 5]
        if len(cleaned) >= 2:
            return [query, *cleaned[:2]]
    return [query]


def compute_groundedness(answer: str, contexts: list[RetrievedChunk]) -> float:
    """Estimate lexical groundedness: fraction of answer content tokens backed by retrieved chunks."""
    if not answer.strip() or not contexts:
        return 0.0
    answer_clean = re.sub(r"\[[^\]]+#c\d+\]", "", answer)
    ans_tokens = set(tokenize(answer_clean))
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for c in contexts:
        ctx_tokens.update(tokenize(c.chunk.text))
    overlap = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    return round(min(1.0, overlap), 4)


def _merge_retrieved(batches: list[list[RetrievedChunk]], top_k: int) -> list[RetrievedChunk]:
    best_by_chunk: dict[str, RetrievedChunk] = {}
    for batch in batches:
        for item in batch:
            existing = best_by_chunk.get(item.chunk.chunk_id)
            if existing is None or item.score > existing.score:
                best_by_chunk[item.chunk.chunk_id] = item
    merged = sorted(best_by_chunk.values(), key=lambda x: x.score, reverse=True)[:top_k]
    return [item.model_copy(update={"rank": idx}) for idx, item in enumerate(merged, start=1)]


def load_markdown_corpus(corpus_dir: Path) -> list[DocumentInput]:
    """Load markdown files from a directory as DocumentInput records."""
    docs: list[DocumentInput] = []
    if not corpus_dir.exists():
        return docs
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        first_heading = next(
            (line.lstrip("#").strip() for line in raw.splitlines() if line.startswith("# ")),
            path.stem.replace("_", " ").title(),
        )
        docs.append(
            DocumentInput(
                doc_id=path.stem,
                title=first_heading,
                content=raw,
                source=str(path.as_posix()),
            )
        )
    return docs


class AgenticRAG:
    """End-to-end Agentic Hybrid RAG pipeline with guardrails, citations, and tracing."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: LLMProvider | None = None,
        trace_store: TraceStore | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.index = HybridIndex(rrf_k=self.settings.rrf_k)
        self.provider = provider or build_provider(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            model=self.settings.llm_model,
            timeout=self.settings.llm_timeout_seconds,
        )
        self.trace_store = trace_store

    def ingest_documents(self, documents: list[DocumentInput]) -> IngestResponse:
        new_chunks = []
        for doc in documents:
            new_chunks.extend(
                chunk_document(
                    doc,
                    chunk_size_words=self.settings.chunk_size_words,
                    chunk_overlap_words=self.settings.chunk_overlap_words,
                )
            )
        self.index.add_chunks(new_chunks)
        return IngestResponse(
            documents_ingested=len(documents),
            chunks_indexed=len(new_chunks),
            total_chunks=self.index.size,
        )

    def ingest_corpus_dir(self, corpus_dir: Path | None = None) -> IngestResponse:
        docs = load_markdown_corpus(corpus_dir or self.settings.corpus_dir)
        return self.ingest_documents(docs)

    def run(
        self,
        query: str,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid_rrf",
        record_trace: bool = True,
    ) -> QueryResponse:
        t0 = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]
        k = top_k or self.settings.default_top_k
        steps: list[ToolStep] = []

        # Step 1: Query guardrail check (pre-retrieval)
        s1 = time.perf_counter()
        pre_report, _ = evaluate_query_and_context(query, [], enabled=self.settings.enable_guardrails)
        steps.append(
            ToolStep(
                step="guardrail_precheck",
                detail="blocked" if pre_report.query_flagged else "passed",
                latency_ms=round((time.perf_counter() - s1) * 1000, 3),
            )
        )
        if pre_report.query_flagged:
            response = QueryResponse(
                trace_id=trace_id,
                query=query,
                intent="out_of_scope",
                sub_queries=[query],
                mode=mode,
                answer=pre_report.blocked_reason or "Query blocked by safety guardrail.",
                abstained=True,
                citations=[],
                groundedness_score=0.0,
                provider=self.provider.name,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                guardrails=pre_report,
                steps=steps,
            )
            if record_trace and self.trace_store:
                self.trace_store.record(response)
            return response

        # Step 2: Agentic intent classification & query decomposition
        s2 = time.perf_counter()
        intent = classify_intent(query)
        sub_queries = decompose_query(query, intent)
        steps.append(
            ToolStep(
                step="query_planner",
                detail=f"intent={intent}, sub_queries={len(sub_queries)}",
                latency_ms=round((time.perf_counter() - s2) * 1000, 3),
            )
        )

        # Step 3: Hybrid / BM25 / Vector retrieval across planned sub-queries
        s3 = time.perf_counter()
        batches = [self.index.search(sq, top_k=k, mode=mode) for sq in sub_queries]
        retrieved = _merge_retrieved(batches, top_k=k)
        steps.append(
            ToolStep(
                step="retriever",
                detail=f"mode={mode}, hits={len(retrieved)}",
                latency_ms=round((time.perf_counter() - s3) * 1000, 3),
            )
        )

        # Step 4: Context sanitization guardrail
        s4 = time.perf_counter()
        ctx_report, safe_chunks = evaluate_query_and_context(
            query, retrieved, enabled=self.settings.enable_guardrails
        )
        guardrail_report = GuardrailReport(
            query_flagged=False,
            sanitized_chunks=ctx_report.sanitized_chunks,
        )
        steps.append(
            ToolStep(
                step="context_sanitizer",
                detail=f"sanitized_chunks={guardrail_report.sanitized_chunks}",
                latency_ms=round((time.perf_counter() - s4) * 1000, 3),
            )
        )

        # Step 5: Confidence check & abstention gate
        top_score = safe_chunks[0].score if safe_chunks else 0.0
        min_threshold = self._threshold_for_mode(mode)
        if intent == "out_of_scope" or not safe_chunks or top_score < min_threshold:
            response = QueryResponse(
                trace_id=trace_id,
                query=query,
                intent=intent,
                sub_queries=sub_queries,
                mode=mode,
                answer=(
                    "I don't have enough grounded evidence in the knowledge base to "
                    "answer this question reliably."
                ),
                abstained=True,
                citations=[],
                groundedness_score=0.0,
                provider=self.provider.name,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                guardrails=guardrail_report,
                steps=steps,
            )
            if record_trace and self.trace_store:
                self.trace_store.record(response)
            return response

        # Step 6: Grounded synthesis
        s5 = time.perf_counter()
        answer = self.provider.synthesize(query, safe_chunks)
        steps.append(
            ToolStep(
                step="synthesizer",
                detail=f"provider={self.provider.name}",
                latency_ms=round((time.perf_counter() - s5) * 1000, 3),
            )
        )

        # Step 7: Citation extraction & groundedness verification
        s6 = time.perf_counter()
        groundedness = compute_groundedness(answer, safe_chunks)
        citations = [
            Citation(
                chunk_id=rc.chunk.chunk_id,
                doc_id=rc.chunk.doc_id,
                section=rc.chunk.section,
                excerpt=re.sub(r"^\[[^\]]+\]\s*", "", rc.chunk.text)[:180].strip() + "...",
                relevance_score=rc.score,
            )
            for rc in safe_chunks
        ]
        steps.append(
            ToolStep(
                step="citation_verifier",
                detail=f"groundedness={groundedness:.2f}, citations={len(citations)}",
                latency_ms=round((time.perf_counter() - s6) * 1000, 3),
            )
        )

        response = QueryResponse(
            trace_id=trace_id,
            query=query,
            intent=intent,
            sub_queries=sub_queries,
            mode=mode,
            answer=answer,
            abstained=False,
            citations=citations,
            groundedness_score=groundedness,
            provider=self.provider.name,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            guardrails=guardrail_report,
            steps=steps,
        )
        if record_trace and self.trace_store:
            self.trace_store.record(response)
        return response

    def _threshold_for_mode(self, mode: RetrievalMode) -> float:
        if mode == "bm25":
            return 1.2
        if mode == "vector":
            return self.settings.min_retrieval_score
        return 0.42
