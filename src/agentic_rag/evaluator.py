"""Quantitative RAG evaluation harness comparing BM25, Vector, and Hybrid RRF."""

from __future__ import annotations

import json
import math
from pathlib import Path

from agentic_rag.agent import AgenticRAG
from agentic_rag.schemas import EvalCase, EvalReport, ModeBenchmark, RetrievalMode


def load_eval_dataset(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def _recall_at_k(expected: list[str], retrieved_doc_ids: list[str]) -> float:
    if not expected:
        return 1.0
    hits = len(set(expected) & set(retrieved_doc_ids))
    return hits / len(set(expected))


def _mrr(expected: list[str], retrieved_doc_ids: list[str]) -> float:
    if not expected:
        return 1.0
    expected_set = set(expected)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(expected: list[str], retrieved_doc_ids: list[str], k: int) -> float:
    if not expected:
        return 1.0
    expected_set = set(expected)
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_set and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(expected_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


class RAGEvaluator:
    """Runs side-by-side retrieval and generation quality benchmarks."""

    def __init__(self, rag: AgenticRAG) -> None:
        self.rag = rag

    def evaluate(
        self,
        cases: list[EvalCase],
        modes: list[RetrievalMode] | None = None,
        top_k: int = 3,
    ) -> EvalReport:
        selected_modes: list[RetrievalMode] = modes or ["bm25", "vector", "hybrid_rrf"]
        benchmarks: list[ModeBenchmark] = []

        for mode in selected_modes:
            recalls: list[float] = []
            mrrs: list[float] = []
            ndcgs: list[float] = []
            groundedness_scores: list[float] = []
            term_coverages: list[float] = []
            abstention_checks: list[float] = []
            latencies: list[float] = []

            for case in cases:
                resp = self.rag.run(case.query, top_k=top_k, mode=mode, record_trace=False)
                latencies.append(resp.latency_ms)

                abstention_checks.append(1.0 if resp.abstained == case.should_abstain else 0.0)
                if case.should_abstain:
                    continue

                # Deduplicate doc IDs while preserving ranking order
                retrieved_docs: list[str] = []
                for cit in resp.citations:
                    if cit.doc_id not in retrieved_docs:
                        retrieved_docs.append(cit.doc_id)

                recalls.append(_recall_at_k(case.expected_doc_ids, retrieved_docs))
                mrrs.append(_mrr(case.expected_doc_ids, retrieved_docs))
                ndcgs.append(_ndcg_at_k(case.expected_doc_ids, retrieved_docs, top_k))
                groundedness_scores.append(resp.groundedness_score)

                if case.required_terms:
                    ans_low = resp.answer.lower()
                    matched = sum(1 for t in case.required_terms if t.lower() in ans_low)
                    term_coverages.append(matched / len(case.required_terms))

            def avg(xs: list[float]) -> float:
                return round(sum(xs) / len(xs), 4) if xs else 0.0

            benchmarks.append(
                ModeBenchmark(
                    mode=mode,
                    cases=len(cases),
                    recall_at_k=avg(recalls),
                    mrr=avg(mrrs),
                    ndcg_at_k=avg(ndcgs),
                    groundedness=avg(groundedness_scores),
                    term_coverage=avg(term_coverages),
                    abstention_accuracy=avg(abstention_checks),
                    latency_p50_ms=_percentile(latencies, 50),
                    latency_p95_ms=_percentile(latencies, 95),
                )
            )

        return EvalReport(top_k=top_k, dataset_size=len(cases), benchmarks=benchmarks)
