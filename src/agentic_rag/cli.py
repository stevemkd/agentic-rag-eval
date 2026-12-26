"""CLI for querying the Agentic RAG pipeline and running quantitative evaluations."""

from __future__ import annotations

import argparse
import json
import sys

from agentic_rag.agent import AgenticRAG
from agentic_rag.config import Settings
from agentic_rag.evaluator import RAGEvaluator, load_eval_dataset
from agentic_rag.tracing import TraceStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic Hybrid RAG & Eval CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ask_p = sub.add_parser("ask", help="Run a grounded query against the local corpus")
    ask_p.add_argument("query", help="Question to answer")
    ask_p.add_argument("--mode", choices=["bm25", "vector", "hybrid_rrf"], default="hybrid_rrf")
    ask_p.add_argument("--top-k", type=int, default=4)

    eval_p = sub.add_parser("eval", help="Benchmark bm25 vs vector vs hybrid_rrf")
    eval_p.add_argument("--top-k", type=int, default=3)
    eval_p.add_argument("--json", action="store_true", help="Emit JSON report")
    eval_p.add_argument("--min-recall", type=float, default=0.0, help="CI gate on hybrid Recall@K")
    eval_p.add_argument(
        "--min-abstention",
        type=float,
        default=0.0,
        help="CI gate on hybrid abstention accuracy",
    )

    args = parser.parse_args()
    settings = Settings.from_env()
    trace_store = TraceStore(settings.trace_db_path)
    rag = AgenticRAG(settings=settings, trace_store=trace_store)
    rag.ingest_corpus_dir(settings.corpus_dir)

    if args.command == "ask":
        resp = rag.run(args.query, top_k=args.top_k, mode=args.mode)
        print(json.dumps(resp.model_dump(), indent=2))
        return 0

    cases = load_eval_dataset(settings.eval_dataset_path)
    report = RAGEvaluator(rag).evaluate(cases, top_k=args.top_k)

    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
    else:
        header = (
            f"{'Mode':<12} {'Recall@'+str(args.top_k):<10} {'MRR':<8} {'NDCG@'+str(args.top_k):<9} "
            f"{'Ground':<8} {'Abstain':<9} {'p50 ms':<8} {'p95 ms':<8}"
        )
        print(header)
        print("-" * len(header))
        for b in report.benchmarks:
            print(
                f"{b.mode:<12} {b.recall_at_k:<10.3f} {b.mrr:<8.3f} {b.ndcg_at_k:<9.3f} "
                f"{b.groundedness:<8.3f} {b.abstention_accuracy:<9.3f} {b.latency_p50_ms:<8.2f} {b.latency_p95_ms:<8.2f}"
            )

    hybrid = next((b for b in report.benchmarks if b.mode == "hybrid_rrf"), None)
    if hybrid and (hybrid.recall_at_k < args.min_recall or hybrid.abstention_accuracy < args.min_abstention):
        print("FAIL: Evaluation gate threshold not met.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
