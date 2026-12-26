# Contributing to `agentic-rag-eval`

Thanks for your interest in improving **Agentic Hybrid RAG & Evaluation Platform**! Contributions of all sizes are welcome—bug reports, docs improvements, retrieval upgrades, new eval cases, and backend adapters.

## Development Setup

```bash
git clone https://github.com/stevemkd/agentic-rag-eval.git
cd agentic-rag-eval
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest ruff
```

## Before Opening a Pull Request

Please make sure lint, tests, and the evaluation regression gate pass locally:

```bash
ruff check src tests
PYTHONPATH=src pytest -v
PYTHONPATH=src python -m agentic_rag.cli eval --top-k 3 --min-recall 0.85 --min-abstention 0.90
```

## Good Areas to Contribute

- **Vector Backends:** Optional `pgvector` or Qdrant storage adapters behind the existing `HybridIndex` interface.
- **Reranking:** Feature-flagged cross-encoder reranker stage after Reciprocal Rank Fusion.
- **Observability:** OpenTelemetry OTLP exporter alongside the built-in SQLite `TraceStore`.
- **Evaluation Cases:** Harder multi-hop, ambiguous, or adversarial prompt-injection cases in `data/eval_dataset.json`.
- **Docs & Examples:** Integration guides for Ollama, Groq, vLLM, and OpenAI endpoints.

## Pull Request Guidelines

1. Keep PRs focused on a single improvement or fix.
2. Add or update unit tests in `tests/` for behavioral changes.
3. Update `README.md` if you change CLI flags, environment variables, or API schemas.
4. Never commit `.env` files, API keys, or local `data/traces.db` files.

## Reporting Bugs & Ideas

Use the issue templates under `.github/ISSUE_TEMPLATE/` so we can reproduce and discuss changes quickly.
