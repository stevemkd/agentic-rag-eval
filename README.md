<div align="center">

<img src="./assets/social-preview.svg" alt="Agentic Hybrid RAG & Evaluation Platform" width="100%" />

<br />

[![CI & RAG Eval Gate](https://github.com/stevemkd/agentic-rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/stevemkd/agentic-rag-eval/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-c084fc?style=flat-square)](./LICENSE)
![OpenAI Compatible](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Groq%20%7C%20Ollama-111827?style=flat-square)

</div>

---

## Why This Project Exists

Most demo RAG apps stop at `vector_store.similarity_search()` + a prompt wrapper. Production AI engineering requires **retrieval fusion, abstention when evidence is missing, prompt-injection defense, observability traces, and automated evaluation gates**.

This repository runs **completely offline out of the box** (using a deterministic grounded synthesizer fallback) and connects to any **OpenAI-compatible endpoint** (OpenAI, Groq, Ollama, vLLM) simply by setting `LLM_API_KEY` and `LLM_BASE_URL`.

## Architecture

```mermaid
flowchart LR
    U[User Query] --> G1[Pre-Retrieval Guardrail]
    G1 -->|Blocked| R0[Safe Refusal + Trace]
    G1 -->|Clean| P[Agentic Query Planner]
    P -->|Intent + Sub-Queries| H[Hybrid Retriever]
    H --> B[BM25 Lexical]
    H --> V[TF-IDF + Char 3-gram Cosine]
    B --> RRF[Reciprocal Rank Fusion k=60]
    V --> RRF
    RRF --> G2[Context Sanitizer]
    G2 --> C{Confidence & Scope Gate}
    C -->|Low Score / OOS| R0
    C -->|Grounded| S[LLM Provider / Local Synthesizer]
    S --> CV[Citation & Groundedness Verifier]
    CV --> T[(SQLite Trace Store)]
    CV --> OUT[Answer + Inline Citations + Latency Spans]
```

## Key Engineering Highlights

- **Structure-Aware Chunking:** Splits Markdown along H1–H4 heading hierarchies first, prepends section breadcrumbs (`Title | Section`), and slices long sections with configurable word overlap.
- **Hybrid Retrieval + RRF Fusion:** Combines BM25+ lexical scoring with word + character 3-gram cosine vectors using Reciprocal Rank Fusion (`k = 60`), handling both exact identifiers/SKUs and typos/paraphrases.
- **Agentic Query Planning:** Classifies queries (`factoid`, `comparison`, `multi_hop`, `out_of_scope`), decomposes comparison & multi-hop questions into targeted sub-queries, merges ranked hits, and abstains cleanly when evidence falls below threshold.
- **Prompt-Injection Guardrails:** Blocks direct override/exfiltration prompts pre-retrieval and redacts instruction-like lines inside retrieved documents post-retrieval.
- **Observability & Tracing:** Persists every request's `trace_id`, intent, sub-queries, per-step span latencies (`ms`), guardrail flags, groundedness score, and cited chunk IDs in SQLite.
- **Continuous Evaluation Gate:** Benchmarks `bm25` vs `vector` vs `hybrid_rrf` side-by-side inside GitHub Actions with fail-fast thresholds (`--min-recall`, `--min-abstention`).
- **Streaming FastAPI Service:** Exposes OpenAPI-documented REST endpoints plus Server-Sent Events (`/v1/query/stream`).

## Measured Benchmark Results

Evaluated on the 16-case golden dataset (`data/eval_dataset.json`, mixing factoid, comparison, multi-hop, fuzzy/typo, exact-SKU, out-of-scope, and prompt-injection cases) via:

```bash
python -m agentic_rag.cli eval --top-k 3 --min-recall 0.85 --min-abstention 0.90
```

| Mode | Recall@3 | MRR | NDCG@3 | Groundedness | Abstention Accuracy | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.964 | 1.000 | 0.972 | 1.000 | 1.000 | 0.88 ms | 1.29 ms |
| `vector` | 0.964 | 1.000 | 0.972 | 1.000 | 1.000 | 0.82 ms | 1.12 ms |
| **`hybrid_rrf`** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **0.83 ms** | **1.22 ms** |

*Measured locally using the offline `extractive-local` synthesizer on Python 3.14; latency reflects retrieval, guardrails, synthesis, and verification.*

## Quickstart

### 1. Local Setup (No API Key Required)

```bash
git clone https://github.com/stevemkd/agentic-rag-eval.git
cd agentic-rag-eval
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run a Grounded Query or Eval via CLI

```bash
PYTHONPATH=src python -m agentic_rag.cli ask "Compare BM25 lexical retrieval vs dense vector retrieval"
PYTHONPATH=src python -m agentic_rag.cli eval --top-k 3 --min-recall 0.85 --min-abstention 0.90
```

### 3. Start the FastAPI Server

```bash
PYTHONPATH=src uvicorn agentic_rag.api:app --reload
# Interactive docs: http://127.0.0.1:8000/docs
```

Or with Docker Compose:

```bash
docker compose up --build
```

### 4. Connect an LLM (Optional)

Copy `.env.example` to `.env` and set any OpenAI-compatible credentials (OpenAI, Groq, Ollama, or vLLM):

```env
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your_key_here
LLM_MODEL=gpt-4o-mini
```

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, indexed chunk count, active provider |
| `POST` | `/v1/ingest` | Chunk and index new documents into the hybrid index |
| `POST` | `/v1/query` | Run full agentic RAG pipeline with citations & latency spans |
| `POST` | `/v1/query/stream` | Stream `meta`, `token`, and `done` events over SSE |
| `GET` | `/v1/traces` | Retrieve recent structured observability traces |
| `POST` | `/v1/eval/run` | Execute benchmark suite across `bm25`, `vector`, and `hybrid_rrf` |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Reciprocal Rank Fusion combine retrieval lists?", "top_k": 3, "mode": "hybrid_rrf"}'
```

## Running Tests

```bash
PYTHONPATH=src pytest -v
```

## Project Structure

```text
src/agentic_rag/
├── config.py        # Environment-driven runtime settings
├── schemas.py       # Pydantic contracts for API, traces, and evals
├── chunking.py      # Heading-aware Markdown chunker with overlap
├── retrieval.py     # BM25+ + TF-IDF/char-ngram cosine + RRF fusion
├── guardrails.py    # Direct & indirect prompt-injection defense
├── llm.py           # OpenAI-compatible adapter + local grounded fallback
├── tracing.py       # SQLite trace logger for latency & auditability
├── agent.py         # Multi-step intent planner, tool router & verifier
├── evaluator.py     # Recall@K, MRR, NDCG@K, groundedness & abstention harness
├── api.py           # FastAPI REST + SSE streaming service
└── cli.py           # CLI runner and CI evaluation gate
```

## Roadmap

- Optional pgvector / Qdrant backend adapter for multi-million-chunk corpora
- Cross-encoder reranker stage behind a feature flag
- OpenTelemetry OTLP exporter alongside SQLite tracing

## Contributing & License

Contributions are welcome—see [CONTRIBUTING.md](./CONTRIBUTING.md) and our [Code of Conduct](./CODE_OF_CONDUCT.md). Licensed under the [MIT License](./LICENSE).
