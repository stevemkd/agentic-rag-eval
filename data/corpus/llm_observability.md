# LLM Observability and Structured Tracing

## What Every RAG Trace Should Record
Observable LLM services persist a trace ID, raw query, classified intent, retrieval mode, per-step span latencies, guardrail flags, abstention status, cited chunk IDs, and groundedness score. Storing traces in SQLite for local development or OpenTelemetry/Postgres in production makes debugging failures straightforward.

## Latency Monitoring
Aggregate metrics should track p50 and p95 latency separately for retrieval, guardrails, and LLM synthesis. Watching p95 latency helps detect cold starts, slow rerankers, or overloaded inference endpoints before users feel timeouts.

## Auditing Quality Drift
Reviewing low-groundedness traces alongside user feedback reveals missing documentation, overly aggressive chunk splitting, or prompt templates that encourage speculation.
