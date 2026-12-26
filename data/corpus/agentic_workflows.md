# Agentic RAG Workflows and Query Planning

## Intent Classification and Decomposition
Instead of sending every prompt through a single static retrieval call, agentic RAG classifies intent into categories such as factoid, comparison, multi-hop, or out-of-scope. Comparison and multi-hop queries are decomposed into focused sub-queries so retrieval gathers evidence for each entity or reasoning step independently.

## Tool Routing and Self-Verification
After merging candidate chunks, the orchestrator runs a confidence gate and a citation verifier before returning a response. When top retrieval scores fall below a calibrated threshold or the intent is out-of-scope, the agent abstains rather than hallucinating an unsupported answer.

## Bounded Latency and Determinism
Production agent loops cap tool iterations, record per-step latencies, and emit structured traces so teams can audit why a specific sub-query or citation was chosen.
