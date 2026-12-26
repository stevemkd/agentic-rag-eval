# RAG Evaluation Metrics and Regression Gates

## Retrieval Metrics
Recall@K measures the fraction of relevant source documents retrieved inside the top K results, making it the primary ceiling check for downstream generation. Mean Reciprocal Rank (MRR) rewards placing the first relevant document as close to rank 1 as possible. Normalized Discounted Cumulative Gain (NDCG@K) accounts for multiple relevant sources and applies logarithmic position discounting.

## Generation and Safety Metrics
Groundedness verifies that factual claims in the final answer are supported by retrieved context chunks rather than hallucinated parametric memory. Abstention accuracy measures whether the system refuses out-of-scope queries instead of fabricating plausible answers when evidence is absent.

## Continuous Evaluation in CI
Golden evaluation datasets should mix factoid questions, multi-hop queries, comparisons, and unanswerable prompts. Running eval gates inside GitHub Actions catches retrieval regressions whenever chunking parameters, embedding models, or ranking weights change.
