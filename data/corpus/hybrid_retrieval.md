# Hybrid Retrieval and Reciprocal Rank Fusion

## Why Single Retrievers Miss Results
Sparse lexical retrieval such as BM25 excels on exact identifiers, error codes, product SKUs, and rare acronyms, but it misses paraphrases and morphological variations when query terms differ from document wording. Dense or subword vector retrieval captures semantic similarity and fuzzy overlap, yet it can rank topically related passages ahead of exact-match specifications.

## Reciprocal Rank Fusion (RRF)
Reciprocal Rank Fusion combines multiple ranked lists without requiring fragile score calibration across incompatible scales. For each candidate chunk d, RRF sums 1 / (k + rank_i(d)) across each retrieval leg, where k is typically set to 60 to dampen outlier rankings while preserving top-position consensus.

## Production Recommendations
Always index section headings alongside chunk text so metadata strengthens both lexical and vector legs. Pair hybrid retrieval with confidence thresholding and optional cross-encoder reranking before passing passages to a language model.
