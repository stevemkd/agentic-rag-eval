"""Hybrid retrieval engine combining BM25, TF-IDF cosine vectors, and RRF fusion."""

from __future__ import annotations

import math
import re
from collections import Counter

from agentic_rag.schemas import Chunk, RetrievalMode, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "into", "is", "it", "its", "of", "on", "or",
    "should", "so", "such", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "us", "vs", "was", "we", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light stopword removal and stemming."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip("._-")
        if not cleaned or cleaned in _STOPWORDS or len(cleaned) < 2:
            continue
        # Light suffix normalization keeps lexical matching crisp without external NLP libs.
        if len(cleaned) > 5 and cleaned.endswith("ing"):
            cleaned = cleaned[:-3]
        elif len(cleaned) > 4 and cleaned.endswith("ed"):
            cleaned = cleaned[:-2]
        elif len(cleaned) > 4 and cleaned.endswith("es"):
            cleaned = cleaned[:-2]
        elif len(cleaned) > 3 and cleaned.endswith("s") and not cleaned.endswith("ss"):
            cleaned = cleaned[:-1]
        tokens.append(cleaned)
    return tokens


def _char_ngrams(text: str, n: int = 3) -> list[str]:
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < n:
        return [compact] if compact else []
    return [compact[i : i + n] for i in range(0, len(compact) - n + 1)]


class HybridIndex:
    """In-memory hybrid index supporting BM25, TF-IDF cosine vectors, and RRF fusion.

    The vector leg combines word TF-IDF with character 3-gram features so fuzzy
    technical terms (e.g., `chunk` / `chunking`, `observ` / `observability`) still match.
    """

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self._chunks: list[Chunk] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._bm25_idf: dict[str, float] = {}
        self._vec_idf: dict[str, float] = {}
        self._vec_norms: list[float] = []
        self._doc_vec_tf: list[Counter[str]] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add_chunks(self, new_chunks: list[Chunk]) -> None:
        existing_ids = {c.chunk_id for c in self._chunks}
        for chunk in new_chunks:
            if chunk.chunk_id in existing_ids:
                idx = next(i for i, c in enumerate(self._chunks) if c.chunk_id == chunk.chunk_id)
                self._chunks[idx] = chunk
            else:
                self._chunks.append(chunk)
                existing_ids.add(chunk.chunk_id)
        self._rebuild()

    def clear(self) -> None:
        self._chunks.clear()
        self._rebuild()

    def _rebuild(self) -> None:
        n_docs = len(self._chunks)
        self._doc_tokens = []
        self._doc_tf = []
        self._doc_lengths = []
        self._doc_vec_tf = []
        self._bm25_idf = {}
        self._vec_idf = {}
        self._vec_norms = []

        if n_docs == 0:
            self._avgdl = 0.0
            return

        bm25_df: Counter[str] = Counter()
        vec_df: Counter[str] = Counter()

        for chunk in self._chunks:
            toks = tokenize(chunk.text)
            tf = Counter(toks)
            self._doc_tokens.append(toks)
            self._doc_tf.append(tf)
            self._doc_lengths.append(len(toks))
            for term in tf:
                bm25_df[term] += 1

            vec_features = Counter(toks)
            for ng in _char_ngrams(chunk.text, n=3):
                vec_features[f"#{ng}"] += 0.35
            self._doc_vec_tf.append(vec_features)
            for feat in vec_features:
                vec_df[feat] += 1

        self._avgdl = sum(self._doc_lengths) / n_docs

        for term, df in bm25_df.items():
            # BM25+ smoothed IDF avoids negative values on small corpora.
            self._bm25_idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

        for feat, df in vec_df.items():
            self._vec_idf[feat] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0

        for tf in self._doc_vec_tf:
            norm_sq = 0.0
            for feat, count in tf.items():
                weight = (1.0 + math.log(count)) * self._vec_idf[feat] if count > 0 else 0.0
                norm_sq += weight * weight
            self._vec_norms.append(math.sqrt(norm_sq) or 1.0)

    def _score_bm25(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores = [0.0] * len(self._chunks)
        if not query_tokens or not self._chunks:
            return scores
        for i, tf in enumerate(self._doc_tf):
            dl = self._doc_lengths[i]
            score = 0.0
            for q in query_tokens:
                freq = tf.get(q, 0)
                if freq == 0:
                    continue
                idf = self._bm25_idf.get(q, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / (self._avgdl or 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            scores[i] = score
        return scores

    def _score_vector(self, query: str, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self._chunks)
        if not self._chunks or (not query_tokens and not query.strip()):
            return scores

        q_feats: Counter[str] = Counter(query_tokens)
        for ng in _char_ngrams(query, n=3):
            q_feats[f"#{ng}"] += 0.35

        q_weights: dict[str, float] = {}
        q_norm_sq = 0.0
        for feat, count in q_feats.items():
            idf = self._vec_idf.get(feat)
            if idf is None:
                continue
            weight = (1.0 + math.log(count)) * idf
            q_weights[feat] = weight
            q_norm_sq += weight * weight

        if q_norm_sq == 0.0:
            return scores
        q_norm = math.sqrt(q_norm_sq)

        for i, doc_tf in enumerate(self._doc_vec_tf):
            dot = 0.0
            for feat, qw in q_weights.items():
                dfreq = doc_tf.get(feat, 0.0)
                if dfreq > 0:
                    dw = (1.0 + math.log(dfreq)) * self._vec_idf[feat]
                    dot += qw * dw
            scores[i] = dot / (q_norm * self._vec_norms[i])
        return scores

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = "hybrid_rrf",
    ) -> list[RetrievedChunk]:
        if not self._chunks or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        bm25_scores = self._score_bm25(query_tokens)
        vec_scores = self._score_vector(query, query_tokens)

        n = len(self._chunks)
        if mode == "bm25":
            ranked = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
            final_scores = bm25_scores
        elif mode == "vector":
            ranked = sorted(range(n), key=lambda i: vec_scores[i], reverse=True)
            final_scores = vec_scores
        else:
            bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
            vec_order = sorted(range(n), key=lambda i: vec_scores[i], reverse=True)
            bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
            vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}
            max_bm25 = max(bm25_scores) or 1.0

            rrf_scores = [0.0] * n
            for i in range(n):
                if bm25_scores[i] == 0.0 and vec_scores[i] == 0.0:
                    continue
                rrf = (1.0 / (self.rrf_k + bm25_rank[i])) + (1.0 / (self.rrf_k + vec_rank[i]))
                # Scale smoothly into [0, 1] using signal magnitude so abstention thresholding works.
                signal = 0.55 * vec_scores[i] + 0.45 * (bm25_scores[i] / max_bm25)
                rrf_scores[i] = round(rrf * 30.0 * (0.4 + 0.6 * signal), 6)

            ranked = sorted(range(n), key=lambda i: rrf_scores[i], reverse=True)
            final_scores = rrf_scores

        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(ranked[:top_k], start=1):
            if final_scores[idx] <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=round(float(final_scores[idx]), 4),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    vector_score=round(float(vec_scores[idx]), 4),
                    rank=rank,
                )
            )
        return results
