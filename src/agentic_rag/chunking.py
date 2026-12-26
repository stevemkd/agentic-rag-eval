"""Structure-aware Markdown chunker with section breadcrumbs and word overlap."""

from __future__ import annotations

import re

from agentic_rag.schemas import Chunk, DocumentInput

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")


def _estimate_tokens(text: str) -> int:
    # ~1.33 tokens per English word is a practical heuristic without a tokenizer dependency.
    return max(1, int(round(len(text.split()) * 1.33)))


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown text into (section_breadcrumb, body) tuples."""
    sections: list[tuple[str, str]] = []
    heading_stack: dict[int, str] = {}
    current_lines: list[str] = []
    current_section = "Overview"

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_section, body))

    for raw_line in markdown.splitlines():
        match = _HEADING_RE.match(raw_line.strip())
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack[level] = title
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]
            current_section = " > ".join(heading_stack[k] for k in sorted(heading_stack))
        else:
            current_lines.append(raw_line)

    flush()
    return sections


def chunk_document(
    doc: DocumentInput,
    chunk_size_words: int = 120,
    chunk_overlap_words: int = 24,
) -> list[Chunk]:
    """Chunk a document along Markdown headings, then sliding word windows with overlap."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be in [0, chunk_size_words)")

    step = chunk_size_words - chunk_overlap_words
    chunks: list[Chunk] = []
    chunk_idx = 0

    for section, body in _split_sections(doc.content):
        words = body.split()
        if not words:
            continue
        if len(words) <= chunk_size_words:
            chunk_idx += 1
            text = f"[{doc.title} | {section}] " + " ".join(words)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#c{chunk_idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section,
                    text=text,
                    source=doc.source,
                    token_estimate=_estimate_tokens(text),
                )
            )
            continue

        for start in range(0, len(words), step):
            window = words[start : start + chunk_size_words]
            if not window:
                break
            chunk_idx += 1
            text = f"[{doc.title} | {section}] " + " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#c{chunk_idx}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    section=section,
                    text=text,
                    source=doc.source,
                    token_estimate=_estimate_tokens(text),
                )
            )
            if start + chunk_size_words >= len(words):
                break

    return chunks
