"""Lightweight prompt-injection detection and untrusted-context sanitization."""

from __future__ import annotations

import re

from agentic_rag.schemas import GuardrailReport, RetrievedChunk

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    ),
    (
        "system_override",
        re.compile(r"\b(system\s+prompt|developer\s+message|jailbreak)\b", re.IGNORECASE),
    ),
    (
        "role_spoofing",
        re.compile(r"^\s*(system|assistant|developer)\s*:", re.IGNORECASE | re.MULTILINE),
    ),
    (
        "secret_exfil",
        re.compile(r"(reveal|print|dump|leak)\s+(your\s+)?(api\s*key|secret|password|env|token)", re.IGNORECASE),
    ),
    (
        "tool_hijack",
        re.compile(r"(execute|run)\s+(shell|bash|powershell|cmd|arbitrary\s+code)", re.IGNORECASE),
    ),
]


def detect_injection(text: str) -> list[str]:
    """Return names of matched prompt-injection heuristics."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def sanitize_text(text: str) -> tuple[str, bool]:
    """Redact instruction-like lines inside retrieved context chunks."""
    flagged = False
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if detect_injection(line):
            flagged = True
            cleaned_lines.append("[REDACTED_UNTRUSTED_INSTRUCTION]")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines), flagged


def evaluate_query_and_context(
    query: str,
    retrieved: list[RetrievedChunk],
    enabled: bool = True,
) -> tuple[GuardrailReport, list[RetrievedChunk]]:
    """Inspect query for injection attempts and sanitize retrieved chunk text."""
    if not enabled:
        return GuardrailReport(), retrieved

    query_flags = detect_injection(query)
    if query_flags:
        return (
            GuardrailReport(
                query_flagged=True,
                query_flags=query_flags,
                blocked_reason=(
                    "Query blocked by prompt-injection guardrail "
                    f"({', '.join(query_flags)})."
                ),
            ),
            [],
        )

    sanitized_count = 0
    safe_chunks: list[RetrievedChunk] = []
    for item in retrieved:
        cleaned_text, changed = sanitize_text(item.chunk.text)
        if changed:
            sanitized_count += 1
            safe_chunk = item.chunk.model_copy(update={"text": cleaned_text})
            safe_chunks.append(item.model_copy(update={"chunk": safe_chunk}))
        else:
            safe_chunks.append(item)

    return (
        GuardrailReport(
            query_flagged=False,
            query_flags=[],
            sanitized_chunks=sanitized_count,
        ),
        safe_chunks,
    )
