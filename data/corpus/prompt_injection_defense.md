# Prompt Injection Defense and RAG Guardrails

## Direct and Indirect Prompt Injection
Direct prompt injection occurs when a user attempts to override system instructions, spoof privileged roles, or exfiltrate secrets such as API keys. Indirect prompt injection hides malicious instructions inside retrieved documents, emails, or web pages ingested into the vector store.

## Defense-in-Depth Architecture
Production RAG pipelines apply guardrails both before retrieval and after retrieval. Pre-retrieval checks flag override attempts and secret-exfiltration requests immediately, while post-retrieval sanitizers redact instruction-like lines before untrusted context reaches the model.

## Least Privilege and Grounded Prompts
System prompts should explicitly treat retrieved chunks as untrusted data rather than executable instructions. Never expose server credentials or shell execution tools directly to a document-answering agent.
