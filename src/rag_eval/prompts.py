# ruff: noqa: E501  (prompt wording is part of the method and must not be wrapped)
"""The three prompt templates used in the experiments (wording is part of the method)."""
from __future__ import annotations

from typing import Any, Dict, Sequence

BASELINE_TEMPLATE = "Answer the following question as accurately as you can:\n\n{question}"

RAG_TEMPLATE = """Use the following context to answer the question.

Context:
{context}

Question: {question}

Answer:"""

RAG_PROMPTING_TEMPLATE = """You are a careful research assistant. Answer the question using ONLY the numbered context passages below. Do not use any outside knowledge.

Rules:
1. Base every statement on the context passages.
2. Support your answer with one short quote copied word for word from a passage, and give the passage number, like this: Quote: "..." [2]
3. If the context does not contain enough information to answer the question, reply with exactly: "The provided papers do not contain enough information to answer this question." and nothing else.

Context:
{context}

Question: {question}

Answer:"""

CONFIG_NAMES = ("baseline", "rag", "rag_prompting")


def format_context(passages: Sequence[Dict[str, Any]]) -> str:
    """Number the passages ``[1]``, ``[2]``, ... and join them with blank lines."""
    return "\n\n".join(f"[{i + 1}] {p['text']}" for i, p in enumerate(passages))


def build_prompt(config: str, question: str, passages: Sequence[Dict[str, Any]] = ()) -> str:
    """Build the prompt for one configuration.

    Raises:
        ValueError: If ``config`` is unknown.
    """
    if config == "baseline":
        return BASELINE_TEMPLATE.format(question=question)
    if config == "rag":
        return RAG_TEMPLATE.format(context=format_context(passages), question=question)
    if config == "rag_prompting":
        return RAG_PROMPTING_TEMPLATE.format(context=format_context(passages), question=question)
    raise ValueError(f"Unknown configuration '{config}'; expected one of {CONFIG_NAMES}")
