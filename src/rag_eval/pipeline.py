"""Run the three configurations over a question set."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

from .llm import Generator
from .prompts import build_prompt
from .retrieval import VectorIndex

logger = logging.getLogger(__name__)

RETRIEVED_FIELDS = ("paper_id", "paper_title", "score", "text")


def answer_question(
    config: str,
    question: Dict[str, Any],
    generate: Generator,
    index: VectorIndex | None,
    top_k: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """Answer one question under one configuration.

    Args:
        config: ``"baseline"``, ``"rag"`` or ``"rag_prompting"``.
        question: A question dictionary with ``question`` and ``type`` keys.
        generate: Callable producing the model reply.
        index: Vector index; required for the two retrieval configurations.
        top_k: Number of passages to retrieve.
        max_new_tokens: Generation budget.
    """
    passages: List[Dict[str, Any]] = []
    if config != "baseline":
        if index is None:
            raise ValueError(f"Configuration '{config}' needs a vector index")
        passages = index.retrieve(question["question"], k=top_k)
    prompt = build_prompt(config, question["question"], passages)
    record: Dict[str, Any] = {
        "question": question["question"],
        "type": question["type"],
        "model_answer": generate(prompt, max_new_tokens).strip(),
    }
    if passages:
        record["retrieved"] = [{k: p[k] for k in RETRIEVED_FIELDS} for p in passages]
    return record


def run_configuration(
    config: str,
    questions: Sequence[Dict[str, Any]],
    generate: Generator,
    index: VectorIndex | None,
    top_k: int,
    max_new_tokens: int,
) -> List[Dict[str, Any]]:
    """Answer every question under one configuration, logging progress."""
    results = []
    for i, q in enumerate(questions, start=1):
        results.append(answer_question(config, q, generate, index, top_k, max_new_tokens))
        logger.info("[%s] %d/%d (%s) done", config, i, len(questions), q["type"])
    return results
