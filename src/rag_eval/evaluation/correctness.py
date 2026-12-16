"""Blind answer-correctness scoring with a resumable annotation loop."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

from ..io_utils import load_json, save_json

logger = logging.getLogger(__name__)

LABELS = {"c": 1.0, "p": 0.5, "w": 0.0}


def blind_order(question_index: int, config_names: Sequence[str], seed: int = 0) -> List[str]:
    """Return a reproducible random order of configurations for one question."""
    order = list(config_names)
    random.Random(seed * 100003 + question_index).shuffle(order)
    return order


def score_questions(
    questions: Sequence[Dict[str, Any]],
    answers: Dict[str, Sequence[Dict[str, Any]]],
    ask: Callable[[str], str],
    store: str | Path,
    seed: int = 0,
) -> Dict[str, Dict[str, str]]:
    """Collect blind c/p/w labels, resuming from ``store`` if it already exists.

    Args:
        questions: Answerable questions, each with ``question`` and ``reference`` keys.
        answers: Mapping configuration name -> answer list aligned with ``questions``.
        ask: Callable that shows a prompt and returns the annotator's label (``c``, ``p``, ``w``).
        store: JSON path where labels are saved after every question.
        seed: Seed for the hidden answer order.
    """
    store = Path(store)
    scores: Dict[str, Dict[str, str]] = load_json(store) if store.exists() else {}
    for i, q in enumerate(questions):
        key = str(i)
        if key in scores:
            continue
        order = blind_order(i, list(answers), seed)
        shown = "\n".join(
            f"[{chr(65 + j)}] {answers[name][i]['model_answer']}" for j, name in enumerate(order)
        )
        labels: Dict[str, str] = {}
        for j, name in enumerate(order):
            reply = ""
            while reply not in LABELS:
                header = f"Q: {q['question']}\nReference: {q['reference']}\n{shown}\n"
                prompt = f"{header}Label {chr(65 + j)} (c/p/w): "
                reply = ask(prompt).strip().lower()
            labels[name] = reply
        scores[key] = labels
        save_json(scores, store)
    return scores


def correctness_summary(scores: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    """Per configuration: label counts and the weighted score (correct=1, partial=0.5, wrong=0)."""
    summary: Dict[str, Dict[str, float]] = {}
    for per_question in scores.values():
        for name, label in per_question.items():
            row = summary.setdefault(name, {"c": 0, "p": 0, "w": 0})
            row[label] += 1
    for row in summary.values():
        n = row["c"] + row["p"] + row["w"]
        row["weighted_pct"] = round(100 * (row["c"] + 0.5 * row["p"]) / n, 1) if n else 0.0
    return summary
