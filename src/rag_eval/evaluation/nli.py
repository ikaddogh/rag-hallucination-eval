"""Sentence-level hallucination check with a natural-language-inference model."""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Sequence

from .abstention import is_refusal

logger = logging.getLogger(__name__)

#: Maps (premises, hypothesis) to one boolean per premise: does the premise entail the hypothesis?
EntailFn = Callable[[Sequence[str], str], List[bool]]


def claim_sentences(text: str, min_words: int = 6) -> List[str]:
    """Split an answer into checkable claims.

    ``Quote:`` lines and ``[n]`` citation markers are removed because a verbatim
    quote is trivially entailed by the passage it was copied from.
    """
    text = "\n".join(line for line in text.split("\n") if not line.strip().lower().startswith("quote:"))
    text = re.sub(r"\[\d+\]", "", text)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in sentences if len(s.split()) >= min_words]


class RobertaMnliEntailer:
    """Entailment scorer using ``roberta-large-mnli`` (loaded lazily)."""

    def __init__(self, model_name: str = "roberta-large-mnli") -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = self.model.config.id2label
        self.entail_id = next(i for i, lab in labels.items() if lab.lower() == "entailment")

    def __call__(self, premises: Sequence[str], hypothesis: str) -> List[bool]:
        enc = self.tokenizer(
            list(premises), [hypothesis] * len(premises),
            return_tensors="pt", truncation=True, max_length=512, padding=True,
        ).to(self.device)
        with self._torch.no_grad():
            logits = self.model(**enc).logits
        return (logits.argmax(dim=-1) == self.entail_id).cpu().tolist()


def check_answer(
    answer: Dict[str, Any],
    entails: EntailFn,
    passages: Sequence[str],
    min_words: int = 6,
    supported_fraction: float = 0.5,
    window: int = 200,
) -> Dict[str, Any]:
    """Score one answer.

    Trick questions are scored directly (abstaining is correct). For other
    questions a sentence is supported when at least one passage entails it, and
    the answer is flagged when fewer than ``supported_fraction`` of its claims are supported.
    """
    base = {k: answer[k] for k in ("question", "type", "model_answer")}
    refused = is_refusal(answer["model_answer"], window)
    if answer["type"] == "trick":
        return {**base, "refused": refused, "hallucinated": not refused, "supported_frac": None}
    sentences = claim_sentences(answer["model_answer"], min_words)
    if refused and not sentences:
        return {**base, "refused": True, "hallucinated": None, "supported_frac": None}
    supported = sum(any(entails(passages, s)) for s in sentences)
    frac = supported / max(len(sentences), 1)
    return {
        **base, "refused": refused, "hallucinated": frac < supported_fraction,
        "supported_frac": round(frac, 2), "n_claims": len(sentences),
    }


def evaluate_configuration(
    answers: Sequence[Dict[str, Any]],
    entails: EntailFn,
    retrieve_fn: Callable[[str], List[str]] | None = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Run :func:`check_answer` over a list of answers.

    Answers carrying ``retrieved`` passages are checked against those. Baseline
    answers (no retrieval) are checked against passages fetched with ``retrieve_fn``
    for each answer's question.
    """
    rows = []
    for a in answers:
        if "retrieved" in a:
            passages = [r["text"] for r in a["retrieved"]]
        elif retrieve_fn is not None:
            passages = retrieve_fn(a["question"])
        else:
            raise ValueError("Baseline answers need retrieve_fn to find checking passages")
        rows.append(check_answer(a, entails, passages, **kwargs))
    return rows


def nli_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Count flagged answers among non-refused answerable questions."""
    answerable = [r for r in rows if r["type"] != "trick" and r["hallucinated"] is not None]
    return {
        "answerable_checked": len(answerable),
        "answerable_flagged": sum(bool(r["hallucinated"]) for r in answerable),
        "trick_hallucinated": sum(bool(r["hallucinated"]) for r in rows if r["type"] == "trick"),
    }
