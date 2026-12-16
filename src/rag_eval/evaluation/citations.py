"""Check that quotes in RAG + Prompting answers really occur in the cited passages."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from ..text_utils import normalize, word_overlap

QUOTE_RE = re.compile(r'"([^"]{8,}?)"\s*\[(\d+)\]')


def extract_quotes(answer: str) -> List[tuple[str, int]]:
    """Return ``(quote, passage_number)`` pairs written as ``"..." [n]``."""
    return [(m.group(1), int(m.group(2))) for m in QUOTE_RE.finditer(answer)]


def classify_quote(quote: str, number: int, passages: Sequence[str], near_threshold: float = 0.9) -> str:
    """Classify one quote.

    Returns one of ``invalid_passage``, ``exact_cited``, ``near_cited``,
    ``exact_other`` or ``not_found``.
    """
    if not 1 <= number <= len(passages):
        return "invalid_passage"
    nq = normalize(quote)
    cited = passages[number - 1]
    if nq in normalize(cited):
        return "exact_cited"
    if len(nq.split()) > 5 and word_overlap(quote, cited) >= near_threshold:
        return "near_cited"
    if any(nq in normalize(p) for p in passages):
        return "exact_other"
    return "not_found"


def check_citations(answers: Sequence[Dict[str, Any]], near_threshold: float = 0.9) -> Dict[str, Any]:
    """Classify every quote across an answer list and summarise the counts."""
    counts = {k: 0 for k in ("exact_cited", "near_cited", "exact_other", "not_found", "invalid_passage")}
    answers_with_quotes = 0
    for a in answers:
        quotes = extract_quotes(a["model_answer"])
        answers_with_quotes += bool(quotes)
        passages = [r["text"] for r in a.get("retrieved", [])]
        for quote, number in quotes:
            counts[classify_quote(quote, number, passages, near_threshold)] += 1
    total = sum(counts.values())
    return {"total_quotes": total, "answers_with_quotes": answers_with_quotes, **counts}
