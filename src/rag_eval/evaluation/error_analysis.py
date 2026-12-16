"""Relate answer correctness to whether retrieval surfaced the needed paper(s)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Sequence


def coverage(retrieved: Sequence[Dict[str, Any]], needed_ids: Sequence[str]) -> str:
    """Return ``all``, ``some`` or ``none`` according to how many needed papers were retrieved."""
    got = {r["paper_id"] for r in retrieved}
    hits = sum(pid in got for pid in needed_ids)
    if hits == len(needed_ids) and needed_ids:
        return "all"
    return "some" if hits else "none"


def error_table(
    questions: Sequence[Dict[str, Any]],
    answers: Sequence[Dict[str, Any]],
    labels: Sequence[str],
) -> Dict[tuple, Counter]:
    """Count correctness labels per (question type, coverage) cell.

    ``questions`` must carry ``needed_ids``; ``labels`` holds one c/p/w label per question.
    """
    table: Dict[tuple, Counter] = {}
    for q, a, label in zip(questions, answers, labels):
        key = (q["type"], coverage(a.get("retrieved", []), q["needed_ids"]))
        table.setdefault(key, Counter())[label] += 1
    return table
