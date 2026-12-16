"""Text normalisation helpers shared across modules."""
from __future__ import annotations

import re


def normalize(text: str) -> str:
    """Lower-case ``text`` and collapse runs of whitespace."""
    return re.sub(r"\s+", " ", text).strip().lower()


def word_overlap(needle: str, haystack: str) -> float:
    """Fraction of words of ``needle`` that also occur in ``haystack`` (0.0 to 1.0)."""
    words = normalize(needle).split()
    if not words:
        return 0.0
    source = set(normalize(haystack).split())
    return sum(w in source for w in words) / len(words)
