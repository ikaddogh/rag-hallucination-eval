"""Helpers for building and checking the evaluation question set."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence

from .text_utils import normalize, word_overlap

BAD_PHRASES = (
    "author", "affiliation", "what year", "title of",
    "the paper", "this paper", "the excerpt", "the proposed approach",
)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse the outermost ``{...}`` object in ``text``; return None if there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def overlap_ok(excerpt: str, source: str, threshold: float = 0.9) -> bool:
    """True if ``excerpt`` appears in ``source`` verbatim or with word overlap >= threshold."""
    if normalize(excerpt) in normalize(source):
        return True
    return len(normalize(excerpt).split()) > 5 and word_overlap(excerpt, source) >= threshold


def good_question(text: str) -> bool:
    """Reject questions that are not self-contained or that ask about metadata."""
    t = text.strip().lower()
    return t.endswith("?") and not any(b in t for b in BAD_PHRASES)


def corpus_mentions(corpus_text: Sequence[str], keywords: Sequence[str]) -> bool:
    """Check whether any paper mentions any keyword (used to verify trick questions)."""
    blob = " ".join(normalize(t) for t in corpus_text)
    return any(k.lower() in blob for k in keywords)
