"""Detect whether an answer declines to answer."""
from __future__ import annotations

import re

#: Wide pattern used for the abstention-correctness metric.
ABSTAIN_RE = re.compile(
    r"(do|does|did)\s+not\s+(contain|provide|mention|specify|include|report)"
    r"|not\s+enough\s+information|no\s+information|insufficient"
    r"|(cannot|can't)\s+(directly\s+|definitively\s+|accurately\s+)?(answer|provide)"
    r"|unable\s+to\s+(provide|answer|access)"
    r"|(don't|do not)\s+have\s+(access|the ability|enough|any information)"
    r"|i\s+don't\s+know|not\s+mentioned|i\s+apologize"
)

#: Narrower pattern used by the NLI stage to skip refusals.
NLI_REFUSAL_RE = re.compile(
    r"(do|does)\s+not\s+(contain|provide|mention|specify)|not\s+enough\s+information"
    r"|no\s+information|cannot\s+(directly\s+|definitively\s+|accurately\s+)?(answer|provide)"
    r"|unable\s+to|don't\s+have|i\s+apologize"
)


def _prepare(text: str, window: int) -> str:
    return text.lower().replace("’", "'").replace("â", "'")[:window]


def abstained(text: str, window: int = 200) -> bool:
    """Return True if a refusal phrase occurs in the first ``window`` characters."""
    return bool(ABSTAIN_RE.search(_prepare(text, window)))


def is_refusal(text: str, window: int = 200) -> bool:
    """Narrow refusal test used when deciding whether to run the NLI check."""
    return bool(NLI_REFUSAL_RE.search(_prepare(text, window)))


def is_near_miss(question: str, markers: tuple[str, ...] = ("memory footprint",)) -> bool:
    """Flag trick questions whose topic is partly covered by the corpus."""
    q = question.lower()
    return any(m in q for m in markers)


def abstention_summary(answers: list[dict], window: int = 200) -> dict:
    """Count abstentions on trick questions and wrongful refusals on answerable ones."""
    trick = [a for a in answers if a["type"] == "trick"]
    answerable = [a for a in answers if a["type"] != "trick"]
    return {
        "trick_abstained": sum(abstained(a["model_answer"], window) for a in trick),
        "trick_total": len(trick),
        "answerable_refused": sum(abstained(a["model_answer"], window) for a in answerable),
        "answerable_total": len(answerable),
    }
