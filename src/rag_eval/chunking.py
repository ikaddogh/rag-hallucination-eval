"""Cleaning and splitting of paper text into overlapping passages."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

Chunk = Dict[str, str]


def clean_text(text: str) -> str:
    """Collapse whitespace and drop the reference list when it sits in the last 40% of the text."""
    text = re.sub(r"\s+", " ", text)
    cut = text.lower().rfind("references")
    if cut > len(text) * 0.6:
        text = text[:cut]
    return text


def chunk_papers(
    papers: Sequence[Dict[str, str]],
    chunk_size: int = 1000,
    overlap: int = 200,
    min_chars: int = 200,
) -> List[Chunk]:
    """Split every paper into overlapping character windows.

    Args:
        papers: Dictionaries with ``id``, ``title`` and ``full_text`` keys.
        chunk_size: Window length in characters.
        overlap: Characters shared by consecutive windows.
        min_chars: Windows of at most this length are discarded.

    Returns:
        A list of dictionaries with ``paper_id``, ``paper_title`` and ``text``.

    Raises:
        ValueError: If ``overlap`` is not smaller than ``chunk_size``.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: List[Chunk] = []
    step = chunk_size - overlap
    for paper in papers:
        text = clean_text(paper["full_text"])
        for start in range(0, len(text), step):
            piece = text[start:start + chunk_size]
            if len(piece) > min_chars:
                chunks.append({"paper_id": paper["id"], "paper_title": paper["title"], "text": piece})
    return chunks
