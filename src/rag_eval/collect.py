"""Collect papers from arXiv and extract their text."""
from __future__ import annotations

import io
import logging
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .io_utils import load_json, save_json

logger = logging.getLogger(__name__)


def _extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _result_to_paper(result: Any) -> Dict[str, str]:
    return {
        "id": result.get_short_id(),
        "title": result.title,
        "summary": result.summary,
        "pdf_url": result.pdf_url,
    }


def search_arxiv(query: str, max_results: int) -> List[Dict[str, str]]:
    """Search arXiv and return metadata for the best matches."""
    import arxiv

    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    return [_result_to_paper(r) for r in client.results(search)]


def fetch_by_ids(ids: Sequence[str]) -> List[Dict[str, str]]:
    """Fetch metadata for specific arXiv IDs (used to rebuild the corpus from a manifest)."""
    import arxiv

    client = arxiv.Client()
    return [_result_to_paper(r) for r in client.results(arxiv.Search(id_list=list(ids)))]


def download_corpus(
    papers: Sequence[Dict[str, str]],
    exclude_ids: Sequence[str] = (),
    pause_seconds: float = 3.0,
) -> List[Dict[str, str]]:
    """Download each PDF and attach its extracted text as ``full_text``.

    Papers whose download or text extraction fails are skipped with a warning
    rather than aborting the run.
    """
    corpus = []
    for paper in papers:
        if paper["id"] in exclude_ids:
            logger.info("Skipping excluded paper %s", paper["id"])
            continue
        try:
            with urllib.request.urlopen(paper["pdf_url"], timeout=60) as response:
                text = _extract_pdf_text(response.read())
        except Exception as exc:  # network and parsing errors both mean "skip this paper"
            logger.warning("Could not process %s: %s", paper["id"], exc)
            continue
        if len(text) < 2000:
            logger.warning("Paper %s produced almost no text; skipped", paper["id"])
            continue
        corpus.append({**paper, "full_text": text})
        logger.info("Collected %s (%d characters)", paper["id"], len(text))
        time.sleep(pause_seconds)  # be polite to arXiv
    return corpus


def write_manifest(corpus: Sequence[Dict[str, str]], path: str | Path) -> None:
    """Save id/title pairs so others can rebuild the corpus without redistributing full text."""
    save_json([{"id": p["id"], "title": p["title"]} for p in corpus], path)


def read_manifest_ids(path: str | Path) -> List[str]:
    """Read arXiv IDs from a manifest written by :func:`write_manifest`."""
    return [row["id"] for row in load_json(path)]
