import pytest

from rag_eval.chunking import chunk_papers
from rag_eval.retrieval import VectorIndex


def test_retrieves_relevant_paper_first(embedder, papers):
    index = VectorIndex(chunk_papers(papers, 300, 50, 50), embedder)
    hits = index.retrieve("How does AgentReuse cache plans for agents?", k=3)
    assert hits[0]["paper_id"] == "p2"
    assert hits[0]["score"] >= hits[-1]["score"]


def test_k_larger_than_index_is_clamped(embedder, papers):
    chunks = chunk_papers(papers, 300, 50, 50)
    assert len(VectorIndex(chunks, embedder).retrieve("x", k=10_000)) == len(chunks)


def test_empty_index_rejected(embedder):
    with pytest.raises(ValueError):
        VectorIndex([], embedder)
