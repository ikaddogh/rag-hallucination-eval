import pytest

from rag_eval.chunking import chunk_papers


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_papers([], chunk_size=100, overlap=100)
