
from rag_eval.chunking import chunk_papers, clean_text


def test_clean_text_drops_late_reference_list():
    text = "body " * 100 + "References " + "[1] x " * 10
    assert "References" not in clean_text(text)


def test_clean_text_keeps_early_word_references():
    text = "References are discussed here. " + "body " * 200
    assert clean_text(text).startswith("References are")


def test_chunks_overlap_and_metadata(papers):
    chunks = chunk_papers(papers, chunk_size=300, overlap=100, min_chars=50)
    assert {c["paper_id"] for c in chunks} == {"p1", "p2"}
    first = [c for c in chunks if c["paper_id"] == "p1"]
    assert first[0]["text"][-100:] == first[1]["text"][:100]
    assert all(len(c["text"]) <= 300 for c in chunks)


def test_short_tail_is_discarded():
    paper = [{"id": "a", "title": "A", "full_text": "x" * 1050}]
    chunks = chunk_papers(paper, 1000, 200, 200)
    assert len(chunks) == 2
    assert len(chunk_papers(paper, 1000, 200, 300)) == 1
