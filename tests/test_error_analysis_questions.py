from rag_eval.evaluation.error_analysis import coverage, error_table
from rag_eval.questions import extract_json, good_question, overlap_ok


def test_coverage():
    r = [{"paper_id": "a"}, {"paper_id": "b"}]
    assert coverage(r, ["a"]) == "all" and coverage(r, ["a", "z"]) == "some" and coverage(r, ["z"]) == "none"


def test_error_table():
    qs = [{"type": "factual", "needed_ids": ["a"]}, {"type": "synthesis", "needed_ids": ["a", "z"]}]
    ans = [{"retrieved": [{"paper_id": "a"}]}] * 2
    t = error_table(qs, ans, ["c", "p"])
    assert t[("factual", "all")]["c"] == 1 and t[("synthesis", "some")]["p"] == 1


def test_extract_json():
    assert extract_json('noise {"a": 1} tail') == {"a": 1}
    assert extract_json("no braces") is None
    assert extract_json("{broken") is None


def test_overlap_and_question_filter():
    assert overlap_ok("the quick brown fox jumps over", "The quick  brown fox jumps over the dog")
    assert not overlap_ok("completely different words appear here today", "nothing in common")
    assert good_question("What does ZeroLeak remove?")
    assert not good_question("Who are the authors of the paper?")
    assert not good_question("No question mark")
