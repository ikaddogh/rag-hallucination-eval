from rag_eval.evaluation.citations import check_citations, classify_quote, extract_quotes

P = ["The engine executes the graph deterministically in the game.", "Other passage about caching plans for reuse."]


def test_extract():
    found = extract_quotes('Quote: "executes the graph deterministically" [1]')
    assert found == [("executes the graph deterministically", 1)]


def test_classes():
    assert classify_quote("executes the graph deterministically", 1, P) == "exact_cited"
    assert classify_quote("executes the graph deterministically", 2, P) == "exact_other"
    assert classify_quote("totally invented sentence here", 1, P) == "not_found"
    assert classify_quote("anything", 9, P) == "invalid_passage"
    assert classify_quote("The engine executes the graphs deterministically in the game", 1, P, 0.7) == "near_cited"


def test_summary():
    answers = [{"model_answer": 'Quote: "caching plans for reuse" [2]', "retrieved": [{"text": t} for t in P]},
               {"model_answer": "no quote", "retrieved": []}]
    s = check_citations(answers)
    assert s["total_quotes"] == 1 and s["answers_with_quotes"] == 1 and s["exact_cited"] == 1
