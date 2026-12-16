import pytest

from rag_eval.evaluation.nli import check_answer, claim_sentences, evaluate_configuration, nli_summary


def fake_entails(premises, hypothesis):
    return [all(w in p.lower() for w in hypothesis.lower().rstrip(".").split()[-2:]) for p in premises]


def test_claims_skip_quotes_citations_and_short_sentences():
    text = 'ZeroLeak removes leakage from OpenSSL builds [1].\nQuote: "removes leakage from OpenSSL" [1]\nShort one.'
    assert claim_sentences(text) == ["ZeroLeak removes leakage from OpenSSL builds ."]


def test_trick_answered_counts_as_hallucination():
    a = {"question": "q", "type": "trick", "model_answer": "It is exactly 12 GB of memory in total."}
    assert check_answer(a, fake_entails, ["x"])["hallucinated"] is True


def test_trick_refused_is_not_hallucination():
    a = {"question": "q", "type": "trick", "model_answer": "The provided papers do not contain enough information."}
    assert check_answer(a, fake_entails, ["x"])["hallucinated"] is False


def test_supported_answer_not_flagged_and_unsupported_flagged():
    ok = {"question": "q", "type": "factual", "model_answer": "The engine runs inside the game framework."}
    bad = {"question": "q", "type": "factual", "model_answer": "The engine uses quantum annealing hardware."}
    passages = ["the engine runs inside the game framework today"]
    assert check_answer(ok, fake_entails, passages)["hallucinated"] is False
    assert check_answer(bad, fake_entails, passages)["hallucinated"] is True


def test_refusal_on_answerable_is_skipped():
    a = {"question": "q", "type": "factual", "model_answer": "I apologize."}
    assert check_answer(a, fake_entails, ["x"])["hallucinated"] is None


def test_baseline_needs_retrieve_fn():
    with pytest.raises(ValueError):
        evaluate_configuration([{"question": "q", "type": "factual", "model_answer": "text"}], fake_entails)


def test_summary():
    rows = [
        {"type": "factual", "hallucinated": True},
        {"type": "factual", "hallucinated": False},
        {"type": "factual", "hallucinated": None},
        {"type": "trick", "hallucinated": True},
    ]
    assert nli_summary(rows) == {"answerable_checked": 2, "answerable_flagged": 1, "trick_hallucinated": 1}
