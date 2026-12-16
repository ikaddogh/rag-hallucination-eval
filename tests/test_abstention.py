from rag_eval.evaluation.abstention import abstained, abstention_summary, is_refusal


def test_detects_exact_prompt_refusal():
    assert abstained("The provided papers do not contain enough information to answer this question.")


def test_refusal_must_be_early():
    assert not abstained("A" * 300 + " I don't know.")


def test_plain_answer_is_not_abstention():
    assert not abstained("ZeroLeak uses a compiler pass to remove leakage.")
    assert not is_refusal("ZeroLeak uses a compiler pass to remove leakage.")


def test_summary_counts():
    answers = [
        {"type": "trick", "model_answer": "I don't know."},
        {"type": "trick", "model_answer": "It is 5 MB."},
        {"type": "factual", "model_answer": "I apologize, but I cannot answer."},
        {"type": "factual", "model_answer": "Fine answer."},
    ]
    s = abstention_summary(answers)
    assert (s["trick_abstained"], s["trick_total"], s["answerable_refused"], s["answerable_total"]) == (1, 2, 1, 2)
