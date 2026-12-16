from rag_eval.evaluation.correctness import blind_order, correctness_summary, score_questions
from rag_eval.io_utils import load_json


def test_order_reproducible_and_complete():
    names = ["baseline", "rag", "rag_prompting"]
    assert blind_order(3, names, 1) == blind_order(3, names, 1)
    assert sorted(blind_order(3, names, 1)) == sorted(names)


def test_scoring_is_resumable(tmp_path):
    qs = [{"question": f"q{i}", "reference": "r"} for i in range(2)]
    ans = {n: [{"model_answer": f"{n}{i}"} for i in range(2)] for n in ["baseline", "rag"]}
    store = tmp_path / "s.json"
    calls = []

    def ask(_):
        calls.append(1)
        return "c"

    score_questions(qs, ans, ask, store)
    first = len(calls)
    score_questions(qs, ans, ask, store)
    assert len(calls) == first  # nothing re-asked
    assert set(load_json(store)) == {"0", "1"}


def test_invalid_reply_is_reprompted(tmp_path):
    replies = iter(["x", "p"])
    questions = [{"question": "q", "reference": "r"}]
    out = score_questions(questions, {"a": [{"model_answer": "m"}]}, lambda _: next(replies), tmp_path / "s.json")
    assert out["0"]["a"] == "p"


def test_summary_weighted():
    scores = {"0": {"a": "c"}, "1": {"a": "p"}, "2": {"a": "w"}, "3": {"a": "c"}}
    s = correctness_summary(scores)["a"]
    assert (s["c"], s["p"], s["w"], s["weighted_pct"]) == (2, 1, 1, 62.5)
