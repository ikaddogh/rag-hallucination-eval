import pytest

from rag_eval.prompts import build_prompt


def test_baseline_has_no_context():
    p = build_prompt("baseline", "What is X?")
    assert "Context" not in p and p.endswith("What is X?")


def test_passages_are_numbered_from_one():
    p = build_prompt("rag", "Q?", [{"text": "alpha"}, {"text": "beta"}])
    assert "[1] alpha" in p and "[2] beta" in p


def test_prompting_config_contains_abstain_rule():
    p = build_prompt("rag_prompting", "Q?", [{"text": "alpha"}])
    assert "do not contain enough information" in p and "word for word" in p


def test_unknown_config():
    with pytest.raises(ValueError):
        build_prompt("nope", "Q?")
