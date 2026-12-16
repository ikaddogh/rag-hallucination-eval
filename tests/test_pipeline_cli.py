
import pytest

from rag_eval.chunking import chunk_papers
from rag_eval.config import load_config
from rag_eval.io_utils import load_json, save_json
from rag_eval.pipeline import answer_question, run_configuration
from rag_eval.retrieval import VectorIndex


class ScriptedLLM:
    """Echoes whether the prompt contained retrieved context."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt, max_new_tokens):
        self.prompts.append((prompt, max_new_tokens))
        return "  answer with context  " if "Context:" in prompt else "  answer without  "


def test_end_to_end_three_configs(embedder, papers):
    index = VectorIndex(chunk_papers(papers, 300, 50, 50), embedder)
    llm = ScriptedLLM()
    qs = [{"question": "How does AgentReuse cache plans?", "type": "factual"}]
    base = run_configuration("baseline", qs, llm, None, 4, 250)
    rag = run_configuration("rag", qs, llm, index, 4, 250)
    imp = run_configuration("rag_prompting", qs, llm, index, 4, 300)
    assert base[0]["model_answer"] == "answer without" and "retrieved" not in base[0]
    assert rag[0]["model_answer"] == "answer with context" and len(rag[0]["retrieved"]) == 4
    assert rag[0]["retrieved"][0]["paper_id"] == "p2"
    assert imp[0]["model_answer"] == "answer with context"
    assert llm.prompts[-1][1] == 300


def test_retrieval_config_without_index_fails():
    with pytest.raises(ValueError):
        answer_question("rag", {"question": "q", "type": "x"}, lambda p, n: "", None, 4, 10)


def test_config_loads_and_validates(tmp_path):
    cfg = load_config("configs/default.yaml")
    assert cfg.retrieval.top_k == 4 and cfg.generation.max_new_tokens["rag_prompting"] == 300
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\n")
    with pytest.raises(ValueError):
        load_config(bad)


def test_json_helpers(tmp_path):
    save_json({"a": 1}, tmp_path / "x" / "y.json")
    assert load_json(tmp_path / "x" / "y.json") == {"a": 1}
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError):
        load_json(tmp_path / "bad.json")
    with pytest.raises(FileNotFoundError):
        load_json(tmp_path / "nope.json")


def test_cli_missing_config_returns_error_code():
    from rag_eval.cli import main

    assert main(["--config", "does_not_exist.yaml", "ask", "hi"]) == 1
