"""Command-line interface: collect, run, evaluate, ask."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .chunking import chunk_papers
from .collect import download_corpus, fetch_by_ids, read_manifest_ids, search_arxiv, write_manifest
from .config import Config, load_config
from .evaluation.abstention import abstention_summary
from .evaluation.citations import check_citations
from .evaluation.correctness import correctness_summary
from .evaluation.nli import RobertaMnliEntailer, evaluate_configuration, nli_summary
from .io_utils import load_json, save_json
from .logging_utils import setup_logging
from .pipeline import answer_question, run_configuration
from .prompts import CONFIG_NAMES

logger = logging.getLogger(__name__)

ANSWER_FILES = {
    "baseline": "baseline_answers.json",
    "rag": "rag_answers.json",
    "rag_prompting": "rag_improved_answers.json",
}


def _build_index(cfg: Config):
    from .retrieval import SentenceTransformerEmbedder, VectorIndex

    corpus = load_json(cfg.paths.corpus)
    r = cfg.retrieval
    chunks = chunk_papers(corpus, r.chunk_size, r.overlap, r.min_chunk_chars)
    logger.info("%d chunks from %d papers", len(chunks), len(corpus))
    return VectorIndex(chunks, SentenceTransformerEmbedder(cfg.retrieval.embedding_model))


def _load_llm(cfg: Config):
    from .llm import LocalLLM

    g = cfg.generation
    return LocalLLM(g.model_name, g.load_in_4bit, g.do_sample)


def cmd_collect(cfg: Config, args: argparse.Namespace) -> None:
    """Download the corpus from arXiv (search, or the IDs listed in a manifest)."""
    if args.ids_file:
        papers = fetch_by_ids(read_manifest_ids(args.ids_file))
    else:
        papers = search_arxiv(cfg.collection.query, cfg.collection.max_results)
    corpus = download_corpus(papers, cfg.collection.exclude_ids)
    save_json(corpus, cfg.paths.corpus)
    write_manifest(corpus, Path(cfg.paths.corpus).with_name("corpus_manifest.json"))


def cmd_run(cfg: Config, args: argparse.Namespace) -> None:
    """Generate answers for the selected configurations."""
    questions = load_json(cfg.paths.questions)
    index = _build_index(cfg) if any(c != "baseline" for c in args.configs) else None
    llm = _load_llm(cfg)
    for name in args.configs:
        answers = run_configuration(
            name, questions, llm, index, cfg.retrieval.top_k, cfg.generation.max_new_tokens[name]
        )
        save_json(answers, cfg.result_path(ANSWER_FILES[name]))


def cmd_evaluate(cfg: Config, args: argparse.Namespace) -> None:
    """Run abstention, NLI, citation and correctness summaries on saved answers."""
    e = cfg.evaluation
    index = _build_index(cfg)
    entailer = RobertaMnliEntailer(e.nli_model)
    report = {}
    for name in CONFIG_NAMES:
        answers = load_json(cfg.result_path(ANSWER_FILES[name]))
        rows = evaluate_configuration(
            answers, entailer,
            retrieve_fn=lambda q: [p["text"] for p in index.retrieve(q, cfg.retrieval.top_k)],
            min_words=e.min_claim_words, supported_fraction=e.supported_fraction,
            window=e.refusal_window_chars,
        )
        report[name] = {
            "abstention": abstention_summary(answers, e.refusal_window_chars),
            "nli": nli_summary(rows),
        }
        if name == "rag_prompting":
            report[name]["citations"] = check_citations(answers, e.near_match_threshold)
    scores_path = cfg.result_path("correctness_scores.json")
    if scores_path.exists():
        report["correctness"] = correctness_summary(load_json(scores_path))
    save_json(report, cfg.result_path("evaluation_summary.json"))
    print(report)


def cmd_ask(cfg: Config, args: argparse.Namespace) -> None:
    """Answer one question live under every configuration (used for the demonstration)."""
    index = _build_index(cfg)
    llm = _load_llm(cfg)
    question = {"question": args.question, "type": "live"}
    for name in CONFIG_NAMES:
        budget = cfg.generation.max_new_tokens[name]
        record = answer_question(name, question, llm, index, cfg.retrieval.top_k, budget)
        print(f"\n=== {name} ===\n{record['model_answer']}")
        for i, p in enumerate(record.get("retrieved", []), start=1):
            print(f"  [{i}] {p['paper_title'][:70]} (score {p['score']:.2f})")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="rag-eval", description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="path to the YAML configuration")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="download papers from arXiv")
    c.add_argument("--ids-file", help="rebuild the corpus from a manifest of arXiv IDs")
    c.set_defaults(func=cmd_collect)
    r = sub.add_parser("run", help="generate answers")
    r.add_argument("--configs", nargs="+", choices=CONFIG_NAMES, default=list(CONFIG_NAMES))
    r.set_defaults(func=cmd_run)
    sub.add_parser("evaluate", help="compute evaluation summaries").set_defaults(func=cmd_evaluate)
    a = sub.add_parser("ask", help="answer one question live with all configurations")
    a.add_argument("question")
    a.set_defaults(func=cmd_ask)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    try:
        args.func(load_config(args.config), args)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
