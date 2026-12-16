"""Typed project configuration loaded from a YAML file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml


@dataclass(frozen=True)
class PathsConfig:
    """Locations of input data and output files."""

    papers_dir: str
    corpus: str
    questions: str
    results_dir: str


@dataclass(frozen=True)
class CollectionConfig:
    """Settings for collecting papers from arXiv."""

    query: str
    max_results: int
    exclude_ids: Tuple[str, ...]


@dataclass(frozen=True)
class RetrievalConfig:
    """Chunking, embedding and retrieval settings."""

    chunk_size: int
    overlap: int
    min_chunk_chars: int
    embedding_model: str
    top_k: int


@dataclass(frozen=True)
class GenerationConfig:
    """Language model loading and decoding settings."""

    model_name: str
    load_in_4bit: bool
    do_sample: bool
    max_new_tokens: Dict[str, int]


@dataclass(frozen=True)
class EvaluationConfig:
    """Thresholds and models used by the evaluation stages."""

    nli_model: str
    refusal_window_chars: int
    near_match_threshold: float
    min_claim_words: int
    supported_fraction: float
    manual_sample_size: int
    manual_sample_seed: int


@dataclass(frozen=True)
class Config:
    """Complete configuration for one experiment."""

    seed: int
    paths: PathsConfig
    collection: CollectionConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig
    evaluation: EvaluationConfig

    def result_path(self, filename: str) -> Path:
        """Return the path of a file inside the results directory."""
        return Path(self.paths.results_dir) / filename


def _section(raw: Dict[str, Any], name: str) -> Dict[str, Any]:
    if name not in raw or not isinstance(raw[name], dict):
        raise ValueError(f"Configuration is missing the '{name}' section")
    return raw[name]


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Read a YAML configuration file into a :class:`Config`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a required section or key is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    try:
        collection = dict(_section(raw, "collection"))
        collection["exclude_ids"] = tuple(collection.get("exclude_ids") or ())
        return Config(
            seed=int(raw["seed"]),
            paths=PathsConfig(**_section(raw, "paths")),
            collection=CollectionConfig(**collection),
            retrieval=RetrievalConfig(**_section(raw, "retrieval")),
            generation=GenerationConfig(**_section(raw, "generation")),
            evaluation=EvaluationConfig(**_section(raw, "evaluation")),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid configuration in {path}: {exc}") from exc
