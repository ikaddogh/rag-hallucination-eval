"""Dense retrieval: an embedder interface and a FAISS inner-product index."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Anything that maps texts to L2-normalised float32 vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape ``(len(texts), dim)``."""
        ...


class SentenceTransformerEmbedder:
    """Embedder backed by a sentence-transformers model, loaded lazily."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s", model_name)
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype="float32")


class VectorIndex:
    """Cosine-similarity search over chunks (vectors are normalised, so inner product = cosine)."""

    def __init__(self, chunks: List[Dict[str, Any]], embedder: Embedder) -> None:
        import faiss

        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        self.chunks = chunks
        self.embedder = embedder
        vectors = np.asarray(embedder.encode([c["text"] for c in chunks]), dtype="float32")
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        logger.info("Index built with %d chunks", self._index.ntotal)

    def retrieve(self, question: str, k: int = 4) -> List[Dict[str, Any]]:
        """Return the ``k`` most similar chunks, each with a ``score`` field."""
        query = np.asarray(self.embedder.encode([question]), dtype="float32")
        scores, ids = self._index.search(query, min(k, self._index.ntotal))
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]
