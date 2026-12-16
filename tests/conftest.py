"""Shared fixtures: a deterministic fake embedder and a scripted fake LLM."""
import hashlib

import numpy as np
import pytest


class FakeEmbedder:
    """Bag-of-words hashing embedder; texts that share words get similar vectors."""

    dim = 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().split():
                h = int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % self.dim
                out[i, h] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def papers():
    return [
        {"id": "p1", "title": "Paper One",
         "full_text": "ZeroLeak mitigates side channel leakage in OpenSSL. " * 40},
        {"id": "p2", "title": "Paper Two",
         "full_text": "AgentReuse caches plans for LLM agents to cut latency. " * 40},
    ]
