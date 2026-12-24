"""Embedders: fastembed (dense code model + BM25 sparse, ONNX on CPU) and a deterministic fake for tests."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

from codeatlas.config import Settings

SparseVec = tuple[list[int], list[float]]

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def code_terms(text: str) -> list[str]:
    """Lowercased identifier tokens plus their camelCase/snake_case parts.

    `fetchUserById` -> fetchuserbyid, fetch, user, by, id. This lets keyword search match
    natural-language questions ("fetch a user by id") against code identifiers.
    """
    out: list[str] = []
    for word in _WORD.findall(text):
        lw = word.lower()
        out.append(lw)
        parts = [p.lower() for piece in word.split("_") if piece for p in _CAMEL.findall(piece)]
        if len(parts) > 1 or (parts and parts[0] != lw):
            out.extend(parts)
    return out


def sparse_text(text: str) -> str:
    """Text handed to the BM25 model: identifiers expanded into their parts."""
    return " ".join(code_terms(text))


class Embedder(Protocol):
    dim: int

    def dense(self, texts: list[str]) -> list[list[float]]: ...
    def dense_query(self, text: str) -> list[float]: ...
    def sparse(self, texts: list[str]) -> list[SparseVec]: ...
    def sparse_query(self, text: str) -> SparseVec: ...


class FakeEmbedder:
    """Hash-based bag of words. Deterministic, dependency-free, good enough to exercise ranking."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    @staticmethod
    def _h(token: str) -> int:
        return int(hashlib.md5(token.encode()).hexdigest()[:8], 16)

    def dense(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in code_terms(t):
                v[self._h(tok) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def dense_query(self, text: str) -> list[float]:
        return self.dense([text])[0]

    def sparse(self, texts: list[str]) -> list[SparseVec]:
        out = []
        for t in texts:
            counts = Counter(self._h(tok) % (1 << 20) for tok in code_terms(t))
            idx = sorted(counts)
            out.append((idx, [float(counts[i]) for i in idx]))
        return out

    def sparse_query(self, text: str) -> SparseVec:
        idx = sorted({self._h(tok) % (1 << 20) for tok in code_terms(text)})
        return idx, [1.0] * len(idx)


class FastEmbedder:
    """fastembed models, loaded lazily on first use."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._dense = None
        self._sparse = None
        self.dim = 0

    def _cache(self) -> str:
        path = self.settings.data_dir / "models"
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _dense_model(self):
        if self._dense is None:
            from fastembed import TextEmbedding

            self._dense = TextEmbedding(self.settings.dense_model, cache_dir=self._cache())
            self.dim = len(next(iter(self._dense.query_embed(["probe"]))))
        return self._dense

    def _sparse_model(self):
        if self._sparse is None:
            from fastembed import SparseTextEmbedding

            self._sparse = SparseTextEmbedding(self.settings.sparse_model, cache_dir=self._cache())
        return self._sparse

    def load(self) -> None:
        self._dense_model()
        self._sparse_model()

    def dense(self, texts: list[str]) -> list[list[float]]:
        m = self._dense_model()
        return [v.tolist() for v in m.passage_embed(texts, batch_size=self.settings.embed_batch_size)]

    def dense_query(self, text: str) -> list[float]:
        return next(iter(self._dense_model().query_embed([text]))).tolist()

    def sparse(self, texts: list[str]) -> list[SparseVec]:
        m = self._sparse_model()
        out = m.embed([sparse_text(t) for t in texts], batch_size=self.settings.embed_batch_size)
        return [(e.indices.tolist(), e.values.tolist()) for e in out]

    def sparse_query(self, text: str) -> SparseVec:
        e = next(iter(self._sparse_model().query_embed(sparse_text(text))))
        return e.indices.tolist(), e.values.tolist()
