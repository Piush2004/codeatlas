"""Cross-encoder reranking (fastembed, ONNX on CPU) and a fake for tests."""

from __future__ import annotations

from typing import Protocol

from codeatlas.config import Settings

MAX_RERANK_CHARS = 1500  # cross-encoders see ~512 tokens anyway; this keeps CPU time bounded


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FakeReranker:
    """Scores by word overlap with the query."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(query.lower().split())
        return [float(len(q & set(t.lower().split()))) for t in texts]


class CrossEncoderReranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None

    def load(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            cache = self.settings.data_dir / "models"
            cache.mkdir(parents=True, exist_ok=True)
            self._model = TextCrossEncoder(self.settings.rerank_model, cache_dir=str(cache))
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        docs = [t[:MAX_RERANK_CHARS] for t in texts]
        return [float(s) for s in self.load().rerank(query, docs, batch_size=16)]
