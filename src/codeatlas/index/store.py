"""Qdrant-backed chunk store with dense, BM25 and hybrid (RRF) search."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Literal

from qdrant_client import QdrantClient, models

from codeatlas.config import Settings
from codeatlas.index.embed import Embedder
from codeatlas.models import Chunk, Hit

SearchMode = Literal["dense", "bm25", "hybrid"]
BATCH = 64


def _point_id(chunk_id: str) -> int:
    return int(chunk_id, 16)  # 16 hex chars = 64-bit unsigned, a valid Qdrant id


class VectorStore:
    def __init__(self, settings: Settings, embedder: Embedder):
        self.settings = settings
        self.embedder = embedder
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, timeout=60)
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.qdrant_path))
        # Embedded Qdrant is not thread-safe; the server client is, but a lock costs little here.
        self._lock = threading.RLock()

    @staticmethod
    def collection(repo_id: str) -> str:
        return f"repo_{repo_id}"

    def index(self, repo_id: str, chunks: list[Chunk],
              progress: Callable[[int, int], None] | None = None) -> None:
        """(Re)create the repo's collection and upsert every chunk."""
        name = self.collection(repo_id)
        dim = self.embedder.dim if self.embedder.dim else len(self.embedder.dense_query("probe"))
        with self._lock:
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
            self.client.create_collection(
                name,
                vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        for start in range(0, len(chunks), BATCH):
            batch = chunks[start:start + BATCH]
            texts = [c.embed_text() for c in batch]
            dense = self.embedder.dense(texts)
            sparse = self.embedder.sparse(texts)
            points = [
                models.PointStruct(
                    id=_point_id(c.id),
                    vector={"dense": d, "bm25": models.SparseVector(indices=s[0], values=s[1])},
                    payload=c.to_dict(),
                )
                for c, d, s in zip(batch, dense, sparse, strict=True)
            ]
            with self._lock:
                self.client.upsert(name, points=points, wait=True)
            if progress:
                progress(min(start + BATCH, len(chunks)), len(chunks))

    def search(self, repo_id: str, query: str, mode: SearchMode = "hybrid", limit: int = 30) -> list[Hit]:
        name = self.collection(repo_id)
        if mode == "dense":
            kwargs = dict(query=self.embedder.dense_query(query), using="dense")
        elif mode == "bm25":
            idx, vals = self.embedder.sparse_query(query)
            kwargs = dict(query=models.SparseVector(indices=idx, values=vals), using="bm25")
        elif mode == "hybrid":
            idx, vals = self.embedder.sparse_query(query)
            kwargs = dict(
                prefetch=[
                    models.Prefetch(query=self.embedder.dense_query(query), using="dense", limit=limit),
                    models.Prefetch(query=models.SparseVector(indices=idx, values=vals), using="bm25",
                                    limit=limit),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
            )
        else:
            raise ValueError(f"unknown search mode {mode!r}")
        with self._lock:
            res = self.client.query_points(name, limit=limit, with_payload=True, **kwargs)
        return [Hit(Chunk.from_dict(p.payload), float(p.score), "search") for p in res.points]

    def get(self, repo_id: str, ids: list[str]) -> list[Chunk]:
        if not ids:
            return []
        with self._lock:
            recs = self.client.retrieve(self.collection(repo_id), [_point_id(i) for i in ids], with_payload=True)
        by_id = {r.payload["id"]: Chunk.from_dict(r.payload) for r in recs}
        return [by_id[i] for i in ids if i in by_id]

    def count(self, repo_id: str) -> int:
        name = self.collection(repo_id)
        with self._lock:
            if not self.client.collection_exists(name):
                return 0
            return self.client.count(name, exact=True).count

    def all_chunks(self, repo_id: str) -> list[Chunk]:
        out: list[Chunk] = []
        offset = None
        with self._lock:
            while True:
                recs, offset = self.client.scroll(self.collection(repo_id), limit=256, offset=offset,
                                                  with_payload=True)
                out.extend(Chunk.from_dict(r.payload) for r in recs)
                if offset is None:
                    return out

    def delete(self, repo_id: str) -> None:
        name = self.collection(repo_id)
        with self._lock:
            if self.client.collection_exists(name):
                self.client.delete_collection(name)

    def close(self) -> None:
        with self._lock:
            self.client.close()
