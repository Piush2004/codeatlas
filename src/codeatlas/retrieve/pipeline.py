"""Retrieval pipeline: search -> (rerank) -> (call-graph expansion), with per-stage timings."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from codeatlas.index.store import SearchMode, VectorStore
from codeatlas.ingest.graph import CodeGraph
from codeatlas.models import Hit
from codeatlas.retrieve.rerank import Reranker


@dataclass(frozen=True)
class RetrievalConfig:
    mode: SearchMode = "hybrid"
    rerank: bool = True
    graph: bool = True
    candidates: int = 30  # pulled from search when a later stage will re-sort them
    keep: int = 8  # final context size, graph slots included
    graph_seeds: int = 3  # top hits whose callers/callees are pulled in
    graph_extra: int = 3  # slots of `keep` reserved for graph neighbours

    @property
    def name(self) -> str:
        return "+".join([self.mode] + (["rerank"] if self.rerank else []) + (["graph"] if self.graph else []))


# The five configurations the eval compares, from simplest to full pipeline.
EVAL_CONFIGS = [
    RetrievalConfig(mode="bm25", rerank=False, graph=False),
    RetrievalConfig(mode="dense", rerank=False, graph=False),
    RetrievalConfig(mode="hybrid", rerank=False, graph=False),
    RetrievalConfig(mode="hybrid", rerank=True, graph=False),
    RetrievalConfig(mode="hybrid", rerank=True, graph=True),
]


class Retriever:
    def __init__(self, store: VectorStore, reranker: Reranker, graphs: Callable[[str], CodeGraph]):
        self.store = store
        self.reranker = reranker
        self.graphs = graphs

    def retrieve(self, repo_id: str, query: str, cfg: RetrievalConfig) -> tuple[list[Hit], dict[str, float]]:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        limit = cfg.candidates if cfg.rerank else cfg.keep
        hits = self.store.search(repo_id, query, mode=cfg.mode, limit=limit)
        timings["search_ms"] = (time.perf_counter() - t0) * 1000

        if cfg.rerank and hits:
            t = time.perf_counter()
            scores = self.reranker.score(query, [h.chunk.embed_text() for h in hits])
            hits = [Hit(h.chunk, s, "rerank") for h, s in zip(hits, scores, strict=True)]
            hits.sort(key=lambda h: h.score, reverse=True)
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000

        if cfg.graph and hits and cfg.graph_extra > 0:
            t = time.perf_counter()
            hits = self._expand(repo_id, hits, cfg)
            timings["graph_ms"] = (time.perf_counter() - t) * 1000
        else:
            hits = hits[:cfg.keep]

        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return hits, timings

    def _expand(self, repo_id: str, hits: list[Hit], cfg: RetrievalConfig) -> list[Hit]:
        """Keep the top (keep - n) hits and fill n reserved slots with callees/callers of the top seeds.

        Neighbours already in the kept list are skipped, so a graph slot only ever adds something new.
        If the graph has nothing new, the slots go back to the next-best search hits.
        """
        graph = self.graphs(repo_id)
        base_n = cfg.keep - cfg.graph_extra
        kept = hits[:base_n]
        have = {h.chunk.id for h in kept}
        wanted: list[str] = []
        for seed in kept[:cfg.graph_seeds]:
            for nid in graph.neighbors(seed.chunk.id, limit=cfg.graph_extra):
                if nid not in have and nid not in wanted:
                    wanted.append(nid)
        wanted = wanted[:cfg.graph_extra]
        floor = min((h.score for h in kept), default=0.0)
        extra = [Hit(c, floor, "graph") for c in self.store.get(repo_id, wanted)]
        out = kept + extra
        for h in hits[base_n:]:  # backfill unused graph slots with the remaining ranked hits
            if len(out) >= cfg.keep:
                break
            if h.chunk.id not in {x.chunk.id for x in out}:
                out.append(h)
        return out[:cfg.keep]
