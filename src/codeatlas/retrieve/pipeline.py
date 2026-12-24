"""Retrieval pipeline: search -> (rerank) -> (call-graph expansion), with per-stage timings."""

from __future__ import annotations

import re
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
    # Final order = RRF(search rank, rerank rank). On pallets/click this beat rerank-only on every metric
    # (R@1 0.28 -> 0.33, MRR 0.45 -> 0.53): the cross-encoder can promote but not bury a strong search hit.
    rerank_fuse: bool = True
    graph: bool = True
    candidates: int = 30  # pulled from search when a later stage will re-sort them
    keep: int = 8  # final context size, graph slots included
    graph_seeds: int = 3  # top hits whose callers/callees are pulled in
    graph_extra: int = 3  # slots of `keep` reserved for graph neighbours
    graph_pool: int = 6  # neighbours considered per seed before picking the best graph_extra
    hub_limit: int = 15  # neighbours with more callers than this are skipped (generic helpers)
    prefer_source: bool = True  # rank test files below source unless the question is about tests

    @property
    def name(self) -> str:
        rr = ["rerank-fuse" if self.rerank_fuse else "rerank"] if self.rerank else []
        return "+".join([self.mode] + rr + (["graph"] if self.graph else []))


RRF_K = 60  # the standard reciprocal-rank-fusion constant

# The configurations the eval compares, from simplest to the full (default) pipeline.
EVAL_CONFIGS = [
    RetrievalConfig(mode="bm25", rerank=False, graph=False),
    RetrievalConfig(mode="dense", rerank=False, graph=False),
    RetrievalConfig(mode="hybrid", rerank=False, graph=False),
    RetrievalConfig(mode="hybrid", rerank=True, rerank_fuse=False, graph=False),
    RetrievalConfig(mode="hybrid", rerank=True, graph=False),
    RetrievalConfig(mode="hybrid", rerank=True, graph=True),
]


_TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|spec|testing)/|(^|/)test_[^/]*$|_test\.py$|\.(test|spec)\.[jt]sx?$")
_ASKS_ABOUT_TESTS = re.compile(r"\b(test|tests|tested|testing|spec|fixture|fixtures)\b", re.I)


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH.search(path))


def demote_tests(hits: list[Hit]) -> list[Hit]:
    """Stable partition: source chunks first, test chunks after, each group keeping its order."""
    return [h for h in hits if not is_test_path(h.chunk.path)] + [h for h in hits if is_test_path(h.chunk.path)]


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
            if cfg.rerank_fuse:
                # Reciprocal rank fusion of the two orderings: the cross-encoder can promote, but a chunk that
                # search ranked first cannot fall out of the context because the reranker misread it.
                by_rerank = sorted(range(len(hits)), key=lambda i: -scores[i])
                rr_rank = {i: r for r, i in enumerate(by_rerank)}
                fused = [1 / (RRF_K + i + 1) + 1 / (RRF_K + rr_rank[i] + 1) for i in range(len(hits))]
                order = sorted(range(len(hits)), key=lambda i: (-fused[i], i))
                hits = [Hit(hits[i].chunk, fused[i], "rerank") for i in order]
            else:
                hits = [Hit(h.chunk, s, "rerank") for h, s in zip(hits, scores, strict=True)]
                hits.sort(key=lambda h: h.score, reverse=True)
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000

        if cfg.prefer_source and not _ASKS_ABOUT_TESTS.search(query):
            hits = demote_tests(hits)

        if cfg.graph and hits and cfg.graph_extra > 0:
            t = time.perf_counter()
            hits = self._expand(repo_id, query, hits, cfg)
            timings["graph_ms"] = (time.perf_counter() - t) * 1000
        else:
            hits = hits[:cfg.keep]

        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return hits, timings

    def _expand(self, repo_id: str, query: str, hits: list[Hit], cfg: RetrievalConfig) -> list[Hit]:
        """Keep the top (keep - n) hits and fill n reserved slots with callees/callers of the top seeds.

        Neighbours already kept are skipped, so a graph slot only ever adds something new. With reranking on,
        the reranker picks which neighbours fill the slots. Unused slots go back to the next-best search hits.
        """
        graph = self.graphs(repo_id)
        base_n = cfg.keep - cfg.graph_extra
        kept = hits[:base_n]
        have = {h.chunk.id for h in kept}
        pool: list[str] = []
        for seed in kept[:cfg.graph_seeds]:
            for nid in graph.neighbors(seed.chunk.id, limit=cfg.graph_pool, hub_limit=cfg.hub_limit):
                if nid not in have and nid not in pool:
                    pool.append(nid)
        cands = self.store.get(repo_id, pool)
        if cfg.prefer_source and not _ASKS_ABOUT_TESTS.search(query):
            cands = [c for c in cands if not is_test_path(c.path)]
        if cfg.rerank and len(cands) > cfg.graph_extra:
            scores = self.reranker.score(query, [c.embed_text() for c in cands])
            cands = [c for _, c in sorted(zip(scores, cands, strict=True), key=lambda p: -p[0])]
        floor = min((h.score for h in kept), default=0.0)
        extra = [Hit(c, floor, "graph") for c in cands[:cfg.graph_extra]]
        out = kept + extra
        for h in hits[base_n:]:  # backfill unused graph slots with the remaining ranked hits
            if len(out) >= cfg.keep:
                break
            if h.chunk.id not in {x.chunk.id for x in out}:
                out.append(h)
        return out[:cfg.keep]
