from codeatlas.ingest.graph import CodeGraph
from codeatlas.retrieve.pipeline import RetrievalConfig, Retriever
from codeatlas.retrieve.rerank import FakeReranker


def _retriever(store, chunks, reranker=None):
    store.index("sample", chunks)
    graph = CodeGraph.build(chunks)
    return Retriever(store, reranker or FakeReranker(), lambda repo_id: graph)


def test_config_names():
    assert RetrievalConfig().name == "hybrid+rerank+graph"
    assert RetrievalConfig(mode="bm25", rerank=False, graph=False).name == "bm25"


def test_graph_expansion_adds_callee_that_search_missed(store, fixture_chunks):
    r = _retriever(store, fixture_chunks)
    cfg = RetrievalConfig(mode="bm25", rerank=False, graph=True, keep=3, graph_seeds=1, graph_extra=2)
    hits, timings = r.retrieve("sample", "save a value under a normalized key", cfg)
    names = [h.chunk.qualname for h in hits]
    assert names[0] == "Store.put"
    graph_hits = [h for h in hits if h.source == "graph"]
    assert graph_hits and {h.chunk.qualname for h in graph_hits} <= {"normalize_key", "Store._touch"}
    assert len(hits) == 3 and len({h.chunk.id for h in hits}) == 3
    assert set(timings) >= {"search_ms", "graph_ms", "total_ms"}


def test_no_rerank_keeps_search_order(store, fixture_chunks):
    r = _retriever(store, fixture_chunks)
    plain = store.search("sample", "retry fetch user", mode="hybrid", limit=4)
    hits, _ = r.retrieve("sample", "retry fetch user", RetrievalConfig(rerank=False, graph=False, keep=4))
    assert [h.chunk.id for h in hits] == [h.chunk.id for h in plain]


def test_rerank_reorders_by_reranker_score(store, fixture_chunks):
    class PreferRetry(FakeReranker):
        def score(self, query, texts):
            return [10.0 if ":: retry" in t else 0.0 for t in texts]

    r = _retriever(store, fixture_chunks, PreferRetry())
    hits, timings = r.retrieve("sample", "user name formatting", RetrievalConfig(graph=False, keep=3))
    assert hits[0].chunk.qualname == "retry" and hits[0].source == "rerank"
    assert "rerank_ms" in timings
