from codeatlas.ingest.graph import CodeGraph
from codeatlas.retrieve.pipeline import RetrievalConfig, Retriever
from codeatlas.retrieve.rerank import FakeReranker


def _retriever(store, chunks, reranker=None):
    store.index("sample", chunks)
    graph = CodeGraph.build(chunks)
    return Retriever(store, reranker or FakeReranker(), lambda repo_id: graph)


def test_config_names():
    assert RetrievalConfig().name == "hybrid+rerank-fuse+graph"
    assert RetrievalConfig(rerank_fuse=False).name == "hybrid+rerank+graph"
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
    cfg = RetrievalConfig(graph=False, keep=3, rerank_fuse=False)
    hits, timings = r.retrieve("sample", "user name formatting", cfg)
    assert hits[0].chunk.qualname == "retry" and hits[0].source == "rerank"
    assert "rerank_ms" in timings


def test_test_files_are_ranked_below_source(store):
    from codeatlas.models import Chunk

    def mk(path, q, code):
        return Chunk.create(repo="sample", path=path, lang="python", kind="function", name=q, qualname=q,
                            start_line=1, end_line=3, code=code)

    chunks = [mk("tests/test_opts.py", "test_missing", "missing required option error missing required"),
              mk("src/core.py", "process_value", "raise missing required option"),
              mk("src/other.py", "unrelated", "colour terminal output")]
    r = _retriever(store, chunks)
    cfg = RetrievalConfig(mode="bm25", rerank=False, graph=False, keep=3)
    hits, _ = r.retrieve("sample", "missing required option", cfg)
    assert hits[0].chunk.path == "src/core.py"
    assert hits[-1].chunk.path == "tests/test_opts.py" or hits[1].chunk.path == "tests/test_opts.py"
    hits, _ = r.retrieve("sample", "which test covers a missing required option", cfg)
    assert hits[0].chunk.path == "tests/test_opts.py"  # asking about tests keeps them


def test_graph_slots_go_to_best_reranked_neighbours(store, fixture_chunks):
    class PreferTouch(FakeReranker):
        def score(self, query, texts):
            return [5.0 if "_touch" in t else (3.0 if ":: Store.put" in t else 0.0) for t in texts]

    r = _retriever(store, fixture_chunks, PreferTouch())
    cfg = RetrievalConfig(mode="bm25", rerank=True, graph=True, keep=3, graph_seeds=1, graph_extra=1)
    hits, _ = r.retrieve("sample", "save a value under a normalized key put", cfg)
    names = [h.chunk.qualname for h in hits]
    assert "Store._touch" in names and "Store.put" in names


def test_rerank_fuse_blends_search_and_rerank_ranks(store, fixture_chunks):
    class Reverse(FakeReranker):  # reranker that disagrees completely with search
        def score(self, query, texts):
            return [float(i) for i in range(len(texts))]

    r = _retriever(store, fixture_chunks, Reverse())
    base = RetrievalConfig(mode="bm25", rerank=False, graph=False, keep=4, prefer_source=False)
    search_order = [h.chunk.id for h in r.retrieve("sample", "normalize key store value", base)[0]]
    replace = RetrievalConfig(mode="bm25", rerank=True, rerank_fuse=False, graph=False, keep=4, candidates=4,
                              prefer_source=False)
    fuse = RetrievalConfig(mode="bm25", rerank=True, rerank_fuse=True, graph=False, keep=4, candidates=4,
                           prefer_source=False)
    rep = [h.chunk.id for h in r.retrieve("sample", "normalize key store value", replace)[0]]
    fus = [h.chunk.id for h in r.retrieve("sample", "normalize key store value", fuse)[0]]
    assert rep == list(reversed(search_order))
    assert set(fus) == set(search_order) and fus != rep  # ties broken toward search order
    assert fuse.name == "bm25+rerank-fuse"
