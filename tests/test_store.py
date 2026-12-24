from codeatlas.index.embed import FakeEmbedder, code_terms


def test_code_terms_split_identifiers():
    terms = code_terms("def normalizeKey(raw_value): return fetchUserById(x)")
    for t in ["normalize", "key", "raw", "value", "fetch", "user", "by", "id", "normalizekey"]:
        assert t in terms


def test_fake_embedder_is_deterministic_and_sized():
    e = FakeEmbedder(dim=32)
    a, b = e.dense(["hello world"])[0], e.dense(["hello world"])[0]
    assert a == b and len(a) == 32
    idx, vals = e.sparse(["hello hello world"])[0]
    assert len(idx) == len(vals) == 2


def test_bm25_finds_rare_identifier(store, fixture_chunks):
    store.index("sample", fixture_chunks)
    hits = store.search("sample", "normalize key whitespace", mode="bm25", limit=3)
    assert hits[0].chunk.qualname == "normalize_key"


def test_hybrid_and_dense_return_ranked_hits(store, fixture_chunks):
    store.index("sample", fixture_chunks)
    for mode in ("dense", "hybrid"):
        hits = store.search("sample", "retry a failing promise several times", mode=mode, limit=5)
        assert len(hits) == 5
        assert hits[0].score >= hits[-1].score
    assert any(h.chunk.qualname == "retry" for h in store.search("sample", "retry times", "hybrid", 3))


def test_reindex_replaces_collection(store, fixture_chunks):
    store.index("sample", fixture_chunks)
    store.index("sample", fixture_chunks)
    assert store.count("sample") == len(fixture_chunks)


def test_get_by_ids_and_delete(store, fixture_chunks):
    store.index("sample", fixture_chunks)
    want = [fixture_chunks[3].id, fixture_chunks[0].id]
    got = store.get("sample", want)
    assert [c.id for c in got] == want
    assert got[0] == fixture_chunks[3]
    store.delete("sample")
    assert store.count("sample") == 0
