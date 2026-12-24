from pathlib import Path

from codeatlas.ingest.chunker import chunk_file
from codeatlas.ingest.graph import CodeGraph
from codeatlas.ingest.repo import iter_source_files
from codeatlas.models import Chunk

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _mk(path, qualname, calls=(), imports=(), start=1):
    name = qualname.split(".")[-1]
    kind = "method" if "." in qualname else "function"
    return Chunk.create(repo="r", path=path, lang="python", kind=kind, name=name, qualname=qualname,
                        start_line=start, end_line=start + 2, code="...", calls=calls, imports=imports)


def _by_qual(chunks):
    return {c.qualname + "@" + c.path: c for c in chunks}


def test_fixture_graph_links_across_files():
    chunks = [c for rel, lang, text in iter_source_files(FIXTURE) for c in chunk_file("s", rel, lang, text)]
    g = CodeGraph.build(chunks)
    q = _by_qual(chunks)
    put = q["Store.put@pkg/store.py"]
    callees = g.neighbors(put.id, limit=10)
    assert q["normalize_key@pkg/util.py"].id in callees  # via import
    assert q["Store._touch@pkg/store.py"].id in callees  # same file
    fetch = q["fetchUser@web/client.js"]
    assert q["retry@web/retry.ts"].id in g.neighbors(fetch.id, limit=10)
    # callers come back too
    assert put.id in g.neighbors(q["normalize_key@pkg/util.py"].id, limit=10)


def test_same_file_beats_import_beats_global():
    a = _mk("a.py", "caller", calls=["helper"], imports=["b:helper"])
    local = _mk("a.py", "helper", start=10)
    imported = _mk("b.py", "helper")
    other = _mk("c.py", "helper")
    g = CodeGraph.build([a, local, imported, other])
    assert g.callees(a.id) == [local.id]

    a2 = _mk("x.py", "caller2", calls=["helper"], imports=["b:helper"])
    g2 = CodeGraph.build([a2, imported, other])
    assert g2.callees(a2.id) == [imported.id]


def test_ambiguous_global_name_is_dropped_and_unique_one_resolves():
    caller = _mk("a.py", "go", calls=["run", "only_once"])
    g = CodeGraph.build([caller, _mk("b.py", "run"), _mk("c.py", "run"), _mk("d.py", "only_once")])
    callees = g.callees(caller.id)
    assert len(callees) == 1 and g.chunk_ids_by_qual[("d.py", "only_once")][0] == callees[0]


def test_self_method_call_prefers_same_class():
    caller = _mk("m.py", "A.go", calls=["step"])
    mine = _mk("m.py", "A.step", start=10)
    theirs = _mk("m.py", "B.step", start=20)
    g = CodeGraph.build([caller, mine, theirs])
    assert g.callees(caller.id) == [mine.id]


def test_save_load_roundtrip(tmp_path):
    a = _mk("a.py", "f", calls=["g"])
    b = _mk("a.py", "g", start=10)
    g = CodeGraph.build([a, b])
    g.save(tmp_path / "g.json")
    g2 = CodeGraph.load(tmp_path / "g.json")
    assert g2.edges() == g.edges() == [(a.id, b.id)]
    assert g2.neighbors(b.id, limit=5) == [a.id]
