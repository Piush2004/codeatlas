from codeatlas.config import Settings
from codeatlas.models import Chunk, make_chunk_id


def _chunk(**kw):
    base = dict(
        repo="pallets__click", path="src/click/core.py", lang="python", kind="function",
        name="main", qualname="main", start_line=10, end_line=20, code="def main():\n    pass",
    )
    base.update(kw)
    return Chunk.create(**base)


def test_chunk_id_is_stable_and_depends_on_location():
    a, b = _chunk(), _chunk()
    assert a.id == b.id
    assert len(a.id) == 16
    assert _chunk(start_line=11).id != a.id
    assert a.id == make_chunk_id("pallets__click", "src/click/core.py", 10, 20, "main")


def test_embed_text_format():
    c = _chunk(qualname="Command.main")
    assert c.embed_text() == "src/click/core.py :: Command.main\ndef main():\n    pass"


def test_chunk_roundtrips_through_dict():
    c = _chunk(calls=["helper"], imports=["os"])
    assert Chunk.from_dict(c.to_dict()) == c


def test_settings_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEATLAS_DATA_DIR", str(tmp_path))
    s = Settings()
    assert s.llm_model == "qwen3.5:9b"
    assert s.dense_model == "jinaai/jina-embeddings-v2-base-code"
    assert s.qdrant_url is None
    assert s.data_dir == tmp_path
