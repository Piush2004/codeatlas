from pathlib import Path

import pytest

from codeatlas.config import Settings
from codeatlas.index.embed import FakeEmbedder
from codeatlas.index.store import VectorStore
from codeatlas.ingest.chunker import chunk_file
from codeatlas.ingest.repo import iter_source_files

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", llm_base_url="http://llm.test/v1",
                    allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@pytest.fixture
def fixture_chunks():
    return [c for rel, lang, text in iter_source_files(FIXTURE) for c in chunk_file("sample", rel, lang, text)]


@pytest.fixture
def store(settings):
    s = VectorStore(settings, FakeEmbedder())
    yield s
    s.close()
