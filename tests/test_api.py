import time

import pytest
from fastapi.testclient import TestClient

from codeatlas.answer.llm import FakeLLM, LLMUnavailable
from codeatlas.api.app import create_app
from codeatlas.index.embed import FakeEmbedder
from codeatlas.models import RepoInfo
from codeatlas.retrieve.rerank import FakeReranker
from codeatlas.service import Service
from tests.conftest import FIXTURE


class DownLLM(FakeLLM):
    def chat(self, messages, temperature=0.1):
        raise LLMUnavailable("LLM unavailable: ConnectError")


@pytest.fixture
def make_client(settings):
    made = []

    def make(llm=None, allow_local=True):
        settings.allow_local_paths = allow_local
        svc = Service(settings, embedder=FakeEmbedder(), reranker=FakeReranker(),
                      llm=llm or FakeLLM("It normalizes keys [1]."))
        made.append(svc)
        return TestClient(create_app(svc)), svc

    yield make
    for s in made:
        s.close()


def _wait_ready(client, repo_id, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = client.get(f"/api/repos/{repo_id}").json()
        if info["status"] in ("ready", "error"):
            return info
        time.sleep(0.05)
    raise AssertionError("indexing did not finish")


def test_full_flow_index_then_ask(make_client):
    client, _ = make_client()
    r = client.post("/api/repos", json={"url": str(FIXTURE)})
    assert r.status_code == 202
    repo_id = r.json()["id"]
    info = _wait_ready(client, repo_id)
    assert info["status"] == "ready" and info["n_chunks"] > 5 and info["n_files"] == 5
    assert any(x["id"] == repo_id for x in client.get("/api/repos").json())

    r = client.post("/api/ask", json={"repo_id": repo_id, "question": "how are keys normalized?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["citations"][0]["n"] == 1 and body["grounded"] is True
    assert body["hits"] and "llm_ms" in body["timings"] and body["config"] == "hybrid+rerank-fuse+graph"

    r = client.post("/api/ask", json={"repo_id": repo_id, "question": "keys", "mode": "bm25",
                                      "rerank": False, "graph": False})
    assert r.json()["config"] == "bm25"


def test_unknown_repo_is_404(make_client):
    client, _ = make_client()
    assert client.post("/api/ask", json={"repo_id": "nope__nope", "question": "q"}).status_code == 404
    assert client.get("/api/repos/nope__nope").status_code == 404


def test_ask_while_indexing_is_409(make_client):
    client, svc = make_client()
    svc._put(RepoInfo(id="local__sample_repo", url=str(FIXTURE), status="embedding"))
    r = client.post("/api/ask", json={"repo_id": "local__sample_repo", "question": "q"})
    assert r.status_code == 409 and "still indexing" in r.json()["detail"]


def test_llm_down_returns_503_with_hits(make_client):
    client, _ = make_client(llm=DownLLM())
    repo_id = client.post("/api/repos", json={"url": str(FIXTURE)}).json()["id"]
    _wait_ready(client, repo_id)
    r = client.post("/api/ask", json={"repo_id": repo_id, "question": "normalize key"})
    assert r.status_code == 503
    assert "LLM unavailable" in r.json()["detail"] and r.json()["hits"]


def test_bad_urls_and_local_paths_rejected(make_client):
    client, _ = make_client(allow_local=False)
    assert client.post("/api/repos", json={"url": str(FIXTURE)}).status_code == 400
    assert client.post("/api/repos", json={"url": "--upload-pack=x"}).status_code == 400


def test_file_endpoint_blocks_traversal(make_client):
    client, _ = make_client()
    repo_id = client.post("/api/repos", json={"url": str(FIXTURE)}).json()["id"]
    _wait_ready(client, repo_id)
    ok = client.get(f"/api/repos/{repo_id}/file", params={"path": "pkg/util.py", "start": 4, "end": 6})
    assert ok.status_code == 200 and ok.json()["lines"][0].startswith("def normalize_key")
    for bad in ["../../etc/passwd", "/etc/passwd", "pkg/../../x.py", "C:/Windows/win.ini"]:
        r = client.get(f"/api/repos/{repo_id}/file", params={"path": bad, "start": 1, "end": 2})
        assert r.status_code == 400, bad


def test_health(make_client):
    client, _ = make_client()
    body = client.get("/api/health").json()
    assert body["ok"] is True and body["llm"] is True


def test_local_path_never_touched_when_disabled(make_client, monkeypatch):
    client, svc = make_client(allow_local=False)
    import codeatlas.service as service_mod

    def boom(*a, **k):
        raise AssertionError("filesystem touched")

    monkeypatch.setattr(service_mod.Path, "is_dir", boom)
    assert client.post("/api/repos", json={"url": "\\\\attacker\\share"}).status_code == 400


def test_unc_paths_rejected_even_when_local_allowed(make_client):
    client, _ = make_client(allow_local=True)
    for bad in ["\\\\attacker\\share\\repo", "//attacker/share/repo"]:
        assert client.post("/api/repos", json={"url": bad}).status_code == 400


def test_file_endpoint_serves_only_indexed_files(make_client):
    client, _ = make_client()
    repo_id = client.post("/api/repos", json={"url": str(FIXTURE)}).json()["id"]
    _wait_ready(client, repo_id)
    for not_indexed in ["web/app.min.js", "node_modules/dep/index.js", "pkg/broken.py"]:
        r = client.get(f"/api/repos/{repo_id}/file", params={"path": not_indexed, "start": 1, "end": 2})
        assert r.status_code == 400, not_indexed


def test_repo_responses_hide_server_paths(make_client):
    client, _ = make_client()
    repo_id = client.post("/api/repos", json={"url": str(FIXTURE)}).json()["id"]
    info = _wait_ready(client, repo_id)
    assert "path" not in info
    assert all("path" not in r for r in client.get("/api/repos").json())


def test_untrusted_host_header_rejected(make_client):
    client, _ = make_client()
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_api_token_required_when_configured(make_client, settings):
    settings.api_token = "s3cret"
    client, _ = make_client()
    assert client.get("/api/health").status_code == 200  # health stays open
    assert client.get("/api/repos").status_code == 401
    assert client.get("/api/repos", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/api/repos", headers={"Authorization": "Bearer wrong"}).status_code == 401


@pytest.mark.parametrize("bad", ["\\\\host\\share", "//host/share", "\\/host/share", "/\\host\\share",
                                 "\\\\?\\C:\\x", "\\\\.\\pipe\\x"])
def test_mixed_separator_unc_paths_rejected(make_client, bad):
    client, _ = make_client(allow_local=True)
    assert client.post("/api/repos", json={"url": bad}).status_code == 400


def test_local_repos_gated_everywhere_when_disabled(make_client, settings):
    client, svc = make_client(allow_local=True)
    repo_id = client.post("/api/repos", json={"url": str(FIXTURE)}).json()["id"]
    _wait_ready(client, repo_id)
    svc.settings.allow_local_paths = False  # e.g. indexed with the CLI, then served over HTTP
    assert client.get("/api/repos").json() == []
    assert client.post("/api/ask", json={"repo_id": repo_id, "question": "keys"}).status_code == 400
    assert client.get(f"/api/eval/{repo_id}").status_code == 400
    r = client.get(f"/api/repos/{repo_id}/file", params={"path": "pkg/util.py", "start": 1, "end": 2})
    assert r.status_code == 400


def test_local_url_redacted_even_before_sha_is_known(make_client):
    client, svc = make_client()
    svc._put(RepoInfo(id="local__x", url="C:/secret/place/x", status="queued"))
    info = client.get("/api/repos/local__x").json()
    assert "secret" not in str(info) and info["url"] == "local:x"


def test_index_errors_do_not_leak_server_paths(make_client, tmp_path):
    client, svc = make_client()
    empty = tmp_path / "secret_dir" / "empty_repo"
    empty.mkdir(parents=True)
    repo_id = client.post("/api/repos", json={"url": str(empty)}).json()["id"]
    info = _wait_ready(client, repo_id)
    assert info["status"] == "error" and "secret_dir" not in info["error"] and str(tmp_path) not in info["error"]


def test_ui_is_served_with_revalidation(make_client):
    client, _ = make_client()
    r = client.get("/")
    assert r.status_code == 200 and "CodeAtlas" in r.text and r.headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"


def test_delete_removes_cloned_checkout(make_client):
    client, svc = make_client()
    from codeatlas.models import RepoInfo as RI

    clone = svc.settings.repos_dir / "acme__demo"
    clone.mkdir(parents=True)
    (clone / "a.py").write_text("x = 1\n")
    svc._put(RI(id="acme__demo", url="https://github.com/acme/demo", sha="abc", path=str(clone), status="ready"))
    assert client.delete("/api/repos/acme__demo").status_code == 204
    assert not clone.exists()
