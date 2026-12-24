from typer.testing import CliRunner

import codeatlas.cli as cli
from codeatlas.answer.llm import FakeLLM
from codeatlas.index.embed import FakeEmbedder
from codeatlas.retrieve.rerank import FakeReranker
from codeatlas.service import Service
from tests.conftest import FIXTURE


def test_index_ask_and_eval_flow(settings, monkeypatch):
    settings.allow_local_paths = True

    def reply(messages):
        if "Write ONE question" in messages[-1]["content"]:
            return "Which routine tidies a messy label into a lowercase form?"
        return "Keys are lowercased [1]."

    monkeypatch.setattr(cli, "make_service", lambda allow_local=True: Service(
        settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM(reply)))
    monkeypatch.setattr(cli, "MANUAL_DIR", settings.data_dir / "none")
    run = CliRunner().invoke
    r = run(cli.app, ["index", str(FIXTURE)])
    assert r.exit_code == 0, r.output
    assert "Ready" in r.output and "local__sample_repo" in r.output
    r = run(cli.app, ["ask", "local__sample_repo", "how are keys normalized?", "--show-context"])
    assert r.exit_code == 0, r.output
    assert "Keys are lowercased" in r.output and "ctx [1]" in r.output
    r = run(cli.app, ["eval", "gen", "local__sample_repo", "--single", "2", "--multi", "1"])
    assert r.exit_code == 0, r.output
    r = run(cli.app, ["eval", "run", "local__sample_repo"])
    assert r.exit_code == 0, r.output
    assert "bm25" in r.output and "R@5" in r.output


def test_safe_strips_markup_and_control_chars():
    assert cli._safe("[red]x[/]\x1b[31mevil\x07") == "\\[red]x\\[/]evil"  # whole ANSI sequence and BEL removed


def test_serve_refuses_public_host_without_token(monkeypatch):
    monkeypatch.delenv("CODEATLAS_API_TOKEN", raising=False)
    monkeypatch.delenv("CODEATLAS_ALLOW_UNAUTHENTICATED", raising=False)
    r = CliRunner().invoke(cli.app, ["serve", "--host", "0.0.0.0"])
    assert r.exit_code == 2 and "Refusing" in r.output
