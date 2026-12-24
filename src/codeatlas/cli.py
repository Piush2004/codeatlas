"""Command line: index repos, ask questions, run the eval, serve the web UI."""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.table import Table

from codeatlas.config import Settings
from codeatlas.retrieve.pipeline import EVAL_CONFIGS, RetrievalConfig

for _stream in (sys.stdout, sys.stderr):  # Windows pipes default to cp1252, which can't print "→" or code
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(help="CodeAtlas — ask questions about a codebase, get answers cited to file:line.",
                  no_args_is_help=True)
eval_app = typer.Typer(help="Generate and run the retrieval eval.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")
console = Console()
MANUAL_DIR = Path("evalsets")
_CTRL = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _safe(s) -> str:
    """Repo content is untrusted: drop terminal control sequences and escape Rich markup."""
    return escape(_CTRL.sub("", str(s)))


def make_service(allow_local: bool = True):
    from codeatlas.service import Service

    settings = Settings()
    settings.allow_local_paths = allow_local
    return Service(settings)


class _SafeFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return _CTRL.sub("", super().format(record))


def _setup_logging(verbose: bool) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_SafeFormatter("%(levelname)s %(message)s"))
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, handlers=[handler], force=True)


@app.command()
def index(source: Annotated[str, typer.Argument(help="GitHub URL, owner/name, or a local folder")],
          verbose: bool = False):
    """Clone (or read) a repo, chunk it, build the call graph and embed it."""
    _setup_logging(verbose)
    svc = make_service()
    try:
        with console.status(f"Indexing {source} …"):
            info = svc.add_repo(source, wait=True)
        if info.status != "ready":
            console.print(f"[red]Failed:[/] {_safe(info.error)}")
            raise typer.Exit(1)
        console.print(f"[green]Ready[/] {info.id}: {info.n_files} files, {info.n_chunks} chunks, "
                      f"{len(svc.graph(info.id).edges())} call edges · {info.languages}")
    finally:
        svc.close()


@app.command()
def repos():
    """List indexed repos."""
    svc = make_service()
    try:
        t = Table("id", "status", "files", "chunks", "sha", "indexed")
        for r in svc.list_repos():
            t.add_row(r.id, r.status, str(r.n_files), str(r.n_chunks), r.sha[:8], r.indexed_at or "")
        console.print(t)
    finally:
        svc.close()


@app.command()
def ask(repo: str, question: str,
        mode: Annotated[str, typer.Option(help="dense | bm25 | hybrid")] = "hybrid",
        rerank: bool = True, graph: bool = True,
        show_context: Annotated[bool, typer.Option(help="Print the retrieved chunks")] = False):
    """Answer a question about an indexed repo."""
    svc = make_service()
    try:
        ans = svc.ask(repo, question, RetrievalConfig(mode=mode, rerank=rerank, graph=graph))  # type: ignore[arg-type]
        console.print(Markdown(_CTRL.sub("", ans.text)))
        for c in ans.citations:
            console.print(f"  [cyan]\\[{c.n}][/] {_safe(c.path)}:{c.start_line}-{c.end_line} ({_safe(c.qualname)})"
                          + (f"  {_safe(c.url)}" if c.url else ""))
        if show_context:
            for i, h in enumerate(ans.hits, 1):
                console.print(f"  ctx \\[{i}] {h.source:6} {h.score:7.3f}  {_safe(h.chunk.path)}:{h.chunk.start_line}"
                              f"-{h.chunk.end_line} {_safe(h.chunk.qualname)}")
        console.print(f"[dim]{ans.config} · " + " · ".join(f"{k} {v:.0f}" for k, v in ans.timings.items()) + "[/]")
    finally:
        svc.close()


@eval_app.command("gen")
def eval_gen(repo: str, single: int = 40, multi: int = 20, seed: int = 0):
    """Generate leak-filtered single-hop and multi-hop questions with the LLM."""
    from codeatlas.eval.generate import generate

    svc = make_service()
    try:
        with console.status("Writing questions with the LLM …"):
            items = generate(svc, repo, n_single=single, n_multi=multi, seed=seed)
        console.print(f"[green]{len(items)} questions[/] "
                      f"({sum(i.kind == 'single' for i in items)} single, {sum(i.kind == 'multi' for i in items)} "
                      f"multi) → {svc.settings.eval_dir / repo / 'questions.json'}")
    finally:
        svc.close()


@eval_app.command("run")
def eval_run(repo: str, answers: Annotated[bool, typer.Option(help="Also run end-to-end answer checks")] = False):
    """Run all retrieval configurations over the eval set and print the comparison."""
    from codeatlas.eval.generate import load_items, load_manual
    from codeatlas.eval.run import run_answer_eval, run_eval

    svc = make_service()
    try:
        qpath = svc.settings.eval_dir / repo / "questions.json"
        items = load_items(qpath) if qpath.exists() else []
        manual = MANUAL_DIR / f"{repo}.manual.json"
        if manual.exists():
            items += load_manual(svc, repo, manual)
        if not items:
            console.print(f"[red]No questions.[/] Run: codeatlas eval gen {repo}")
            raise typer.Exit(1)
        with console.status(f"Running {len(EVAL_CONFIGS)} configs × {len(items)} questions …"):
            res = run_eval(svc, repo, items, EVAL_CONFIGS)
        t = Table("config", "R@1", "R@5", "R@8", "MRR@8", "multi all@8", "p50 ms", "p95 ms",
                  title=f"{repo} · {len(items)} questions")
        for row in res["configs"]:
            a, m = row["metrics"]["all"], row["metrics"]["multi"]
            t.add_row(row["name"], f"{a['recall@1']:.2f}", f"{a['recall@5']:.2f}", f"{a['recall@8']:.2f}",
                      f"{a['mrr@8']:.2f}", f"{m.get('all_gold@8', 0):.2f}",
                      f"{row['latency_ms']['p50']:.0f}", f"{row['latency_ms']['p95']:.0f}")
        console.print(t)
        if answers:
            with console.status("Answer-level checks with the LLM …"):
                out = run_answer_eval(svc, repo, items, EVAL_CONFIGS[-1])
            console.print(out)
    finally:
        svc.close()


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the web UI and API."""
    import uvicorn

    from codeatlas.api.app import create_app
    from codeatlas.service import Service

    _setup_logging(True)
    settings = Settings()
    if host not in ("127.0.0.1", "localhost", "::1") and not settings.api_token and not settings.allow_unauthenticated:
        console.print("[red]Refusing to listen on a non-loopback address without CODEATLAS_API_TOKEN.[/] "
                      "Set a token, or CODEATLAS_ALLOW_UNAUTHENTICATED=1 if the port is only reachable locally.")
        raise typer.Exit(2)
    svc = Service(settings)
    console.print(f"CodeAtlas on http://{host}:{port}  (LLM {settings.llm_base_url} · {settings.llm_model})")
    uvicorn.run(create_app(svc), host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
