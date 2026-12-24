"""Owns repo registry, indexing jobs, graphs, vector store and answering. The API and CLI both use this."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

from codeatlas.answer.answerer import Answer, Answerer
from codeatlas.answer.llm import LLM, OpenAICompatLLM
from codeatlas.config import Settings
from codeatlas.index.embed import Embedder, FastEmbedder
from codeatlas.index.store import VectorStore
from codeatlas.ingest.chunker import chunk_file
from codeatlas.ingest.graph import CodeGraph
from codeatlas.ingest.repo import _rmtree, clone_repo, iter_source_files, normalize_repo_url, repo_id_from_url
from codeatlas.models import Chunk, Hit, RepoInfo
from codeatlas.retrieve.pipeline import RetrievalConfig, Retriever
from codeatlas.retrieve.rerank import CrossEncoderReranker, Reranker

log = logging.getLogger(__name__)
BUSY = {"queued", "cloning", "chunking", "embedding"}
MAX_SNIPPET_LINES = 400


class RepoNotFound(LookupError):
    pass


class RepoNotReady(RuntimeError):
    pass


class BadRequest(ValueError):
    pass


class Service:
    def __init__(self, settings: Settings, embedder: Embedder | None = None, reranker: Reranker | None = None,
                 llm: LLM | None = None):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or FastEmbedder(settings)
        self.reranker = reranker or CrossEncoderReranker(settings)
        self.llm = llm or OpenAICompatLLM(settings.llm_base_url, settings.llm_model, settings.llm_api_key,
                                          settings.llm_timeout_s, settings.llm_reasoning_effort)
        self.store = VectorStore(settings, self.embedder)
        self._lock = threading.RLock()
        self._registry_path = settings.data_dir / "repos.json"
        self._repos: dict[str, RepoInfo] = self._load_registry()
        self._graphs: dict[str, CodeGraph] = {}
        self._jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer")  # one index job at a time
        self.retriever = Retriever(self.store, self.reranker, self.graph)
        self.answerer = Answerer(self.retriever, self.llm, self.get_repo)

    # ---------- registry ----------
    def _load_registry(self) -> dict[str, RepoInfo]:
        if not self._registry_path.exists():
            return {}
        repos = {d["id"]: RepoInfo(**d) for d in json.loads(self._registry_path.read_text(encoding="utf-8"))}
        for r in repos.values():  # a job that was running when the process died will never finish
            if r.status in BUSY:
                r.status, r.error = "error", "Indexing was interrupted. Add the repo again to re-index."
        return repos

    def _save_registry(self) -> None:
        tmp = self._registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([r.to_dict() for r in self._repos.values()], indent=2), encoding="utf-8")
        tmp.replace(self._registry_path)

    def _put(self, info: RepoInfo) -> None:
        with self._lock:
            self._repos[info.id] = info
            self._save_registry()

    def _update(self, repo_id: str, **fields) -> None:
        with self._lock:
            info = self._repos[repo_id]
            for k, v in fields.items():
                setattr(info, k, v)
            self._save_registry()

    def list_repos(self) -> list[RepoInfo]:
        with self._lock:
            repos = sorted(self._repos.values(), key=lambda r: r.id)
        return [r for r in repos if self.settings.allow_local_paths or not r.is_local]

    def get_repo(self, repo_id: str) -> RepoInfo:
        with self._lock:
            if repo_id not in self._repos:
                raise RepoNotFound(f"Unknown repo {repo_id!r}")
            return self._repos[repo_id]

    def accessible_repo(self, repo_id: str) -> RepoInfo:
        """get_repo plus the local-folder gate, for every read path (ask, retrieve, snippets, eval)."""
        info = self.get_repo(repo_id)
        if info.is_local and not self.settings.allow_local_paths:
            raise BadRequest("Local folders are disabled on this server")
        return info

    def ready_repo(self, repo_id: str) -> RepoInfo:
        info = self.accessible_repo(repo_id)
        if info.status in BUSY:
            raise RepoNotReady(f"{repo_id} is still indexing ({info.status})")
        if info.status != "ready":
            raise RepoNotReady(f"{repo_id} failed to index: {info.error}")
        return info

    # ---------- indexing ----------
    def _resolve_source(self, url: str) -> tuple[str, str, Path | None]:
        """(repo_id, canonical url, local path or None)."""
        url = url.strip()
        if self.settings.allow_local_paths and not url.startswith(("https://", "http://")):
            norm = url.replace("\\", "/")
            if norm.startswith(("//", "/?", "/.")) or PureWindowsPath(url).drive.startswith(("\\\\", "//")):
                raise BadRequest("Network and device paths are not allowed")  # never stat them: NTLM leak
            p = Path(url).expanduser()
            if p.is_dir():
                return f"local__{p.resolve().name}".lower(), str(p.resolve()), p.resolve()
        try:
            return repo_id_from_url(url), normalize_repo_url(url).removesuffix(".git"), None
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc

    def add_repo(self, url: str, wait: bool = False) -> RepoInfo:
        repo_id, canonical, local = self._resolve_source(url)
        with self._lock:
            existing = self._repos.get(repo_id)
            if existing and existing.status in BUSY:
                return existing
            info = RepoInfo(id=repo_id, url=canonical, status="queued")
            self._put(info)
        fut: Future = self._jobs.submit(self._index, repo_id, canonical, local)
        if wait:
            fut.result()
        return self.get_repo(repo_id)

    def _index(self, repo_id: str, url: str, local: Path | None) -> None:
        try:
            if local is None:
                self._update(repo_id, status="cloning", progress=0.0)
                path, sha = clone_repo(url, (self.settings.repos_dir / repo_id).resolve())
            else:
                path, sha = local, "local"
            self._update(repo_id, status="chunking", sha=sha, path=str(path))
            chunks: list[Chunk] = []
            langs: Counter[str] = Counter()
            n_files = 0
            for rel, lang, text in iter_source_files(path, self.settings.max_file_bytes):
                n_files += 1
                langs[lang] += 1
                chunks.extend(chunk_file(repo_id, rel, lang, text))
            if not chunks:
                raise RuntimeError("No Python, JavaScript or TypeScript code found")
            graph = CodeGraph.build(chunks)
            graph.save(self.settings.graphs_dir / f"{repo_id}.json")
            self._files_path(repo_id).write_text(json.dumps(sorted({c.path for c in chunks})), encoding="utf-8")
            with self._lock:
                self._graphs[repo_id] = graph
            self._update(repo_id, status="embedding", n_files=n_files, n_chunks=len(chunks),
                         languages=dict(langs), progress=0.0)
            self.store.index(repo_id, chunks,
                             progress=lambda done, total: self._update(repo_id, progress=round(done / total, 3)))
            self._update(repo_id, status="ready", progress=1.0, error=None,
                         indexed_at=datetime.now(UTC).isoformat(timespec="seconds"))
            log.info("indexed %s: %d files, %d chunks, %d edges", repo_id, n_files, len(chunks), len(graph.edges()))
        except Exception as exc:  # noqa: BLE001 - surface any failure on the repo card
            log.exception("indexing %s failed", repo_id)
            self._update(repo_id, status="error", error=self._scrub(f"{type(exc).__name__}: {exc}")[:300])

    def _scrub(self, msg: str) -> str:
        """Remove server filesystem locations from a message shown to API clients."""
        for p in {str(self.settings.data_dir.resolve()), str(self.settings.data_dir)}:
            msg = msg.replace(p, "<data>")
        return re.sub(r"(?:[A-Za-z]:)?[\\/][^\s'\"]*[\\/][^\s'\"]*", "<path>", msg)

    def graph(self, repo_id: str) -> CodeGraph:
        with self._lock:
            g = self._graphs.get(repo_id)
            if g is None:
                path = self.settings.graphs_dir / f"{repo_id}.json"
                g = CodeGraph.load(path) if path.exists() else CodeGraph.empty()
                self._graphs[repo_id] = g
            return g

    def _files_path(self, repo_id: str) -> Path:
        return self.settings.graphs_dir / f"{repo_id}.files.json"

    def indexed_files(self, repo_id: str) -> set[str]:
        p = self._files_path(repo_id)
        return set(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else set()

    def delete_repo(self, repo_id: str) -> None:
        info = self.get_repo(repo_id)
        if info.status in BUSY:
            raise RepoNotReady(f"{repo_id} is still indexing")
        self.store.delete(repo_id)
        with self._lock:
            self._repos.pop(repo_id, None)
            self._graphs.pop(repo_id, None)
            self._save_registry()
        (self.settings.graphs_dir / f"{repo_id}.json").unlink(missing_ok=True)
        self._files_path(repo_id).unlink(missing_ok=True)
        if not info.is_local and info.path:  # our own clone; never delete a user's local folder
            clone = Path(info.path).resolve()
            if clone.is_relative_to(self.settings.repos_dir.resolve()):
                _rmtree(clone)

    # ---------- querying ----------
    def ask(self, repo_id: str, question: str, cfg: RetrievalConfig) -> Answer:
        self.ready_repo(repo_id)
        return self.answerer.ask(repo_id, question, cfg)

    def retrieve(self, repo_id: str, question: str, cfg: RetrievalConfig) -> tuple[list[Hit], dict[str, float]]:
        self.ready_repo(repo_id)
        return self.retriever.retrieve(repo_id, question, cfg)

    def read_snippet(self, repo_id: str, path: str, start: int, end: int) -> dict:
        info = self.ready_repo(repo_id)
        if path not in self.indexed_files(repo_id):  # only files the indexer accepted, never arbitrary ones
            raise BadRequest("path is not an indexed file of this repo")
        root = Path(info.path).resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise BadRequest("path is outside the repo or not a file")
        start = max(1, start)
        end = max(start, min(end, start + MAX_SNIPPET_LINES - 1))
        with open(target, encoding="utf-8", errors="replace") as fh:
            lines = fh.read(self.settings.max_file_bytes).replace("\r\n", "\n").split("\n")
        return {"path": path, "start": start, "end": min(end, len(lines)), "total_lines": len(lines),
                "lines": lines[start - 1:end]}

    def llm_ok(self) -> bool:
        ping = getattr(self.llm, "ping", None)
        return bool(ping()) if ping else True

    def close(self) -> None:
        self._jobs.shutdown(wait=True, cancel_futures=True)
        self.store.close()
