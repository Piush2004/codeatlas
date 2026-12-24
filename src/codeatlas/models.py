"""Core data types shared across ingest, index, retrieval and answering."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Literal

ChunkKind = Literal["function", "method", "class", "module"]
RepoStatus = Literal["queued", "cloning", "chunking", "embedding", "ready", "error"]


def make_chunk_id(repo: str, path: str, start: int, end: int, qualname: str) -> str:
    return hashlib.sha1(f"{repo}:{path}:{start}:{end}:{qualname}".encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Chunk:
    """A unit of code. Lines are 1-based and inclusive; path is repo-relative with '/'."""

    id: str
    repo: str
    path: str
    lang: str
    kind: ChunkKind
    name: str
    qualname: str
    start_line: int
    end_line: int
    code: str
    calls: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()

    @classmethod
    def create(cls, *, repo: str, path: str, lang: str, kind: ChunkKind, name: str, qualname: str,
               start_line: int, end_line: int, code: str, calls=(), imports=()) -> Chunk:
        return cls(
            id=make_chunk_id(repo, path, start_line, end_line, qualname),
            repo=repo, path=path, lang=lang, kind=kind, name=name, qualname=qualname,
            start_line=start_line, end_line=end_line, code=code,
            calls=tuple(calls), imports=tuple(imports),
        )

    def embed_text(self) -> str:
        return f"{self.path} :: {self.qualname}\n{self.code}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["calls"], d["imports"] = list(self.calls), list(self.imports)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Chunk:
        d = dict(d)
        d["calls"], d["imports"] = tuple(d.get("calls", ())), tuple(d.get("imports", ()))
        return cls(**d)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: Literal["search", "rerank", "graph"] = "search"


@dataclass
class RepoInfo:
    id: str
    url: str
    sha: str = ""
    path: str = ""
    status: RepoStatus = "queued"
    n_files: int = 0
    n_chunks: int = 0
    error: str | None = None
    progress: float = 0.0  # 0..1 within the current status
    indexed_at: str | None = None
    languages: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_local(self) -> bool:
        return self.id.startswith("local__") or not self.url.startswith("https://github.com/")

    def public_dict(self) -> dict:
        """What the API returns: no server filesystem paths."""
        d = asdict(self)
        d.pop("path", None)
        if self.is_local:
            d["url"] = f"local:{self.id.removeprefix('local__')}"
        return d
