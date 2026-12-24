"""A lightweight call graph between chunks, resolved by name.

Resolution order for a call `foo` made inside chunk C (file F):
  1. a method of C's own class named foo (self.foo())
  2. a unique symbol named foo defined in F
  3. a unique symbol named foo in a file matching an import of foo in F
  4. a symbol named foo that is unique across the repo
Ambiguous names are dropped rather than guessed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

from codeatlas.models import Chunk

_IGNORED = {"print", "len", "str", "int", "dict", "list", "set", "isinstance", "super", "range", "open",
            "require", "console", "log", "push", "map", "filter", "get", "then", "toString", "String"}


def _module_matches(path: str, module: str) -> bool:
    """Does an import spec ('pkg.util', './retry.js', '../lib/x') plausibly point at this file path?"""
    stem = list(PurePosixPath(path).with_suffix("").parts)
    if module.startswith("."):  # relative JS/TS import: compare the last path segment
        last = PurePosixPath(module).with_suffix("").name
        if not last:
            return False
        if stem[-1] == last:
            return True
        return stem[-1] == "index" and len(stem) > 1 and stem[-2] == last
    parts = module.split(".")  # python dotted module
    if stem[-1] == "__init__":
        stem = stem[:-1]
    if len(stem) >= len(parts) and stem[-len(parts):] == parts:
        return True
    return bool(stem) and stem[-1] == parts[-1]


class CodeGraph:
    def __init__(self, out_edges: dict[str, list[str]], chunk_ids_by_qual: dict[tuple[str, str], list[str]]):
        self.out_edges = {k: list(v) for k, v in out_edges.items()}
        self.in_edges: dict[str, list[str]] = defaultdict(list)
        for src, dsts in self.out_edges.items():
            for d in dsts:
                self.in_edges[d].append(src)
        self.chunk_ids_by_qual = chunk_ids_by_qual

    # ---- construction ----
    @classmethod
    def build(cls, chunks: list[Chunk]) -> CodeGraph:
        defs = [c for c in chunks if c.kind in ("function", "method", "class")]
        by_qual: dict[tuple[str, str], list[str]] = defaultdict(list)  # (path, qualname) -> ids (windows)
        by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        classes: set[tuple[str, str]] = set()
        for c in defs:
            by_qual[(c.path, c.qualname)].append(c.id)
            by_name[c.name].add((c.path, c.qualname))
            if c.kind == "class":
                classes.add((c.path, c.qualname))

        out: dict[str, list[str]] = {}
        for c in chunks:
            targets: list[str] = []
            for call in c.calls:
                if call in _IGNORED:
                    continue
                key = cls._resolve(c, call, by_name)
                if key is None or key == (c.path, c.qualname):
                    continue
                if key in classes:  # Thing(...) runs Thing.__init__ (or constructor), not the class docstring
                    for ctor in ("__init__", "constructor"):
                        if (key[0], f"{key[1]}.{ctor}") in by_qual:
                            key = (key[0], f"{key[1]}.{ctor}")
                            break
                tid = by_qual[key][0]  # first window of the target symbol
                if tid != c.id and tid not in targets:
                    targets.append(tid)
            if targets:
                out[c.id] = targets
        return cls(out, dict(by_qual))

    @staticmethod
    def _resolve(c: Chunk, call: str, by_name: dict[str, set[tuple[str, str]]]) -> tuple[str, str] | None:
        cands = by_name.get(call)
        if not cands:
            return None
        if c.kind == "method" and "." in c.qualname:
            own = (c.path, f"{c.qualname.rsplit('.', 1)[0]}.{call}")
            if own in cands:
                return own
        same_file = [k for k in cands if k[0] == c.path]
        if len(same_file) == 1:
            return same_file[0]
        if len(same_file) > 1:
            return None
        modules = [imp.rsplit(":", 1)[0] for imp in c.imports if imp.endswith(f":{call}")]
        if modules:
            via = [k for k in cands if any(_module_matches(k[0], m) for m in modules)]
            if len(via) == 1:
                return via[0]
        if len(cands) == 1:
            return next(iter(cands))
        return None

    # ---- queries ----
    def callees(self, chunk_id: str) -> list[str]:
        return list(self.out_edges.get(chunk_id, []))

    def callers(self, chunk_id: str) -> list[str]:
        return list(self.in_edges.get(chunk_id, []))

    def neighbors(self, chunk_id: str, limit: int = 4, hub_limit: int | None = None) -> list[str]:
        """Callees then callers. Hubs (called from more than hub_limit places, e.g. logging helpers) are skipped:
        they are related to everything, so they explain nothing about this chunk."""
        out: list[str] = []
        for n in self.callees(chunk_id) + self.callers(chunk_id):
            if n == chunk_id or n in out:
                continue
            if hub_limit is not None and len(self.in_edges.get(n, ())) > hub_limit:
                continue
            out.append(n)
        return out[:limit]

    def edges(self) -> list[tuple[str, str]]:
        return sorted((s, d) for s, ds in self.out_edges.items() for d in ds)

    # ---- persistence ----
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"out_edges": self.out_edges,
                "by_qual": [[p, q, ids] for (p, q), ids in self.chunk_ids_by_qual.items()]}
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CodeGraph:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["out_edges"], {(p, q): ids for p, q, ids in data["by_qual"]})

    @classmethod
    def empty(cls) -> CodeGraph:
        return cls({}, {})
