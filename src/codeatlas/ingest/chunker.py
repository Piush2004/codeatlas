"""Structure-aware chunking with tree-sitter.

One chunk per function, method and class header; leftover top-level code becomes "module" chunks.
Long chunks are split into overlapping line windows that keep the symbol's name.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache

import tree_sitter_javascript as ts_js
import tree_sitter_python as ts_py
import tree_sitter_typescript as ts_ts
from tree_sitter import Language, Node, Parser

from codeatlas.models import Chunk, ChunkKind

log = logging.getLogger(__name__)

MAX_LINES = 120
WINDOW = 80
OVERLAP = 20
MIN_MODULE_LINES = 2  # non-blank lines needed for a leftover run to become a module chunk
MAX_LINE_CHARS = 2000  # a longer line means generated/minified code: skip the file
MAX_CHUNK_CHARS = 8000  # code text per chunk is cut here (line range is kept)
MAX_CHUNKS_PER_FILE = 400
MAX_CALLS = 100  # call names recorded per definition


@lru_cache
def _parser(lang: str) -> Parser:
    capsule = {
        "python": ts_py.language,
        "javascript": ts_js.language,
        "typescript": ts_ts.language_typescript,
        "tsx": ts_ts.language_tsx,
    }[lang]()
    return Parser(Language(capsule))


@dataclass
class _Def:
    kind: ChunkKind
    name: str
    qualname: str
    start: int  # 0-based row, inclusive
    end: int
    node: Node
    calls: list[str] = field(default_factory=list)


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace") if node is not None and node.text else ""


# ---------- calls & imports ----------

_CALL_TYPES = {"call", "call_expression", "new_expression"}


def _callee_name(fn: Node | None) -> str:
    if fn is None:
        return ""
    if fn.type == "identifier":
        return _text(fn)
    if fn.type == "attribute":  # python a.b.c
        return _text(fn.child_by_field_name("attribute"))
    if fn.type == "member_expression":  # js a.b.c
        return _text(fn.child_by_field_name("property"))
    return ""


def _collect_calls(node: Node, skip: set[int] | None = None) -> list[str]:
    seen: dict[str, None] = {}
    stack = [node]
    while stack:
        n = stack.pop()
        if skip and n.id in skip:
            continue
        if len(seen) >= MAX_CALLS:
            break
        if n.type in _CALL_TYPES:
            target = n.child_by_field_name("function") or n.child_by_field_name("constructor")
            name = _callee_name(target)
            if name:
                seen.setdefault(name, None)
        stack.extend(reversed(n.children))
    return list(seen)


def _python_imports(root: Node) -> list[str]:
    out: list[str] = []
    for n in root.children:
        if n.type == "import_statement":
            for c in n.named_children:
                target = c.child_by_field_name("name") if c.type == "aliased_import" else c
                out.append(_text(target))
        elif n.type == "import_from_statement":
            module = _text(n.child_by_field_name("module_name"))
            for c in n.children_by_field_name("name"):
                if c.type == "aliased_import":
                    alias = _text(c.child_by_field_name("alias"))
                    out.append(f"{module}:{alias}")
                else:
                    out.append(f"{module}:{_text(c).split('.')[-1]}")
    return out


def _js_imports(root: Node) -> list[str]:
    out: list[str] = []
    for n in root.children:
        if n.type != "import_statement":
            continue
        source = _text(n.child_by_field_name("source")).strip("'\"`")
        for clause in (c for c in n.children if c.type == "import_clause"):
            stack = list(clause.children)
            while stack:
                c = stack.pop()
                if c.type == "import_specifier":
                    local = c.child_by_field_name("alias") or c.child_by_field_name("name")
                    out.append(f"{source}:{_text(local)}")
                elif c.type == "identifier":
                    out.append(f"{source}:{_text(c)}")
                else:
                    stack.extend(c.children)
        if not any(c.type == "import_clause" for c in n.children):
            out.append(source)
    return out


# ---------- definitions ----------


def _is_overload(n: Node) -> bool:
    """@overload / @t.overload / @typing.overload stubs carry no body worth retrieving."""
    if n.type != "decorated_definition":
        return False
    return any(c.type == "decorator" and _text(c).rstrip().endswith("overload") for c in n.children)


def _python_defs(root: Node) -> list[_Def]:
    defs: list[_Def] = []

    def unwrap(n: Node) -> tuple[Node, Node]:
        """(outer node incl. decorators, inner definition)."""
        if n.type == "decorated_definition":
            inner = n.child_by_field_name("definition")
            if inner is not None:
                return n, inner
        return n, n

    for top in root.children:
        outer, node = unwrap(top)
        if _is_overload(outer):
            continue
        if node.type == "function_definition":
            name = _text(node.child_by_field_name("name"))
            defs.append(_Def("function", name, name, outer.start_point.row, outer.end_point.row, outer))
        elif node.type == "class_definition":
            cname = _text(node.child_by_field_name("name"))
            body = node.child_by_field_name("body")
            methods: list[tuple[Node, Node]] = []
            if body is not None:
                for member in body.children:
                    m_outer, m = unwrap(member)
                    if m.type == "function_definition" and not _is_overload(m_outer):
                        methods.append((m_outer, m))
            header_end = (methods[0][0].start_point.row - 1) if methods else outer.end_point.row
            defs.append(_Def("class", cname, cname, outer.start_point.row, header_end, outer))
            for m_outer, m in methods:
                mname = _text(m.child_by_field_name("name"))
                defs.append(_Def("method", mname, f"{cname}.{mname}",
                                 m_outer.start_point.row, m_outer.end_point.row, m_outer))
    return defs


_JS_FUNC_VALUES = {"arrow_function", "function_expression", "function", "generator_function"}


def _js_defs(root: Node) -> list[_Def]:
    defs: list[_Def] = []
    for top in root.children:
        outer, node = top, top
        if top.type == "export_statement":
            inner = top.child_by_field_name("declaration")
            if inner is None:
                continue
            node = inner
        if node.type in ("function_declaration", "generator_function_declaration"):
            name = _text(node.child_by_field_name("name"))
            defs.append(_Def("function", name, name, outer.start_point.row, outer.end_point.row, outer))
        elif node.type in ("lexical_declaration", "variable_declaration"):
            for decl in node.named_children:
                if decl.type != "variable_declarator":
                    continue
                value = decl.child_by_field_name("value")
                if value is not None and value.type in _JS_FUNC_VALUES:
                    name = _text(decl.child_by_field_name("name"))
                    span = outer if len(node.named_children) == 1 else decl
                    defs.append(_Def("function", name, name, span.start_point.row, span.end_point.row, decl))
        elif node.type in ("class_declaration", "abstract_class_declaration"):
            cname = _text(node.child_by_field_name("name"))
            body = node.child_by_field_name("body")
            methods = [m for m in (body.children if body is not None else []) if m.type == "method_definition"]
            header_end = (methods[0].start_point.row - 1) if methods else outer.end_point.row
            defs.append(_Def("class", cname, cname, outer.start_point.row, header_end, outer))
            for m in methods:
                mname = _text(m.child_by_field_name("name"))
                defs.append(_Def("method", mname, f"{cname}.{mname}", m.start_point.row, m.end_point.row, m))
    return defs


def _trim(lines: list[str], start: int, end: int) -> tuple[int, int]:
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end].strip():
        end -= 1
    return start, end


def _windows(start: int, end: int) -> list[tuple[int, int]]:
    if end - start + 1 <= MAX_LINES:
        return [(start, end)]
    out, s, step = [], start, WINDOW - OVERLAP
    while True:
        e = min(s + WINDOW - 1, end)
        out.append((s, e))
        if e >= end:
            return out
        s += step


def chunk_file(repo: str, path: str, lang: str, text: str) -> list[Chunk]:
    """Split one source file into chunks. Returns [] if the file can't be parsed."""
    text = text.replace("\r\n", "\n")
    try:
        tree = _parser(lang).parse(text.encode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - a bad file must never stop indexing
        log.warning("skip %r: parse failed: %s", path, type(exc).__name__)
        return []
    lines = text.split("\n")
    if any(len(ln) > MAX_LINE_CHARS for ln in lines):
        log.info("skip %r: looks generated (line over %d chars)", path, MAX_LINE_CHARS)
        return []
    root = tree.root_node
    py = lang == "python"
    defs = _python_defs(root) if py else _js_defs(root)
    imports = tuple((_python_imports(root) if py else _js_imports(root))[:200])

    defs = defs[:MAX_CHUNKS_PER_FILE]  # bound the work before walking subtrees
    # Calls: a class header excludes its methods; everything else uses its own subtree.
    method_ids = {d.node.id for d in defs if d.kind == "method"}
    for d in defs:
        d.calls = _collect_calls(d.node, skip=method_ids if d.kind == "class" else None)

    chunks: list[Chunk] = []
    covered = [False] * len(lines)

    def emit(kind: ChunkKind, name: str, qualname: str, s: int, e: int, calls: list[str]) -> None:
        s, e = _trim(lines, s, min(e, len(lines) - 1))
        if e < s or not "".join(lines[s:e + 1]).strip():
            return
        for ws, we in _windows(s, e):
            if len(chunks) >= MAX_CHUNKS_PER_FILE:
                return
            code = "\n".join(lines[ws:we + 1])
            if len(code) > MAX_CHUNK_CHARS:
                code = code[:MAX_CHUNK_CHARS] + "\n# … (truncated)"
            chunks.append(Chunk.create(
                repo=repo, path=path, lang=lang, kind=kind, name=name, qualname=qualname,
                start_line=ws + 1, end_line=we + 1, code=code, calls=calls, imports=imports,
            ))

    for d in defs:
        emit(d.kind, d.name, d.qualname, d.start, d.end, d.calls)
        hi = d.end if d.kind != "class" else max(d.end, d.node.end_point.row)
        for row in range(d.start, min(hi, len(lines) - 1) + 1):
            covered[row] = True

    # Leftover top-level code, grouped into contiguous runs.
    run_start = None
    for row in range(len(lines) + 1):
        free = row < len(lines) and not covered[row]
        if free and run_start is None:
            run_start = row
        elif not free and run_start is not None:
            body = [ln for ln in lines[run_start:row] if ln.strip()]
            if len(body) >= MIN_MODULE_LINES:
                emit("module", "<module>", "<module>", run_start, row - 1, [])
            run_start = None

    chunks.sort(key=lambda c: (c.start_line, c.end_line))
    return chunks
