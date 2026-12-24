"""Build an eval set from the repo itself.

single-hop: one function/method -> a plain-English question it answers. Gold = that chunk.
multi-hop:  a resolved call edge A -> B -> a question that needs both. Gold = {A, B}.

Questions that mention the symbol's name (or any part of it), or any code-like identifier, are dropped:
otherwise keyword search would "win" by string matching and the numbers would mean nothing.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from codeatlas.index.embed import code_terms
from codeatlas.models import Chunk

MIN_LINES = 3
MAX_CODE_CHARS = 3500
ATTEMPTS_PER_ITEM = 3  # LLM calls allowed per wanted question; bounds cost when the leak filter rejects a lot

SINGLE_PROMPT = """Below is one function from a codebase.

Write ONE question that a developer new to this codebase might ask, whose answer is this function.
Describe the behaviour in plain English; the question must make sense to someone who has not seen the code.
Do NOT use any identifier names, file names, or code from it
(no function, class, variable or parameter names). Output only the question, nothing else.

{doc}```{lang}
{code}
```"""

MULTI_PROMPT = """Below are two functions from a codebase. The first one calls the second.

Write ONE question a developer might ask whose full answer needs BOTH functions: how the first one's
behaviour depends on what the second one does. The question must make sense on its own to someone who has
never seen these functions, so describe the behaviour, never "the first function" or "this code".
Plain English only. Do NOT use any identifier names, file names, or code. Output only the question.

Function 1:
```{lang}
{code_a}
```

Function 2:
```{lang_b}
{code_b}
```"""

_PY_DOC = re.compile(r'^[^\n]*\n\s*(?:[rRuU]?)("""|\'\'\')(.*?)\1', re.DOTALL)
# Questions that point at the prompt ("the first function", "this file") are meaningless to a real user.
_SELF_REF = re.compile(
    r"\b(the (first|second|above|given|following|provided) (function|method|code|snippet|one)s?"
    r"|th(is|ese) (function|method|file|code|snippet|class)e?s?|function [12]|the (first|second) one)\b",
    re.I,
)
_IDENT_LIKE = re.compile(r"`|\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Za-z]+\.[A-Za-z_]+\(|\w+\(\)")


@dataclass
class GoldSpan:
    path: str
    start_line: int
    end_line: int


@dataclass
class EvalItem:
    qid: str
    question: str
    kind: str  # "single" | "multi" | "manual"
    gold: list[GoldSpan]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> EvalItem:
        return cls(d["qid"], d["question"], d["kind"], [GoldSpan(**g) for g in d["gold"]])


def extract_docstring(code: str, lang: str) -> str:
    if lang != "python":
        return ""
    m = _PY_DOC.match(code)
    return m.group(2).strip() if m else ""


def _jsdoc(repo_path: str, chunk: Chunk) -> str:
    """The /** ... */ block that ends right above a JS/TS function, if any."""
    try:
        lines = (Path(repo_path) / chunk.path).read_text(encoding="utf-8").split("\n")
    except OSError:
        return ""
    i = chunk.start_line - 2
    if i < 0 or not lines[i].strip().endswith("*/"):
        return ""
    end = i
    while i >= 0 and "/**" not in lines[i]:
        i -= 1
    return "\n".join(lines[max(i, 0):end + 1]) if i >= 0 else ""


def _name_terms(qualnames: list[str]) -> set[str]:
    terms: set[str] = set()
    for q in qualnames:
        for part in q.split("."):
            whole = part.lower()
            terms.add(whole)
            terms.update(t for t in code_terms(part) if len(t) >= 4 or t == whole)
    return terms


def leaks(question: str, qualnames: list[str]) -> bool:
    """True if the question names the target symbol(s) or contains anything that looks like code."""
    if _IDENT_LIKE.search(question) or _SELF_REF.search(question):
        return True
    words = set(code_terms(question))
    return bool(words & _name_terms(qualnames))


def _clean(q: str) -> str:
    q = q.strip().strip('"').strip()
    q = q.splitlines()[0].strip() if q else q
    return re.sub(r"^(question|q)\s*[:\-]\s*", "", q, flags=re.I)


def _eligible(c: Chunk) -> bool:
    lines = c.end_line - c.start_line + 1
    low = c.path.lower()
    return (c.kind in ("function", "method") and lines >= MIN_LINES and not c.name.startswith("__")
            and "test" not in low and "example" not in low and "/docs/" not in f"/{low}")


def generate(service, repo_id: str, n_single: int = 40, n_multi: int = 20, seed: int = 0) -> list[EvalItem]:
    info = service.ready_repo(repo_id)
    chunks = [c for c in service.store.all_chunks(repo_id)]
    by_id = {c.id: c for c in chunks}
    rng = random.Random(seed)
    items: list[EvalItem] = []

    # Single-hop: prefer documented functions (better questions), whole symbols only (first window).
    cands = sorted((c for c in chunks if _eligible(c) and c.end_line - c.start_line < 80), key=lambda c: c.id)
    documented = [c for c in cands if extract_docstring(c.code, c.lang) or _jsdoc(info.path, c)]
    doc_ids = {c.id for c in documented}
    rest = [c for c in cands if c.id not in doc_ids]
    rng.shuffle(documented)
    rng.shuffle(rest)
    for attempt, c in enumerate(documented + rest):
        if sum(i.kind == "single" for i in items) >= n_single or attempt >= ATTEMPTS_PER_ITEM * n_single:
            break
        doc = extract_docstring(c.code, c.lang) or _jsdoc(info.path, c)
        prompt = SINGLE_PROMPT.format(doc=f"Its documentation:\n{doc}\n\n" if doc else "", lang=c.lang,
                                      code=c.code[:MAX_CODE_CHARS])
        q = _clean(service.llm.chat([{"role": "user", "content": prompt}], temperature=0.3))
        if q and not leaks(q, [c.qualname]):
            items.append(EvalItem(f"s{len(items):03d}", q, "single", [GoldSpan(c.path, c.start_line, c.end_line)]))

    # Multi-hop: resolved call edges between two eligible symbols in different chunks.
    graph = service.graph(repo_id)
    edges = [(by_id[a], by_id[b]) for a, b in graph.edges() if a in by_id and b in by_id
             and _eligible(by_id[a]) and _eligible(by_id[b])]
    rng.shuffle(edges)
    used: set[str] = set()
    attempts = 0
    for a, b in edges:
        if sum(i.kind == "multi" for i in items) >= n_multi or attempts >= ATTEMPTS_PER_ITEM * n_multi:
            break
        if a.id in used:  # spread questions over different callers
            continue
        attempts += 1
        prompt = MULTI_PROMPT.format(lang=a.lang, code_a=a.code[:MAX_CODE_CHARS // 2], lang_b=b.lang,
                                     code_b=b.code[:MAX_CODE_CHARS // 2])
        q = _clean(service.llm.chat([{"role": "user", "content": prompt}], temperature=0.3))
        if q and not leaks(q, [a.qualname, b.qualname]):
            used.add(a.id)
            items.append(EvalItem(f"m{len(items):03d}", q, "multi", [GoldSpan(a.path, a.start_line, a.end_line),
                                                                     GoldSpan(b.path, b.start_line, b.end_line)]))

    save_items(service.settings.eval_dir / repo_id / "questions.json", items)
    return items


def save_items(path: Path, items: list[EvalItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([i.to_dict() for i in items], indent=2), encoding="utf-8")


def load_items(path: Path) -> list[EvalItem]:
    return [EvalItem.from_dict(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def load_manual(service, repo_id: str, path: Path) -> list[EvalItem]:
    """Hand-written questions whose gold is given as "path::qualname" symbols, resolved to current line spans.

    Symbols survive upstream line changes; items whose symbols no longer exist are dropped (logged in the count).
    """
    chunks = service.store.all_chunks(repo_id)
    spans: dict[str, GoldSpan] = {}
    for c in sorted(chunks, key=lambda c: c.start_line):
        key = f"{c.path}::{c.qualname}"
        if key in spans:  # windows of one long symbol: widen the span
            g = spans[key]
            spans[key] = GoldSpan(g.path, min(g.start_line, c.start_line), max(g.end_line, c.end_line))
        else:
            spans[key] = GoldSpan(c.path, c.start_line, c.end_line)
    items: list[EvalItem] = []
    for i, d in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        gold = [spans[s] for s in d["symbols"] if s in spans]
        if gold and len(gold) == len(d["symbols"]):
            items.append(EvalItem(f"h{i:03d}", d["question"], "manual", gold))
    return items
