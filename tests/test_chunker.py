from pathlib import Path

import pytest

from codeatlas.ingest.chunker import chunk_file
from codeatlas.ingest.repo import iter_source_files, normalize_repo_url, repo_id_from_url

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _chunks(relpath: str, lang: str):
    text = (FIXTURE / relpath).read_text(encoding="utf-8")
    return {c.qualname: c for c in chunk_file("sample", relpath, lang, text)}


def test_iter_source_files_applies_skip_rules():
    files = {rel: lang for rel, lang, _ in iter_source_files(FIXTURE)}
    assert files == {
        "pkg/__init__.py": "python",
        "pkg/store.py": "python",
        "pkg/util.py": "python",
        "web/client.js": "javascript",
        "web/retry.ts": "typescript",
    }  # node_modules, *.min.js and the non-UTF-8 file are skipped


def test_python_chunks_and_line_ranges():
    cs = _chunks("pkg/store.py", "python")
    assert cs["Store"].kind == "class"
    assert (cs["Store"].start_line, cs["Store"].end_line) == (9, 10)  # header up to first method
    assert cs["Store.put"].kind == "method"
    assert (cs["Store.put"].start_line, cs["Store.put"].end_line) == (16, 20)
    assert cs["Store.put"].code.startswith("    def put(self, key, value):")
    assert cs["open_store"].kind == "function"
    assert (cs["open_store"].start_line, cs["open_store"].end_line) == (31, 33)
    module = [c for c in cs.values() if c.kind == "module"]
    assert module and module[0].start_line == 1


def test_python_calls_and_imports():
    cs = _chunks("pkg/store.py", "python")
    assert "_touch" in cs["Store.put"].calls
    assert "normalize_key" in cs["Store.put"].calls
    assert "pkg.util:normalize_key" in cs["Store.put"].imports
    assert "json" in cs["Store.save"].imports


def test_decorated_definition_starts_at_decorator():
    cs = _chunks("pkg/util.py", "python")
    assert cs["decorated"].start_line == 9


def test_js_and_ts_chunks():
    js = _chunks("web/client.js", "javascript")
    assert js["fetchUser"].kind == "function"
    assert (js["fetchUser"].start_line, js["fetchUser"].end_line) == (5, 8)
    assert "retry" in js["fetchUser"].calls
    assert "./retry.js:retry" in js["fetchUser"].imports
    assert js["formatName"].kind == "function"
    assert js["Cache.get"].kind == "method"
    ts = _chunks("web/retry.ts", "typescript")
    assert (ts["retry"].start_line, ts["retry"].end_line) == (1, 11)


def test_long_function_is_split_into_overlapping_windows():
    body = "\n".join(f"    x{i} = {i}" for i in range(300))
    text = f"def big():\n{body}\n"
    parts = [c for c in chunk_file("sample", "big.py", "python", text) if c.qualname == "big"]
    assert len(parts) == 5
    assert all(c.end_line - c.start_line + 1 <= 80 for c in parts)
    assert parts[0].start_line == 1 and parts[-1].end_line == 301
    assert parts[1].start_line == parts[0].end_line - 19  # 20-line overlap
    assert len({c.id for c in parts}) == 5


@pytest.mark.parametrize("url,expected", [
    ("https://github.com/pallets/click", "https://github.com/pallets/click.git"),
    ("https://github.com/pallets/click.git", "https://github.com/pallets/click.git"),
    ("pallets/click", "https://github.com/pallets/click.git"),
])
def test_normalize_repo_url(url, expected):
    assert normalize_repo_url(url) == expected
    assert repo_id_from_url(url) == "pallets__click"


@pytest.mark.parametrize("bad", ["--upload-pack=evil", "https://evil.com/a/b", "file:///etc", "a/b/c"])
def test_normalize_repo_url_rejects_unsafe_input(bad):
    with pytest.raises(ValueError):
        normalize_repo_url(bad)
