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


def test_symlinks_and_escaping_paths_are_skipped(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "ok.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    secret = tmp_path / "secret.py"
    secret.write_text("TOKEN = 'do-not-index'\n", encoding="utf-8")
    try:
        (root / "link.py").symlink_to(secret)
    except OSError:
        pytest.skip("symlinks not permitted on this machine")
    assert [rel for rel, _, _ in iter_source_files(root)] == ["ok.py"]


def test_read_is_bounded_by_max_bytes(tmp_path):
    (tmp_path / "big.py").write_text("x = 1\n" * 200, encoding="utf-8")  # 1200 bytes
    assert list(iter_source_files(tmp_path, max_bytes=1000)) == []
    assert len(list(iter_source_files(tmp_path, max_bytes=2000))) == 1


def test_generated_files_with_huge_lines_are_skipped():
    text = "var a = [" + ",".join(["1"] * 3000) + "];\nfunction f() { return a; }\n"
    assert chunk_file("s", "gen.js", "javascript", text) == []


def test_chunk_code_and_count_are_capped():
    from codeatlas.ingest import chunker

    wide = "\n".join(f"    v{i} = '{'y' * 150}'" for i in range(110))
    big = chunk_file("s", "wide.py", "python", f"def wide():\n{wide}\n")
    assert all(len(c.code) <= chunker.MAX_CHUNK_CHARS + 20 for c in big)
    many = "\n\n".join(f"def f{i}():\n    return {i}" for i in range(chunker.MAX_CHUNKS_PER_FILE + 50))
    assert len(chunk_file("s", "many.py", "python", many)) == chunker.MAX_CHUNKS_PER_FILE


def test_python_overload_stubs_are_skipped():
    text = (
        "import typing as t\n\n"
        "@t.overload\ndef f(x: int) -> int: ...\n\n"
        "@typing.overload\ndef f(x: str) -> str: ...\n\n"
        "def f(x):\n    return x\n"
    )
    fs = [c for c in chunk_file("s", "o.py", "python", text) if c.qualname == "f"]
    assert len(fs) == 1 and fs[0].start_line == 9
