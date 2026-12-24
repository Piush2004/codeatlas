"""Fetch a repository and walk its source files."""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path

log = logging.getLogger(__name__)

EXTENSIONS = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".tsx": "tsx",
}
SKIP_DIRS = {
    ".git", "node_modules", "dist", "build", "venv", ".venv", "env", "__pycache__", ".tox",
    ".mypy_cache", ".pytest_cache", "site-packages", "vendor", "third_party", "coverage", ".next",
}
SKIP_SUFFIXES = (".min.js", ".d.ts", ".bundle.js")

# owner/name, each GitHub-legal: letters, digits, '-', '_', '.' (not starting with '-' or '.').
_NAME = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}"
_GITHUB_URL = re.compile(rf"^https://github\.com/(?P<owner>{_NAME})/(?P<name>{_NAME}?)(?:\.git)?/?$")
_SHORTHAND = re.compile(rf"^(?P<owner>{_NAME})/(?P<name>{_NAME})$")


def _parse(url: str) -> tuple[str, str]:
    url = url.strip()
    m = _GITHUB_URL.match(url) or _SHORTHAND.match(url)
    if not m:
        raise ValueError(f"Not a public GitHub repo URL: {url!r} (expected https://github.com/owner/name)")
    name = m["name"].removesuffix(".git")
    if not name:
        raise ValueError(f"Not a public GitHub repo URL: {url!r}")
    return m["owner"], name


def normalize_repo_url(url: str) -> str:
    owner, name = _parse(url)
    return f"https://github.com/{owner}/{name}.git"


def repo_id_from_url(url: str) -> str:
    owner, name = _parse(url)
    return f"{owner}__{name}".lower()


def github_web_base(url: str) -> str | None:
    try:
        owner, name = _parse(url)
    except ValueError:
        return None
    return f"https://github.com/{owner}/{name}"


def _rmtree(path: Path) -> None:
    def onexc(func, p, _exc):  # git marks pack files read-only on Windows
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if path.exists():
        shutil.rmtree(path, onexc=onexc)


def clone_repo(url: str, dest: Path, timeout_s: int = 600) -> tuple[Path, str]:
    """Shallow-clone a GitHub repo into dest (replacing it) and return (path, commit sha)."""
    clean = normalize_repo_url(url)
    _rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(
        # core.symlinks=false: links in an untrusted repo are checked out as plain text files.
        ["git", "-c", "core.symlinks=false", "clone", "--quiet", "--depth", "1", "--single-branch", "--", clean,
         str(dest)],
        capture_output=True, text=True, timeout=timeout_s, env=env,
    )
    if proc.returncode != 0:
        detail = proc.stderr.replace(str(dest), "<dest>").strip()[-300:]
        raise RuntimeError(f"git clone failed: {detail}")
    sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return dest, sha


def iter_source_files(root: Path, max_bytes: int = 500_000) -> Iterator[tuple[str, str, str]]:
    """Yield (relpath with '/', language, text) for supported, non-vendored, UTF-8 source files.

    The repo is untrusted: symlinks and anything resolving outside root are skipped, and reads are bounded.
    """
    root_real = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root):  # os.walk does not follow dir symlinks
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for fn in sorted(filenames):
            lang = EXTENSIONS.get(Path(fn).suffix.lower())
            if not lang or fn.lower().endswith(SKIP_SUFFIXES):
                continue
            full = Path(dirpath) / fn
            rel = full.relative_to(root).as_posix()
            try:
                st = full.lstat()
                if not stat.S_ISREG(st.st_mode) or not full.resolve().is_relative_to(root_real):
                    log.warning("skip %r: not a regular file inside the repo", rel)
                    continue
                with open(full, "rb") as fh:
                    raw = fh.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    log.info("skip %r: larger than %d bytes", rel, max_bytes)
                    continue
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                log.warning("skip %r: not UTF-8", rel)
                continue
            except OSError as exc:
                log.warning("skip %r: %s", rel, type(exc).__name__)
                continue
            yield rel, lang, text
