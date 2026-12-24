# CodeAtlas Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ask questions about a GitHub repo and get answers cited to `file:line`, with a measured comparison of retrieval configurations.

**Architecture:** A Python package `codeatlas` with ingest (clone, tree-sitter chunking, call graph), index (fastembed dense + BM25 into Qdrant), retrieve (hybrid RRF → rerank → graph expansion), answer (an OpenAI-compatible LLM with validated citations) and eval. A FastAPI server exposes it all and serves a no-build vanilla JS UI. A Typer CLI wraps the same functions.

**Tech Stack:** Python 3.12, uv, tree-sitter 0.25 grammars (python/javascript/typescript), qdrant-client 1.21 (embedded or server), fastembed 0.10, FastAPI, httpx, pydantic-settings, Typer, pytest, ruff, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-24-codeatlas-design.md`

## Global Constraints

- Env prefix `CODEATLAS_`. Defaults: `llm_base_url=http://127.0.0.1:11434/v1`, `llm_model=qwen3.5:9b`, `dense_model=jinaai/jina-embeddings-v2-base-code`, `sparse_model=Qdrant/bm25`, `rerank_model=jinaai/jina-reranker-v1-turbo-en`, `data_dir=./data`, `qdrant_url=None` (None → embedded at `data_dir/qdrant`).
- Line numbers are 1-based and inclusive. Paths use forward slashes, relative to the repo root.
- Chunk window: split above 120 lines into 80-line windows with a 20-line overlap.
- Retrieval defaults: candidates 30, rerank keep 8, graph seeds 3, graph extra up to 4.
- Tests never download models or call a real LLM: use `FakeEmbedder` and `FakeLLM`.
- Python 3.12; `ruff check` must pass.

## Review Focus

1. A repo with files that fail to parse or aren't UTF-8 → those files are skipped with a warning, and indexing continues. (Task 2 test)
2. The LLM cites `[9]` when only 5 blocks were given, or cites nothing → invalid markers are dropped; zero valid citations and no NOT_FOUND → the answer is flagged `grounded=false`. (Task 6 test)
3. Re-indexing the same repo → the collection is replaced, not duplicated. (Task 4 test)
4. A question about a repo that isn't indexed or is still indexing → HTTP 404 or 409 with a clear message. (Task 7 test)
5. The LLM server is down → the API returns 503 with "LLM unavailable", and retrieval results are still returned. (Task 7 test)

---

### Task 1: Config + models
**Files:** `src/codeatlas/config.py`, `src/codeatlas/models.py`, `tests/test_models.py`
**Produces:**
- `Settings` (pydantic-settings) and `get_settings()`.
- `Chunk` dataclass: `id: str, repo: str, path: str, lang: str, kind: Literal["function","method","class","module"], name: str, qualname: str, start_line: int, end_line: int, code: str, calls: list[str], imports: list[str]`, plus `embed_text()` returning `f"{path} :: {qualname}\n{code}"`.
- `Hit`: `chunk: Chunk, score: float, source: str` (`"search" | "rerank" | "graph"`).
- `RepoInfo`: `id, url, sha, path, status, n_files, n_chunks, error`.
- Chunk id: `sha1(f"{repo}:{path}:{start}:{end}:{qualname}")[:16]`.
- [ ] Test: ids are stable; `embed_text` is formatted as specified. Implement. Commit.

### Task 2: Repo loader + chunker
**Files:** `src/codeatlas/ingest/repo.py`, `src/codeatlas/ingest/chunker.py`, `tests/test_chunker.py`, `tests/fixtures/sample_repo/` (py + js + ts files)
**Produces:**
- `clone_repo(url: str, dest: Path) -> tuple[Path, str]`: a depth-1 git clone; returns the path and the SHA. A local dir is passed through with sha `"local"`.
- `repo_id_from_url(url) -> str`: `owner__name`.
- `iter_source_files(root: Path) -> Iterator[tuple[str, str, str]]`: (relpath, lang, text), applying the spec's skip rules; non-UTF-8 files are skipped.
- `chunk_file(repo, path, lang, text) -> list[Chunk]`.
- [ ] Tests: the Python fixture yields a class chunk, `Class.method` method chunks, a function chunk and a module chunk with correct line ranges; `calls` for `self.helper()` contains `helper`; JS/TS functions and arrow-function consts are chunked; a 300-line function → windows of ≤80 lines with a 20-line overlap; a file with bad bytes is skipped. Implement. Commit.

### Task 3: Code graph
**Files:** `src/codeatlas/ingest/graph.py`, `tests/test_graph.py`
**Produces:** `CodeGraph.build(chunks) -> CodeGraph`, `.neighbors(chunk_id, limit) -> list[str]` (callees then callers), `.edges() -> list[tuple[str,str]]`, `.save(path)` / `CodeGraph.load(path)`.
- [ ] Tests: resolution order (same file > imported > unique global); an ambiguous name is dropped; save/load round-trips. Implement. Commit.

### Task 4: Embedding + vector store
**Files:** `src/codeatlas/index/embed.py`, `src/codeatlas/index/store.py`, `tests/test_store.py`
**Produces:**
- `Embedder` protocol: `dense(texts) -> list[list[float]]`, `sparse(texts) -> list[tuple[list[int], list[float]]]`, `sparse_query(text)`, `dense_query(text)`, `dim`.
- `FastEmbedder(settings)` is lazy. `FakeEmbedder` hashes tokens, so it is deterministic.
- `VectorStore(settings, embedder)`: `.index(repo_id, chunks)` recreates the collection `repo_{id}` and upserts in batches of 64; `.search(repo_id, query, mode: Literal["dense","bm25","hybrid"], limit) -> list[Hit]`; `.get(repo_id, ids) -> list[Chunk]`; `.delete(repo_id)`; `.close()`.
- [ ] Tests (embedded Qdrant in tmp_path with FakeEmbedder): bm25 finds a chunk by a rare identifier; hybrid returns ranked results; indexing twice → count unchanged. Implement. Commit.

### Task 5: Retrieval pipeline
**Files:** `src/codeatlas/retrieve/pipeline.py`, `src/codeatlas/retrieve/rerank.py`, `tests/test_pipeline.py`
**Produces:**
- `RetrievalConfig(mode="hybrid", rerank=True, graph=True, candidates=30, keep=8, graph_seeds=3, graph_extra=4)` with a `.name` like `hybrid+rerank+graph`.
- `Reranker` protocol `.score(query, texts) -> list[float]`; implementations `CrossEncoderReranker`, `FakeReranker`.
- `Retriever(store, reranker, graphs: callable repo_id -> CodeGraph)`, with `.retrieve(repo_id, query, cfg) -> tuple[list[Hit], dict[str,float]]` returning (hits, timings in ms).
- [ ] Tests: graph expansion adds a callee that search missed, with `source="graph"`, and no duplicates; `rerank=False` keeps the search order truncated to `keep`. Implement. Commit.

### Task 6: LLM client + answering
**Files:** `src/codeatlas/answer/llm.py`, `src/codeatlas/answer/answerer.py`, `tests/test_answerer.py`
**Produces:**
- `LLM` protocol `.chat(messages, temperature=0.1) -> str`. `OpenAICompatLLM(base_url, model, timeout)` posts `/chat/completions`, raises `LLMUnavailable` on connection error or 5xx, and strips `<think>…</think>`. `FakeLLM(reply)`.
- `Citation(n, path, start_line, end_line, url)`; `Answer(text, citations, grounded: bool, not_found: bool, hits, timings)`.
- `Answerer(retriever, llm, repos: callable -> RepoInfo)`, with `.ask(repo_id, question, cfg) -> Answer`. URL: `https://github.com/{owner}/{name}/blob/{sha}/{path}#L{s}-L{e}`, or None for local.
- [ ] Tests: `[1]` and `[2]` map to the right spans; `[9]` is dropped; `NOT_FOUND` → `not_found=True`, citations empty; no citations → `grounded=False`. Implement. Commit.

### Task 7: Indexing service + API
**Files:** `src/codeatlas/service.py`, `src/codeatlas/api/app.py`, `tests/test_api.py`
**Produces:**
- `Service(settings, embedder, reranker, llm)`, which owns the repo registry (`data_dir/repos.json`), graphs, store and answerer, with `.add_repo(url) -> RepoInfo` (runs in a background thread; status `queued → cloning → chunking → embedding → ready | error`), `.list_repos()`, `.get_repo(id)`, `.ask(...)`, `.delete_repo(id)`.
- `create_app(service) -> FastAPI` with routes: `GET /api/health`, `GET /api/repos`, `POST /api/repos {url}` → 202, `GET /api/repos/{id}`, `DELETE /api/repos/{id}`, `POST /api/ask {repo_id, question, mode?, rerank?, graph?}`, `GET /api/repos/{id}/file?path=&start=&end=` (the code snippet, for the UI), `GET /api/eval/{id}`. Static UI mounted at `/`.
- [ ] Tests: the full flow with the fixture repo plus fakes (add → poll ready → ask → citations); 404 for an unknown repo; 409 while indexing; 503 with hits when the LLM is down; path traversal in `/file` → 400. Implement. Commit.

### Task 8: Eval harness + CLI
**Files:** `src/codeatlas/eval/generate.py`, `src/codeatlas/eval/metrics.py`, `src/codeatlas/eval/run.py`, `src/codeatlas/cli.py`, `tests/test_eval.py`
**Produces:**
- `EvalItem(qid, question, kind: "single"|"multi"|"manual", gold: list[GoldSpan(path,start,end)])`.
- `generate(service, repo_id, n_single=40, n_multi=20, seed=0) -> list[EvalItem]`, with leak filtering.
- `metrics.recall_at_k`, `mrr_at_k`, `all_gold_at_k`, `overlaps(hit, gold)`.
- `run_eval(service, repo_id, items, configs) -> dict`, written to `data/eval/{id}/results.json`.
- CLI: `codeatlas index URL`, `ask REPO Q [--mode --no-rerank --no-graph]`, `eval gen REPO`, `eval run REPO`, `serve [--port 8000]`.
- [ ] Tests: metric math on hand cases; the leak filter rejects a question containing `parse_args` or `parse`/`args` from `parse_args`; run_eval produces one row per config. Implement. Commit.

### Task 9: Web UI
**Files:** `src/codeatlas/web/index.html`, `app.js`, `styles.css`
- Three tabs: Ask, Repos, Eval. Ask: repo select, question box, retrieval toggles; the answer renders with clickable citation chips; the right panel shows cited code with line numbers and the cited range highlighted; a timing strip. Repos: add a URL, live status polling. Eval: metrics table plus SVG bar charts per config.
- [ ] Verify in the browser against the running server with a real indexed repo. Commit.

### Task 10: Real run, packaging, docs
- [ ] Index `pallets/click` and `sindresorhus/ky` with the real models; generate eval sets; run all 5 configs; copy results to `docs/results/`.
- [ ] Dockerfile + `docker-compose.yml` (app + qdrant; Ollama reached via `host.docker.internal`); `.github/workflows/ci.yml` (ruff + pytest).
- [ ] README: pitch, demo GIF/screenshot, architecture diagram (mermaid), results table, how to run, design decisions, eval limitations. Commit.
