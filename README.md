# CodeAtlas

[![CI](https://github.com/Piush2004/codeatlas/actions/workflows/ci.yml/badge.svg)](https://github.com/Piush2004/codeatlas/actions/workflows/ci.yml)

**Ask questions about any GitHub repo. Get answers cited to `file:line`. Every retrieval choice is measured.**

CodeAtlas is a local-first RAG system for source code. It splits a repository into functions and classes with
tree-sitter, builds a call graph, indexes everything in Qdrant with hybrid BM25 + dense vectors, reranks with a
cross-encoder (fused with the search ranking), pulls in callers/callees, and has a local LLM (Qwen 3.5 9B via Ollama) answer with numbered
citations that link to the exact lines on GitHub. It runs on a laptop with no paid APIs.

![Demo: CodeAtlas answers a question about pallets/click with citations, opens the cited code, then shows the eval page](docs/demo.gif)

<sub>Recorded with `scripts/record_demo.py` against a local server. The ~8 s LLM wait is sped up to 2.5 s; everything else is real time.</sub>

## What makes it more than a "chat with your repo" demo

- **Measured, not vibes.** An eval harness builds questions from the repo itself (leak-filtered so keyword
  matching can't cheat) and compares six retrieval configurations on Recall@k, MRR, multi-hop recall and
  latency. The results are in the UI and below. Two of the defaults exist because the numbers said so: the
  reranker *lowered* top-1 recall until its ranking was fused with the search ranking, and test files are
  ranked below source code.
- **Code-aware retrieval.** Chunks follow code structure (function / method / class header / module), keep
  1-based line ranges, and split long functions into overlapping windows. BM25 sees identifiers split into
  their parts (`fetchUserById` → `fetch user by id`), so plain-English questions match code.
- **Call-graph expansion.** Questions like "what happens when a group runs a subcommand" span functions that
  don't look alike. The graph adds callers and callees of the top hits into reserved context slots, with
  helper hubs filtered out and the reranker picking which neighbours earn a slot.
- **Citations you can check.** The model must cite `[n]`. Unknown markers are dropped, uncited answers are
  flagged, and the model answers `NOT_FOUND` instead of guessing. Each citation opens the exact lines in the
  side panel and on GitHub at the indexed commit.
- **Treats the repo as untrusted input.** It covers symlinks, oversized and generated files, prompt injection
  through code comments, path traversal, UNC paths and terminal escape codes. See [Security](#security).

## Results

Two repos, measured on a laptop (RTX 5060 8 GB for the LLM; embeddings and reranking on CPU). Every config gets
the same 8-chunk context.

**Takeaways**
- **Keyword search alone fails on plain-English questions** (R@5 0.34–0.38). The questions avoid identifiers on
  purpose, which is how people ask when they don't know the codebase yet.
- **Rerank-only made top-1 *worse* on both repos** (click 0.31 → 0.28, ky 0.40 → 0.31). The small cross-encoder
  sometimes buries the right chunk. **Fusing its ranking with the search ranking fixes that**, and it is the
  best config on R@1, R@5 and MRR for both repos at the same latency. The larger rerankers were 4–5× slower
  and no better.
- **Call-graph expansion is what makes multi-hop questions work.** On click, the share of questions where both
  functions reach the context goes from 0.05 to **0.55**. On ky it goes from 0.33 to 0.42, at a small cost to
  overall R@8 (0.77 → 0.73) because graph neighbours take slots.
- **End to end, the hard part is citing.** Answers cite the gold code 53–67% of the time with a 9B local model,
  and off-topic questions are refused 88–100% of the time.

<!-- RESULTS:START -->
**pallets/click** @ `656c391b` · 1515 chunks · 80 questions (40 single, 20 multi, 20 manual)

| config | R@1 | R@5 | R@8 | MRR@8 | multi-hop all-gold@8 | hand-written R@5 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| `bm25` | 0.14 | 0.38 | 0.43 | 0.26 | 0.00 | 0.57 | 9 ms | 14 ms |
| `dense` | **0.34** | 0.61 | 0.61 | 0.48 | 0.10 | 0.60 | 48 ms | 67 ms |
| `hybrid` | 0.31 | 0.59 | 0.63 | 0.46 | 0.05 | 0.53 | 57 ms | 85 ms |
| `hybrid+rerank` | 0.28 | 0.58 | 0.68 | 0.45 | 0.10 | **0.70** | 1.7 s | 2.3 s |
| `hybrid+rerank-fuse` | 0.33 | **0.65** | 0.72 | **0.53** | 0.05 | **0.70** | 1.8 s | 2.5 s |
| `hybrid+rerank-fuse+graph` | 0.33 | **0.65** | **0.73** | 0.52 | **0.55** | **0.70** | 1.8 s | 2.6 s |

End to end (15 questions, `hybrid+rerank-fuse+graph`): answers cite the gold code **67%** of the time; 27% of all citations land on gold; off-topic questions refused **100%**.

Reranker comparison on the same questions (pallets__click):

| reranker | config | R@1 | R@5 | R@8 | MRR@8 | multi all-gold@8 | p50 |
|---|---|---|---|---|---|---|---|
| `none` | `hybrid` | 0.31 | 0.59 | 0.63 | 0.46 | 0.05 | 0.1 s |
| `jina-reranker-v1-turbo-en` | `hybrid+rerank` | 0.28 | 0.58 | 0.68 | 0.45 | 0.10 | 1.6 s |
| `jina-reranker-v1-turbo-en` | `hybrid+rerank+graph` | 0.28 | 0.58 | 0.69 | 0.44 | 0.40 | 1.9 s |
| `jina-reranker-v2-base-multilingual` | `hybrid+rerank` | 0.31 | 0.57 | 0.69 | 0.50 | 0.15 | 8.0 s |
| `jina-reranker-v2-base-multilingual` | `hybrid+rerank+graph` | 0.31 | 0.57 | 0.70 | 0.50 | 0.40 | 9.3 s |
| `bge-reranker-base` | `hybrid+rerank` | 0.21 | 0.54 | 0.70 | 0.41 | 0.05 | 7.1 s |
| `bge-reranker-base` | `hybrid+rerank+graph` | 0.21 | 0.54 | 0.64 | 0.39 | 0.40 | 8.8 s |
| `jina-reranker-v1-turbo-en` | `hybrid+rerank-fuse` | 0.33 | 0.65 | 0.72 | 0.53 | 0.05 | 1.7 s |
| `jina-reranker-v1-turbo-en` | `hybrid+rerank-fuse+graph` | 0.33 | 0.65 | 0.73 | 0.52 | 0.55 | 2.0 s |

**sindresorhus/ky** @ `1feef4d0` · 843 chunks · 58 questions (32 single, 12 multi, 14 manual)

| config | R@1 | R@5 | R@8 | MRR@8 | multi-hop all-gold@8 | hand-written R@5 | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| `bm25` | 0.13 | 0.34 | 0.34 | 0.23 | 0.00 | 0.36 | 6 ms | 11 ms |
| `dense` | 0.45 | 0.58 | 0.59 | 0.53 | 0.08 | 0.79 | 46 ms | 72 ms |
| `hybrid` | 0.40 | 0.59 | 0.62 | 0.51 | 0.08 | 0.79 | 59 ms | 94 ms |
| `hybrid+rerank` | 0.31 | 0.56 | 0.68 | 0.47 | 0.33 | 0.64 | 2.9 s | 3.6 s |
| `hybrid+rerank-fuse` | **0.46** | **0.70** | **0.77** | **0.60** | 0.33 | **0.86** | 3.0 s | 3.4 s |
| `hybrid+rerank-fuse+graph` | **0.46** | **0.70** | 0.73 | 0.59 | **0.42** | **0.86** | 3.2 s | 3.8 s |

End to end (15 questions, `hybrid+rerank-fuse+graph`): answers cite the gold code **53%** of the time; 34% of all citations land on gold; off-topic questions refused **88%**.
<!-- RESULTS:END -->

![The eval page: metrics per configuration, multi-hop chart, per-question ranks](docs/screenshot-eval.jpg)

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
      A[git clone --depth 1<br/>pinned SHA] --> B[tree-sitter chunker<br/>py / js / ts]
      B --> C[call graph<br/>name resolution]
    end
    subgraph Index
      B --> D[fastembed dense<br/>jina-v2-base-code]
      B --> E[BM25 sparse<br/>identifier-split]
      D & E --> F[(Qdrant)]
    end
    subgraph Query
      Q[question] --> G[hybrid search<br/>RRF fusion, top 30]
      F --> G
      G --> H[cross-encoder rerank<br/>fused with search rank]
      H --> I[graph expansion<br/>callers / callees]
      C --> I
      I --> J[Qwen 3.5 9B via Ollama<br/>numbered excerpts]
      J --> K[citation validation<br/>file:line + permalinks]
    end
```

| Stage | Choice | Why |
|---|---|---|
| Chunking | tree-sitter, one chunk per function/method/class header | Retrieval units match how developers think; line ranges are exact |
| Dense embeddings | `jinaai/jina-embeddings-v2-base-code` (fastembed, ONNX, CPU) | Code-trained; CPU keeps the 8 GB GPU free for the LLM |
| Sparse | Qdrant BM25 with IDF, identifiers split into parts | Exact names still win, plain English still matches |
| Fusion | Qdrant Reciprocal Rank Fusion | No score calibration needed between dense and sparse |
| Rerank | `jinaai/jina-reranker-v1-turbo-en`, fused with the search order by RRF | Rerank-only *hurt* R@1. Fusing lets it promote without burying strong search hits. The larger rerankers were 4-5× slower without better results (see the comparison below) |
| Graph | name-resolved call edges (same class > same file > import > unique) | Ambiguous names are dropped, not guessed |
| LLM | any OpenAI-compatible endpoint; default Ollama `qwen3.5:9b` | Local and free; `reasoning_effort: none` cuts latency from 17 s to under 1 s on short answers |

## Quickstart

Prerequisites: Python 3.12 with [uv](https://docs.astral.sh/uv/), git, and [Ollama](https://ollama.com) with a model
pulled (`ollama pull qwen3.5:9b`).

```bash
uv sync
uv run codeatlas index pallets/click          # clone, chunk, graph, embed (CPU, ~10-15 min for ~1.5k chunks)
uv run codeatlas ask pallets__click "How does a group dispatch to its subcommands?" --show-context
uv run codeatlas serve                          # web UI on http://127.0.0.1:8000
```

The eval:

```bash
uv run codeatlas eval gen pallets__click        # LLM writes leak-filtered single- and multi-hop questions
uv run codeatlas eval run pallets__click --answers
```

Docker (app + Qdrant server, LLM on the host's Ollama):

```bash
docker compose up --build                       # http://127.0.0.1:8000
docker compose --profile ollama up --build      # also run Ollama in a GPU container
```

### Configuration

All settings are environment variables with the `CODEATLAS_` prefix, or a `.env` file.

| Variable | Default | |
|---|---|---|
| `CODEATLAS_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | Any OpenAI-compatible server |
| `CODEATLAS_LLM_MODEL` | `qwen3.5:9b` | |
| `CODEATLAS_LLM_REASONING_EFFORT` | `none` | Empty string to let the model think |
| `CODEATLAS_QDRANT_URL` | _(unset)_ | Unset → embedded Qdrant on disk in `data/qdrant` |
| `CODEATLAS_DENSE_MODEL` / `_RERANK_MODEL` | jina code / jina turbo | Any fastembed model (`scripts/ablate_reranker.py` compares rerankers) |
| `CODEATLAS_API_TOKEN` | _(unset)_ | Require `Authorization: Bearer …` on `/api/*` |
| `CODEATLAS_ALLOWED_HOSTS` | `["localhost","127.0.0.1","[::1]"]` | Host-header allowlist (DNS rebinding) |
| `CODEATLAS_ALLOW_LOCAL_PATHS` | `false` | Let the API index server folders (the CLI always may) |

## How the eval works

1. **Single-hop questions.** For sampled functions (documented ones first), the LLM writes the question a
   newcomer would ask. Gold = that function's line span.
2. **Multi-hop questions.** For a resolved call edge A → B, the LLM writes a question that needs both.
   Gold = both spans. `all-gold@8` counts only questions where both are in the 8-chunk context.
3. **Hand-written questions** (`evalsets/*.manual.json`) name gold code by symbol (`path::qualname`), so they
   survive upstream line changes.
4. **Leak filter.** A generated question is dropped if it contains the target's name or any part of it
   (`parse_args` → `parse`, `args`), or anything code-like (snake_case, camelCase, backticks, `call()`).
   Without this, BM25 "wins" by string matching and the comparison means nothing.
5. **Same budget for everyone.** Every config returns 8 chunks. Graph expansion takes 3 of those 8 slots;
   it doesn't get extra context.
6. **Source over tests.** Test files are ranked below source unless the question mentions tests. In the first
   real run, 5 of 8 chunks for "what happens when a required option is missing" were tests.
7. **Answer-level checks** (`--answers`): how often an answer cites the gold code, citation precision (share of
   citations on gold; strict, since citing supporting context counts against it) and the refusal rate on
   off-topic questions.

**Limitations, stated plainly.** The questions are LLM-written from the code, so they're cleaner than real user
questions. A chunk counts as a hit when it overlaps the gold span, which is lenient for class-header chunks.
The eval covers two repos, so treat differences of a few points as noise.

## Security

The indexed repository is untrusted input, and the server may be reachable by others:

- **Ingest.** It accepts only `https://github.com/owner/name` (argument-injection safe; clones run with `--` and
  `core.symlinks=false`). It skips symlinks and anything resolving outside the repo, bounds reads by size,
  skips generated files (lines over 2,000 characters), and caps chunks per file, chunk size and calls per
  chunk.
- **Prompt.** Code goes in fences longer than any backtick run inside it, headers are flattened to one line, and
  the system prompt marks excerpts as untrusted data. "Has citations" is shown as a signal, not as proof.
- **API.** A `TrustedHostMiddleware` allowlist and an optional bearer token. The snippet endpoint serves only
  files the indexer accepted. Server paths are never returned. Local-folder repos are gated on every read
  path. `serve` refuses a public bind address without a token.
- **UI and CLI.** Every server string is HTML-escaped. CLI output strips ANSI sequences and escapes Rich
  markup.

## Project layout

```
src/codeatlas/
  ingest/   repo.py (clone, safe file walk) · chunker.py (tree-sitter) · graph.py (call graph)
  index/    embed.py (fastembed + fake) · store.py (Qdrant dense/BM25/hybrid)
  retrieve/ pipeline.py (search → rerank → graph) · rerank.py
  answer/   llm.py (OpenAI-compatible client) · answerer.py (prompt, citation validation)
  eval/     generate.py (leak-filtered questions) · metrics.py · run.py
  api/      app.py (FastAPI)          web/  index.html · app.js · styles.css (no build step)
  service.py (registry, indexing jobs)   cli.py (Typer)
scripts/    ablate_reranker.py (compare cross-encoders) · results_table.py (README tables from results JSON) · record_demo.py (the demo GIF)
evalsets/   hand-written questions, gold given as path::qualname
docs/results/  the eval questions and results behind the tables above
tests/      unit + API tests on a fixture repo with fake embedder/reranker/LLM (no downloads, no GPU)
```

```bash
uv run pytest -q      # tests
uv run ruff check .   # lint
```

## Roadmap

- An agentic mode (search / open file / follow symbol tools) measured against the fixed pipeline
- More languages (Go, Rust, Java), since the chunker is a small per-language table
- Incremental re-indexing on new commits
- Streaming answers
