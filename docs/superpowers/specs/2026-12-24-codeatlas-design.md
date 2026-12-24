# CodeAtlas — Design

Date: 2026-12-24. Status: approved. The owner handed every decision to the builder ("decide whatever you want, think like a recruiter").

## Intent

CodeAtlas is a portfolio project. You point it at a GitHub repo and ask questions in plain English ("Where are retries handled?", "What happens when `invoke` is called?"). It answers with citations to exact `file:line` ranges, and each citation links to that commit on GitHub. It runs entirely free and local: Qwen 3.5 9B through Ollama on an RTX 5060 (8 GB), with Qdrant as the vector database.

**Why (the hiring angle):** reviewers hiring for AI/LLM engineering roles see dozens of "chat with your PDF" demos. What sets one apart:
1. **Measured retrieval quality.** An eval page compares retrieval configurations on the same question set: Recall@k, MRR, multi-hop recall, latency.
2. **Real retrieval engineering:** chunks split along code structure, hybrid keyword + vector search, a reranker, and expansion over a call graph. Each one is a toggle, and its effect is measured.
3. **Engineering hygiene:** tests, CI, Docker Compose, typed config, a clean README with an architecture diagram and the measured results.
4. **A live demo on any repo** an interviewer names.

## Goals

- Index a public GitHub repo (or a local path) written in Python, JavaScript or TypeScript.
- Answer questions grounded in the code, citing `[n]` markers that map to `path:start-end` and GitHub permalinks.
- Abstain ("I couldn't find this in the indexed code") when retrieval doesn't support an answer.
- Retrieval modes: `bm25`, `dense`, `hybrid`, plus `rerank` and `graph` toggles.
- Eval harness: an auto-generated question set (single-hop from docstrings, multi-hop from call edges) plus a small hand-written set. Results land in JSON and render on the eval page.
- Web UI: Ask page (answer + cited code panel), Repos page (add a repo, see indexing progress), Eval page (metrics table + charts).
- CLI with `index`, `ask`, `eval gen`, `eval run` and `serve`.
- One-command run with Docker Compose. Plain `uv run` for local dev, using Qdrant's embedded mode.

## Non-goals

- Private repos or auth. Multi-user accounts.
- Languages beyond Python, JS and TS (the chunker is pluggable so more can be added).
- Fine-tuning models.
- An agentic tool-use loop. Possible future work, noted in the README.

## Anti-goals (failure even if it "works")

- Answers with citations that don't support the claim, or line numbers that are off. Citations are validated against the retrieved chunks; unknown markers are dropped.
- Eval numbers that are flattering but meaningless. Question generation must not leak identifiers into the questions, and the README states the eval's limits honestly.
- A demo that needs paid API keys.

## Constraints

- 8 GB of VRAM is reserved for the LLM, so the embedding model and reranker run on CPU via fastembed (ONNX).
- Windows dev machine. Paths in payloads use forward slashes.
- The Ollama instance with models on D: listens at `http://127.0.0.1:11435`. Configurable; the default is `11434`.
- CI must not download models or need a GPU. Tests use fake embedders and a fake LLM.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Structure-aware chunks + hybrid search + reranker | Simple and fast; weak on "how does X flow" questions that span functions |
| **B (chosen)** | A + call/import graph expansion, built in stages | More indexing work. The eval can show A vs B directly, which is the portfolio story |
| C | Agent with search/open/grep tools | Unreliable with a 9B model on 8 GB; slow, flaky live demo |

B was picked because it has the most measurable depth and demos reliably.

## Design

### Pipeline

```
repo URL ─► clone (depth 1, pinned SHA) ─► walk files ─► tree-sitter chunker ─► chunks + symbol graph
                                                                     │
                         fastembed dense (jina-v2-base-code) + BM25 sparse ─► Qdrant collection (per repo)
question ─► hybrid search (RRF over dense+BM25, top 30) ─► cross-encoder rerank (top 8)
        ─► graph expansion (callers/callees of top 3, +≤4 chunks) ─► prompt with numbered code blocks
        ─► Qwen via OpenAI-compatible /v1/chat/completions ─► parse [n] citations ─► validate ─► answer
```

### Chunking rules

- One chunk per function, method and class. A class chunk holds its header plus method signatures, not the method bodies. Method chunks carry the qualified name `Class.method`.
- Module-level code outside any definition (imports, constants, top-level statements) is grouped into `module` chunks.
- Chunks longer than 120 lines are split into overlapping windows of 80 lines with a 20-line overlap; each window keeps the symbol name.
- The text that gets embedded is `"{path} :: {qualname}\n{code}"`. Line numbers are 1-based and inclusive.
- Skipped: `node_modules`, `.git`, `dist`, `build`, `venv`/`.venv`, `__pycache__`, minified files (`*.min.js`), files over 500 KB, and lock files.

### Graph

- Each chunk records the names it calls (the call expression's final identifier, so `self.foo()` and `a.b.foo()` both record `foo`) and its imports.
- A call is resolved to a symbol in the same file first, then to an imported name, then to a globally unique name. Ambiguous calls are dropped.
- `neighbors(chunk_id)` returns callees, then callers.

### Answering

- The prompt carries numbered blocks: `[n] path:start-end (qualname)` followed by the code.
- The system prompt requires every claim to cite `[n]`, and requires the reply `NOT_FOUND` when the context doesn't contain the answer.
- The response holds the answer markdown, citations (`n`, path, start, end, GitHub URL), the retrieved hits with scores, and timings per stage.

### Eval

- **Single-hop:** functions with docstrings. The LLM rewrites each docstring into a question with all identifiers banned; a post-check rejects any question that contains the symbol name or any of its parts. Gold is that chunk.
- **Multi-hop:** a resolved call edge A→B where both have bodies of 3 or more lines. The LLM writes a question about the combined behavior. Gold is {A, B}.
- **Metrics:** Recall@5, Recall@10, MRR@10, and "all-gold@10" for multi-hop. A gold chunk counts as hit when a retrieved chunk overlaps its file and line range. Also p50/p95 retrieval latency.
- **Configs:** `bm25`, `dense`, `hybrid`, `hybrid+rerank`, `hybrid+rerank+graph`.
- **Answer-level** (optional flag, slower): citation precision (the share of cited spans that overlap gold) and abstention on 10 off-topic questions.
- Results go in `data/eval/{repo}/results.json`, and the eval page renders them. Committed sample results for the demo repos go in `docs/results/`.

## Left to the builder

The exact UI styling, the demo repos (default: `pallets/click` for Python, `sindresorhus/ky` for TypeScript), prompt wording, and the hand-written question set.
