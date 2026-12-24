"""Compare cross-encoder rerankers on an indexed repo's eval set.

    uv run python scripts/ablate_reranker.py pallets__click            # rerank replaces the search order
    uv run python scripts/ablate_reranker.py pallets__click --fuse     # rerank fused with it (RRF)

Writes data/eval/<repo>/rerank_ablation.json and prints a table. The index (dense + BM25) is shared;
only the reranker changes, so differences are the reranker's alone.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from codeatlas.config import Settings
from codeatlas.eval.generate import load_items, load_manual
from codeatlas.eval.run import _summary
from codeatlas.retrieve.pipeline import RetrievalConfig
from codeatlas.retrieve.rerank import CrossEncoderReranker
from codeatlas.service import Service

MODELS = [
    "jinaai/jina-reranker-v1-turbo-en",
    "jinaai/jina-reranker-v2-base-multilingual",
    "BAAI/bge-reranker-base",
]
CONFIGS = [RetrievalConfig(mode="hybrid", rerank=False, graph=False),
           RetrievalConfig(mode="hybrid", rerank=True, graph=False),
           RetrievalConfig(mode="hybrid", rerank=True, graph=True)]


def main(repo_id: str, fuse: bool = False) -> None:
    configs = CONFIGS
    if fuse:
        configs = [RetrievalConfig(mode="hybrid", rerank=True, rerank_fuse=True, graph=False),
                   RetrievalConfig(mode="hybrid", rerank=True, rerank_fuse=True, graph=True)]
    settings = Settings()
    svc = Service(settings)
    try:
        items = load_items(settings.eval_dir / repo_id / "questions.json")
        manual = Path("evalsets") / f"{repo_id}.manual.json"
        if manual.exists():
            items += load_manual(svc, repo_id, manual)
        rows = []
        for model in (MODELS[:1] if fuse else MODELS):  # fused run: the fast default reranker only
            svc.retriever.reranker = CrossEncoderReranker(settings.model_copy(update={"rerank_model": model}))
            for cfg in configs:
                if not cfg.rerank and model != MODELS[0]:
                    continue  # the no-rerank baseline doesn't depend on the model
                ranked, lat = {}, []
                for it in items:
                    t = time.perf_counter()
                    hits, _ = svc.retriever.retrieve(repo_id, it.question, cfg)
                    lat.append((time.perf_counter() - t) * 1000)
                    ranked[it.qid] = [h.chunk for h in hits]
                groups = {"all": items, "multi": [i for i in items if i.kind == "multi"]}
                row = {"reranker": model if cfg.rerank else "none", "config": cfg.name,
                       "metrics": {g: _summary(v, ranked) for g, v in groups.items()},
                       "p50_ms": round(sorted(lat)[len(lat) // 2], 1)}
                rows.append(row)
                a, m = row["metrics"]["all"], row["metrics"]["multi"]
                print(f"{row['reranker']:45} {cfg.name:22} R@1 {a['recall@1']:.2f}  R@5 {a['recall@5']:.2f}  "
                      f"R@8 {a['recall@8']:.2f}  MRR {a['mrr@8']:.2f}  multi {m.get('all_gold@8', 0):.2f}  "
                      f"p50 {row['p50_ms']:.0f} ms", flush=True)
        out = settings.eval_dir / repo_id / "rerank_ablation.json"
        if fuse and out.exists():  # append the fused rows to the earlier run
            rows = json.loads(out.read_text())["rows"] + rows
        out.write_text(json.dumps({"repo_id": repo_id, "n_items": len(items), "rows": rows}, indent=2))
        print(f"wrote {out}")
    finally:
        svc.close()


if __name__ == "__main__":
    main(sys.argv[1], fuse="--fuse" in sys.argv[2:])
