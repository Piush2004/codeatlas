"""Run every retrieval configuration over an eval set and write results.json for the eval page."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from codeatlas.eval.generate import EvalItem
from codeatlas.eval.metrics import all_gold_at_k, first_rank, mrr_at_k, overlaps, percentile, recall_at_k
from codeatlas.retrieve.pipeline import RetrievalConfig

KS = (1, 5, 8)

# Off-topic questions: a grounded system should say it can't find these.
OFF_TOPIC = [
    "How do I bake sourdough bread at home?",
    "What is the capital city of Australia?",
    "How does this project train its neural network on GPUs?",
    "Where does the code configure Kubernetes autoscaling?",
    "How are payments processed with Stripe here?",
    "What SQL schema does the user table use?",
    "How does the iOS app render its home screen?",
    "Who won the football world cup in 2018?",
]


def _summary(items: list[EvalItem], ranked: dict[str, list]) -> dict:
    if not items:
        return {"n": 0}
    out: dict = {"n": len(items)}
    for k in KS:
        out[f"recall@{k}"] = sum(recall_at_k(ranked[i.qid], i.gold, k) for i in items) / len(items)
    out["mrr@8"] = sum(mrr_at_k(ranked[i.qid], i.gold, 8) for i in items) / len(items)
    out["all_gold@8"] = sum(all_gold_at_k(ranked[i.qid], i.gold, 8) for i in items) / len(items)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def run_eval(service, repo_id: str, items: list[EvalItem], configs: list[RetrievalConfig]) -> dict:
    service.ready_repo(repo_id)
    rows = []
    per_item: dict[str, dict] = {i.qid: {"qid": i.qid, "question": i.question, "kind": i.kind,
                                         "gold": [g.__dict__ for g in i.gold], "ranks": {}} for i in items}
    for cfg in configs:
        ranked: dict[str, list] = {}
        lat: list[float] = []
        for it in items:
            hits, timings = service.retriever.retrieve(repo_id, it.question, cfg)
            ranked[it.qid] = [h.chunk for h in hits]
            lat.append(timings["total_ms"])
            per_item[it.qid]["ranks"][cfg.name] = first_rank(ranked[it.qid], it.gold)
        groups = {"single": [i for i in items if i.kind == "single"],
                  "multi": [i for i in items if i.kind == "multi"],
                  "manual": [i for i in items if i.kind == "manual"],
                  "all": items}
        rows.append({
            "name": cfg.name,
            "config": cfg.__dict__,
            "metrics": {g: _summary(its, ranked) for g, its in groups.items()},
            "latency_ms": {"p50": round(percentile(lat, 50), 1), "p95": round(percentile(lat, 95), 1)},
        })
    info = service.get_repo(repo_id)
    result = {
        "repo_id": repo_id, "repo_url": info.public_dict()["url"], "sha": info.sha,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "models": {"dense": service.settings.dense_model, "sparse": service.settings.sparse_model,
                   "rerank": service.settings.rerank_model, "llm": service.settings.llm_model},
        "n_items": len(items), "n_chunks": info.n_chunks,
        "configs": rows, "items": list(per_item.values()),
    }
    _write(service, repo_id, result)
    return result


def run_answer_eval(service, repo_id: str, items: list[EvalItem], cfg: RetrievalConfig, n: int = 15) -> dict:
    """End-to-end check on a sample: are citations on gold code, and does it abstain when it should?"""
    sample = items[:n]
    precisions, answered, cited, hit_gold = [], 0, 0, 0
    for it in sample:
        ans = service.ask(repo_id, it.question, cfg)
        if ans.not_found:
            continue
        answered += 1
        if ans.citations:
            cited += 1
            good = sum(any(overlaps(c, g) for g in it.gold) for c in ans.citations)
            precisions.append(good / len(ans.citations))
            hit_gold += good > 0
    abstained = sum(service.ask(repo_id, q, cfg).not_found for q in OFF_TOPIC)
    out = {
        "config": cfg.name, "n": len(sample),
        "answered_rate": round(answered / len(sample), 4) if sample else 0.0,
        "cited_rate": round(cited / answered, 4) if answered else 0.0,
        "citation_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "cites_gold_rate": round(hit_gold / answered, 4) if answered else 0.0,
        "off_topic_abstention": round(abstained / len(OFF_TOPIC), 4),
    }
    path = service.settings.eval_dir / repo_id / "results.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        result["answers"] = out
        _write(service, repo_id, result)
    return out


def _write(service, repo_id: str, result: dict) -> None:
    path = service.settings.eval_dir / repo_id / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
