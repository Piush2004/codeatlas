"""Copy eval results into docs/results/ and render the README results section from them.

    uv run python scripts/results_table.py pallets__click sindresorhus__ky
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "eval"
DOCS = ROOT / "docs" / "results"


def table(res: dict) -> str:
    groups = res["configs"][0]["metrics"]
    n = {g: groups[g]["n"] for g in ("single", "multi", "manual") if groups.get(g, {}).get("n")}
    head = (f"**{res['repo_url'].removeprefix('https://github.com/')}** @ `{res['sha'][:8]}` · {res['n_chunks']} chunks · "
            f"{res['n_items']} questions ({', '.join(f'{v} {k}' for k, v in n.items())})\n\n")
    rows = ["| config | R@1 | R@5 | R@8 | MRR@8 | multi-hop all-gold@8 | hand-written R@5 | p50 | p95 |",
            "|---|---|---|---|---|---|---|---|---|"]
    best = {k: max(c["metrics"]["all"][k] for c in res["configs"]) for k in ("recall@1", "recall@5", "recall@8", "mrr@8")}
    best_multi = max(c["metrics"]["multi"].get("all_gold@8", 0) for c in res["configs"])
    best_manual = max(c["metrics"].get("manual", {}).get("recall@5", 0) for c in res["configs"])

    def cell(v, b):
        return f"**{v:.2f}**" if v == b and v > 0 else f"{v:.2f}"

    def ms(v):
        return f"{v:.0f} ms" if v < 1000 else f"{v / 1000:.1f} s"

    for c in res["configs"]:
        a, m, h = c["metrics"]["all"], c["metrics"]["multi"], c["metrics"].get("manual", {})
        rows.append(f"| `{c['name']}` | {cell(a['recall@1'], best['recall@1'])} | {cell(a['recall@5'], best['recall@5'])} | "
                    f"{cell(a['recall@8'], best['recall@8'])} | {cell(a['mrr@8'], best['mrr@8'])} | "
                    f"{cell(m.get('all_gold@8', 0), best_multi)} | {cell(h.get('recall@5', 0), best_manual)} | "
                    f"{ms(c['latency_ms']['p50'])} | {ms(c['latency_ms']['p95'])} |")
    out = head + "\n".join(rows)
    if res.get("answers"):
        a = res["answers"]
        out += (f"\n\nEnd to end ({a['n']} questions, `{a['config']}`): answers cite the gold code "
                f"**{a.get('cites_gold_rate', 0):.0%}** of the time; {a['citation_precision']:.0%} of all citations "
                f"land on gold; off-topic questions refused **{a['off_topic_abstention']:.0%}**.")
    return out


def ablation(path: Path) -> str:
    if not path.exists():
        return ""
    ab = json.loads(path.read_text(encoding="utf-8"))
    rows = ["| reranker | config | R@1 | R@5 | R@8 | MRR@8 | multi all-gold@8 | p50 |", "|---|---|---|---|---|---|---|---|"]
    for r in ab["rows"]:
        a, m = r["metrics"]["all"], r["metrics"]["multi"]
        rows.append(f"| `{r['reranker'].split('/')[-1]}` | `{r['config']}` | {a['recall@1']:.2f} | {a['recall@5']:.2f} | "
                    f"{a['recall@8']:.2f} | {a['mrr@8']:.2f} | {m.get('all_gold@8', 0):.2f} | {r['p50_ms'] / 1000:.1f} s |")
    return "\n".join(rows)


def main(repos: list[str]) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    parts = []
    for repo in repos:
        src = DATA / repo
        for name in ("results.json", "questions.json", "rerank_ablation.json"):
            if (src / name).exists():
                shutil.copy(src / name, DOCS / f"{repo}.{name}")
        parts.append(table(json.loads((src / "results.json").read_text(encoding="utf-8"))))
        ab = ablation(src / "rerank_ablation.json")
        if ab:
            parts.append(f"Reranker comparison on the same questions ({repo}):\n\n{ab}")
    block = "\n\n".join(parts)
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                  lambda _: f"<!-- RESULTS:START -->\n{block}\n<!-- RESULTS:END -->", text, flags=re.S)
    readme.write_text(text, encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main(sys.argv[1:])
