import json

import pytest

from codeatlas.answer.llm import FakeLLM
from codeatlas.eval.generate import EvalItem, GoldSpan, extract_docstring, generate, leaks
from codeatlas.eval.metrics import all_gold_at_k, mrr_at_k, overlaps, recall_at_k
from codeatlas.eval.run import run_eval
from codeatlas.index.embed import FakeEmbedder
from codeatlas.models import Chunk
from codeatlas.retrieve.pipeline import EVAL_CONFIGS
from codeatlas.retrieve.rerank import FakeReranker
from codeatlas.service import Service
from tests.conftest import FIXTURE


def _c(path, s, e):
    return Chunk.create(repo="r", path=path, lang="python", kind="function", name="f", qualname="f",
                        start_line=s, end_line=e, code="")


G1, G2 = GoldSpan("a.py", 10, 20), GoldSpan("b.py", 1, 5)


def test_overlaps():
    assert overlaps(_c("a.py", 18, 30), G1)
    assert not overlaps(_c("a.py", 21, 30), G1)
    assert not overlaps(_c("b.py", 10, 20), G1)


def test_rank_metrics():
    ranked = [_c("x.py", 1, 2), _c("a.py", 12, 14), _c("y.py", 1, 2), _c("b.py", 2, 3)]
    assert recall_at_k(ranked, [G1], 1) == 0.0
    assert recall_at_k(ranked, [G1], 2) == 1.0
    assert recall_at_k(ranked, [G1, G2], 3) == 0.5
    assert mrr_at_k(ranked, [G1], 8) == 0.5
    assert mrr_at_k(ranked, [G2], 3) == 0.0
    assert all_gold_at_k(ranked, [G1, G2], 4) == 1.0
    assert all_gold_at_k(ranked, [G1, G2], 3) == 0.0


@pytest.mark.parametrize("question,bad", [
    ("How does parse_args handle flags?", True),
    ("Where are the args parsed?", True),
    ("Where are command line options turned into values?", False),
    ("How does Parser work?", True),
    ("How does the first function decide whether to show colours?", True),
    ("What does this method return when nothing is found?", True),
    ("Does this file handle the flag correctly?", True),
])
def test_leak_filter(question, bad):
    assert leaks(question, ["OptionParser.parse_args"]) is bad


def test_extract_docstring():
    assert extract_docstring('def f():\n    """Do the thing.\n\n    More."""\n    return 1', "python") == \
        "Do the thing.\n\n    More."
    assert extract_docstring("def f():\n    return 1", "python") == ""


@pytest.fixture
def svc(settings):
    settings.allow_local_paths = True

    def reply(messages):
        prompt = messages[-1]["content"]
        if "BOTH" in prompt:
            return "What happens to a value and its key when it is stored and recorded?"
        return "Which routine turns a messy label into a tidy lowercase form?"

    s = Service(settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=FakeLLM(reply))
    s.add_repo(str(FIXTURE), wait=True)
    yield s
    s.close()


def test_generate_builds_single_and_multi_items(svc):
    items = generate(svc, "local__sample_repo", n_single=3, n_multi=2, seed=0)
    kinds = {i.kind for i in items}
    assert kinds == {"single", "multi"}
    multi = [i for i in items if i.kind == "multi"][0]
    assert len(multi.gold) == 2
    saved = json.loads((svc.settings.eval_dir / "local__sample_repo" / "questions.json").read_text())
    assert len(saved) == len(items)


def test_generate_drops_leaky_questions(settings):
    settings.allow_local_paths = True
    s = Service(settings, embedder=FakeEmbedder(), reranker=FakeReranker(),
                llm=FakeLLM("What does normalize_key do and how does Store.put use it?"))
    try:
        s.add_repo(str(FIXTURE), wait=True)
        assert generate(s, "local__sample_repo", n_single=3, n_multi=2) == []
    finally:
        s.close()


def test_answer_eval_reports_gold_citation_rate(svc):
    from codeatlas.eval.run import run_answer_eval
    from codeatlas.retrieve.pipeline import RetrievalConfig

    svc.llm.reply = "Keys are normalized [1] and stored [2]."
    items = [EvalItem("q1", "normalize key whitespace", "single", [GoldSpan("pkg/util.py", 4, 6)])]
    out = run_answer_eval(svc, "local__sample_repo", items, RetrievalConfig(mode="bm25", rerank=False, graph=False))
    assert out["cites_gold_rate"] == 1.0 and 0 < out["citation_precision"] <= 1.0
    assert out["off_topic_abstention"] == 0.0  # the fake always answers


def test_run_eval_one_row_per_config(svc):
    items = [EvalItem("q1", "normalize key whitespace", "single", [GoldSpan("pkg/util.py", 4, 6)]),
             EvalItem("q2", "store value save key", "multi",
                      [GoldSpan("pkg/store.py", 16, 20), GoldSpan("pkg/util.py", 4, 6)])]
    res = run_eval(svc, "local__sample_repo", items, EVAL_CONFIGS)
    assert [r["name"] for r in res["configs"]] == [c.name for c in EVAL_CONFIGS]
    row = res["configs"][0]
    assert set(row["metrics"]["single"]) >= {"recall@1", "recall@5", "recall@8", "mrr@8", "n"}
    assert "all_gold@8" in row["metrics"]["multi"]
    assert row["latency_ms"]["p50"] >= 0
    assert (svc.settings.eval_dir / "local__sample_repo" / "results.json").exists()


def test_eval_results_do_not_contain_server_paths(svc):
    items = [EvalItem("q1", "normalize key", "single", [GoldSpan("pkg/util.py", 4, 6)])]
    res = run_eval(svc, "local__sample_repo", items, EVAL_CONFIGS[:1])
    assert str(FIXTURE.resolve()) not in json.dumps(res)


def test_manual_items_resolve_symbols_to_spans(svc, tmp_path):
    from codeatlas.eval.generate import load_manual

    path = tmp_path / "m.json"
    path.write_text(json.dumps([
        {"question": "How are keys tidied before storage?", "symbols": ["pkg/util.py::normalize_key"]},
        {"question": "How is a value saved?", "symbols": ["pkg/store.py::Store.put", "pkg/util.py::normalize_key"]},
        {"question": "Unknown symbol", "symbols": ["pkg/nope.py::missing"]},
    ]))
    items = load_manual(svc, "local__sample_repo", path)
    assert [len(i.gold) for i in items] == [1, 2]  # the unresolvable item is dropped
    assert items[0].kind == "manual" and items[0].gold[0] == GoldSpan("pkg/util.py", 4, 6)


def test_generate_caps_llm_calls_when_everything_leaks(settings):
    settings.allow_local_paths = True
    llm = FakeLLM("What does normalize_key do?")  # always leaks -> every attempt rejected
    s = Service(settings, embedder=FakeEmbedder(), reranker=FakeReranker(), llm=llm)
    try:
        s.add_repo(str(FIXTURE), wait=True)
        generate(s, "local__sample_repo", n_single=1, n_multi=1)
        assert llm.calls <= 3 * 1 + 3 * 1
    finally:
        s.close()
