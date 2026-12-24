import httpx
import pytest

from codeatlas.answer.answerer import NOT_FOUND_TEXT, Answerer, build_messages, parse_citations
from codeatlas.answer.llm import FakeLLM, LLMUnavailable, OpenAICompatLLM
from codeatlas.ingest.graph import CodeGraph
from codeatlas.models import RepoInfo
from codeatlas.retrieve.pipeline import RetrievalConfig, Retriever
from codeatlas.retrieve.rerank import FakeReranker

CFG = RetrievalConfig(mode="bm25", rerank=False, graph=False, keep=3)
REPO = RepoInfo(id="sample", url="https://github.com/acme/sample", sha="abc123", status="ready")


def _answerer(store, chunks, reply):
    store.index("sample", chunks)
    graph = CodeGraph.build(chunks)
    retriever = Retriever(store, FakeReranker(), lambda _: graph)
    llm = FakeLLM(reply)
    return Answerer(retriever, llm, lambda _: REPO), llm


def test_parse_citations_handles_lists_and_drops_unknown():
    text, nums = parse_citations("Uses `put` [2] and [1, 3]. Also [9].", n_blocks=3)
    assert nums == [2, 1, 3]
    assert "[9]" not in text and "[2]" in text


def test_citations_map_to_spans_and_permalinks(store, fixture_chunks):
    a, llm = _answerer(store, fixture_chunks, "It lowercases the key [1] and squashes whitespace [1][2]. Bogus [7].")
    ans = a.ask("sample", "normalize key whitespace", CFG)
    first = ans.hits[0].chunk
    assert [c.n for c in ans.citations] == [1, 2]
    c1 = ans.citations[0]
    assert (c1.path, c1.start_line, c1.end_line) == (first.path, first.start_line, first.end_line)
    assert c1.url == f"https://github.com/acme/sample/blob/abc123/{first.path}#L{first.start_line}-L{first.end_line}"
    assert ans.grounded and not ans.not_found
    assert "[7]" not in ans.text
    assert "[1] pkg/util.py:" in llm.last_messages[-1]["content"]  # numbered blocks reach the model


def test_not_found_reply(store, fixture_chunks):
    a, _ = _answerer(store, fixture_chunks, "NOT_FOUND")
    ans = a.ask("sample", "how is the GPU kernel compiled?", CFG)
    assert ans.not_found and ans.citations == [] and ans.text == NOT_FOUND_TEXT and ans.grounded


def test_uncited_answer_is_flagged_ungrounded(store, fixture_chunks):
    a, _ = _answerer(store, fixture_chunks, "It probably uses a database.")
    ans = a.ask("sample", "normalize key", CFG)
    assert not ans.grounded and ans.citations == []


def test_messages_include_repo_and_rules(fixture_chunks):
    from codeatlas.models import Hit

    msgs = build_messages("acme/sample", "q?", [Hit(fixture_chunks[0], 1.0)])
    assert "NOT_FOUND" in msgs[0]["content"] and "acme/sample" in msgs[0]["content"]
    assert msgs[1]["content"].startswith("Question: q?")


def test_openai_client_strips_think_and_raises_when_down():
    def handler(request: httpx.Request):
        body = request.read().decode()
        assert '"reasoning_effort":"none"' in body.replace(" ", "")
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>hmm</think>Answer [1]"}}]})

    llm = OpenAICompatLLM("http://llm.test/v1", "m", transport=httpx.MockTransport(handler))
    assert llm.chat([{"role": "user", "content": "x"}]) == "Answer [1]"

    down = OpenAICompatLLM("http://llm.test/v1", "m",
                           transport=httpx.MockTransport(lambda r: httpx.Response(503, text="busy")))
    with pytest.raises(LLMUnavailable):
        down.chat([{"role": "user", "content": "x"}])

    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMUnavailable):
        OpenAICompatLLM("http://llm.test/v1", "m", transport=httpx.MockTransport(refuse)).chat([])
