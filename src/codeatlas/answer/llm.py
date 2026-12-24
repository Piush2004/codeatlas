"""Chat client for any OpenAI-compatible endpoint (Ollama, vLLM, llama.cpp server, Groq, ...)."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMUnavailable(RuntimeError):
    """The LLM server is unreachable or failing; retrieval results can still be shown."""

    def __init__(self, message: str, partial=None):
        super().__init__(message)
        self.partial = partial  # an Answer with hits but no text, when retrieval already ran


class LLM(Protocol):
    def chat(self, messages: list[dict], temperature: float = 0.1) -> str: ...


class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str = "ollama", timeout_s: float = 180.0,
                 reasoning_effort: str = "none", transport: httpx.BaseTransport | None = None):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport,
                                    headers={"Authorization": f"Bearer {api_key}"})

    def chat(self, messages: list[dict], temperature: float = 0.1) -> str:
        body: dict = {"model": self.model, "messages": messages, "temperature": temperature, "stream": False}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        try:
            r = self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"LLM unavailable: {exc.__class__.__name__}") from exc
        if r.status_code >= 500 or r.status_code in (404, 429):
            raise LLMUnavailable(f"LLM unavailable: HTTP {r.status_code} {r.text[:200]}")
        r.raise_for_status()
        try:
            content = r.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMUnavailable("LLM returned an unexpected response") from exc
        return _THINK.sub("", content).strip()

    def ping(self) -> bool:
        try:
            return self._client.get("/models", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False


class FakeLLM:
    def __init__(self, reply: str = "NOT_FOUND"):
        self.reply = reply
        self.last_messages: list[dict] = []
        self.calls = 0

    def chat(self, messages: list[dict], temperature: float = 0.1) -> str:
        self.calls += 1
        self.last_messages = messages
        return self.reply(messages) if callable(self.reply) else self.reply

    def ping(self) -> bool:
        return True
