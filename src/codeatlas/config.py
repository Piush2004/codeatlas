"""Typed settings, read from CODEATLAS_* environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CODEATLAS_", env_file=".env", extra="ignore")

    data_dir: Path = Path("./data")

    # Vector store: None -> embedded Qdrant on disk under data_dir/qdrant.
    qdrant_url: str | None = None

    # Models (fastembed / ONNX, CPU) — keeps the GPU free for the LLM.
    dense_model: str = "jinaai/jina-embeddings-v2-base-code"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "jinaai/jina-reranker-v1-turbo-en"
    embed_batch_size: int = 32

    # LLM: any OpenAI-compatible endpoint (Ollama exposes /v1).
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen3.5:9b"
    llm_api_key: str = "ollama"
    llm_timeout_s: float = 180.0
    # "none" turns off Qwen-style thinking on Ollama (17s -> <1s on short answers). Empty = omit.
    llm_reasoning_effort: str = "none"

    # Indexing limits.
    max_file_bytes: int = 500_000
    # Index local folders (CLI/dev). Off for the HTTP API by default: it would let callers read server paths.
    allow_local_paths: bool = False

    # HTTP hardening. Host allowlist blocks DNS-rebinding; set ["*"] only behind a trusted proxy.
    allowed_hosts: list[str] = ["localhost", "127.0.0.1", "[::1]"]
    # If set, every /api route except /api/health needs "Authorization: Bearer <token>".
    api_token: str = ""
    # `serve` refuses a non-loopback host without a token unless this is set (e.g. Docker bound to 127.0.0.1).
    allow_unauthenticated: bool = False

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def graphs_dir(self) -> Path:
        return self.data_dir / "graphs"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"


@lru_cache
def get_settings() -> Settings:
    return Settings()
