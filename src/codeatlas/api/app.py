"""HTTP API + static web UI."""

from __future__ import annotations

import hmac
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from codeatlas.answer.llm import LLMUnavailable
from codeatlas.retrieve.pipeline import RetrievalConfig
from codeatlas.service import BadRequest, RepoNotFound, RepoNotReady, Service

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class AddRepo(BaseModel):
    url: str = Field(min_length=1, max_length=500)


class AskRequest(BaseModel):
    repo_id: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1, max_length=1000)
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rerank: bool = True
    graph: bool = True


def create_app(service: Service) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        service.close()

    app = FastAPI(title="CodeAtlas", version="0.1.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=service.settings.allowed_hosts)
    token = service.settings.api_token

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        path = request.scope["path"]  # raw ASGI path the router matches; url.path is rebuilt from Host
        if token and path.startswith("/api/") and path != "/api/health":
            given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(given.encode(), token.encode()):
                return JSONResponse({"detail": "Missing or invalid API token"}, status_code=401)
        response = await call_next(request)
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # revalidate via ETag so UI updates show up
        return response

    @app.exception_handler(RepoNotFound)
    async def _nf(_r: Request, exc: RepoNotFound):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(RepoNotReady)
    async def _nr(_r: Request, exc: RepoNotReady):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(BadRequest)
    async def _br(_r: Request, exc: BadRequest):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(LLMUnavailable)
    async def _llm(_r: Request, exc: LLMUnavailable):
        partial = exc.partial.to_dict() if exc.partial is not None else {}
        return JSONResponse({"detail": str(exc), **{k: partial.get(k) for k in ("hits", "timings", "config")}},
                            status_code=503)

    @app.get("/api/health")
    async def health():
        return {"ok": True, "auth": bool(token), "llm": await run_in_threadpool(service.llm_ok),
                "llm_model": service.settings.llm_model, "dense_model": service.settings.dense_model}

    @app.get("/api/repos")
    async def list_repos():
        return [r.public_dict() for r in service.list_repos()]

    @app.post("/api/repos", status_code=202)
    async def add_repo(body: AddRepo):
        return (await run_in_threadpool(service.add_repo, body.url)).public_dict()

    @app.get("/api/repos/{repo_id}")
    async def get_repo(repo_id: str):
        return service.get_repo(repo_id).public_dict()

    @app.delete("/api/repos/{repo_id}", status_code=204)
    async def delete_repo(repo_id: str):
        await run_in_threadpool(service.delete_repo, repo_id)

    @app.get("/api/repos/{repo_id}/file")
    async def file_snippet(repo_id: str, path: str = Query(max_length=500), start: int = 1, end: int = 200):
        return await run_in_threadpool(service.read_snippet, repo_id, path, start, end)

    @app.post("/api/ask")
    async def ask(body: AskRequest):
        cfg = RetrievalConfig(mode=body.mode, rerank=body.rerank, graph=body.graph)
        answer = await run_in_threadpool(service.ask, body.repo_id, body.question.strip(), cfg)
        return answer.to_dict()

    @app.get("/api/eval/{repo_id}")
    async def eval_results(repo_id: str):
        service.accessible_repo(repo_id)
        path = service.settings.eval_dir / repo_id / "results.json"
        if not path.exists():
            return JSONResponse({"detail": "No eval results yet. Run: codeatlas eval run " + repo_id},
                                status_code=404)
        return json.loads(path.read_text(encoding="utf-8"))

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(WEB_DIR / "index.html")

    return app
