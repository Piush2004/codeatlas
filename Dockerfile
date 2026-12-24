# CodeAtlas: API + web UI. Models (fastembed ONNX) download on first index into /data/models.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY evalsets ./evalsets
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 atlas && mkdir -p /data && chown atlas /data
USER atlas
ENV CODEATLAS_DATA_DIR=/data PATH="/app/.venv/bin:$PATH"
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["codeatlas", "serve", "--host", "0.0.0.0", "--port", "8000"]
