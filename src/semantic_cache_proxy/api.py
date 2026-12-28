"""FastAPI application serving OpenAI-compatible proxy and observability dashboard."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from semantic_cache_proxy import __version__
from semantic_cache_proxy.config import Settings
from semantic_cache_proxy.embedder import (
    Embedder,
    OpenAICompatibleEmbedder,
    SemanticFeatureEmbedder,
)
from semantic_cache_proxy.models import (
    ChatCompletionRequest,
    ClearCacheRequest,
    ClearCacheResponse,
    MetricsSummary,
)
from semantic_cache_proxy.proxy import SemanticCacheProxy
from semantic_cache_proxy.store import SemanticCacheStore
from semantic_cache_proxy.upstream import (
    OpenAICompatibleUpstream,
    SimulatedLLMUpstream,
    UpstreamLLM,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
DASHBOARD_HTML_PATH = STATIC_DIR / "index.html"


def _build_embedder(settings: Settings) -> Embedder:
    if settings.EMBEDDING_BASE_URL.strip():
        return OpenAICompatibleEmbedder(
            base_url=settings.EMBEDDING_BASE_URL,
            api_key=settings.EMBEDDING_API_KEY,
            model=settings.EMBEDDING_MODEL,
            dim=settings.EMBEDDING_DIM,
        )
    return SemanticFeatureEmbedder(dim=settings.EMBEDDING_DIM)


def _build_upstream(settings: Settings) -> UpstreamLLM:
    if settings.UPSTREAM_BASE_URL.strip():
        return OpenAICompatibleUpstream(
            base_url=settings.UPSTREAM_BASE_URL,
            api_key=settings.UPSTREAM_API_KEY,
        )
    return SimulatedLLMUpstream(
        latency_ms=settings.SIMULATED_LATENCY_MS,
        default_model=settings.DEFAULT_MODEL,
    )


def create_app(
    settings: Settings | None = None,
    *,
    store: SemanticCacheStore | None = None,
    embedder: Embedder | None = None,
    upstream: UpstreamLLM | None = None,
) -> FastAPI:
    """Create and configure the FastAPI semantic cache proxy application."""
    cfg = settings or Settings()
    cache_embedder = embedder or _build_embedder(cfg)
    cache_upstream = upstream or _build_upstream(cfg)
    cache_store = store or SemanticCacheStore(
        db_path=cfg.DB_PATH,
        embedding_dim=cache_embedder.dim,
        ttl_seconds=cfg.CACHE_TTL_SECONDS,
        max_entries=cfg.MAX_CACHE_ENTRIES,
    )
    proxy = SemanticCacheProxy(
        settings=cfg,
        store=cache_store,
        embedder=cache_embedder,
        upstream=cache_upstream,
    )
    started_at = time.time()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await cache_upstream.aclose()
            if isinstance(cache_embedder, OpenAICompatibleEmbedder):
                cache_embedder.close()
            if store is None:
                cache_store.close()

    app = FastAPI(
        title="semantic-cache-proxy",
        description=(
            "Drop-in OpenAI-compatible semantic caching proxy with L1 SHA-256 + "
            "L2 NumPy cosine similarity lookup, SQLite persistence, and live telemetry."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.store = cache_store
    app.state.embedder = cache_embedder
    app.state.upstream = cache_upstream
    app.state.proxy = proxy

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        if not DASHBOARD_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="Dashboard static asset missing.")
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "upstream_mode": cache_upstream.mode,
            "default_model": cfg.DEFAULT_MODEL,
            "similarity_threshold": cfg.SIMILARITY_THRESHOLD,
            "cache_entries": cache_store.count(),
            "uptime_seconds": round(time.time() - started_at, 1),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
    ) -> JSONResponse:
        result = await proxy.handle_chat_completion(payload, headers=request.headers)
        return JSONResponse(
            content=result.response_payload,
            headers=result.response_headers(),
        )

    @app.get("/v1/metrics", response_model=MetricsSummary)
    async def metrics() -> MetricsSummary:
        return proxy.get_metrics()

    @app.get("/v1/cache/entries")
    async def list_cache_entries(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        model: str | None = Query(default=None),
    ) -> dict[str, Any]:
        entries, total = cache_store.list_entries(limit=limit, offset=offset, model=model)
        return {
            "entries": [entry.model_dump() for entry in entries],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @app.post("/v1/cache/clear", response_model=ClearCacheResponse)
    async def clear_cache(
        model: str | None = Query(default=None),
        body: ClearCacheRequest | None = None,
    ) -> ClearCacheResponse:
        target_model = model or (body.model if body else None)
        cleared = cache_store.clear(model=target_model)
        return ClearCacheResponse(
            cleared_entries=cleared,
            model=target_model,
            remaining_entries=cache_store.count(),
        )

    return app


app = create_app()
