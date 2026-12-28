"""Unit tests for SemanticCacheProxy orchestration, headers, and telemetry."""

from __future__ import annotations

import asyncio
from pathlib import Path

from semantic_cache_proxy.config import Settings
from semantic_cache_proxy.embedder import SemanticFeatureEmbedder
from semantic_cache_proxy.models import ChatCompletionRequest, ChatMessage
from semantic_cache_proxy.proxy import SemanticCacheProxy
from semantic_cache_proxy.store import SemanticCacheStore


class CountingUpstream:
    """Test double that counts actual upstream LLM invocations."""

    mode = "test"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request: ChatCompletionRequest) -> dict:
        self.calls += 1
        return {
            "id": f"chatcmpl-{self.calls}",
            "object": "chat.completion",
            "model": request.model or "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"Response #{self.calls}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
        }

    async def aclose(self) -> None:
        return None


def _make_proxy(tmp_path: Path) -> tuple[SemanticCacheProxy, CountingUpstream, SemanticCacheStore]:
    cfg = Settings(
        SIMILARITY_THRESHOLD=0.86,
        DB_PATH=str(tmp_path / "proxy.db"),
        CACHE_TTL_SECONDS=3600,
    )
    store = SemanticCacheStore(
        db_path=cfg.DB_PATH,
        embedding_dim=cfg.EMBEDDING_DIM,
        ttl_seconds=cfg.CACHE_TTL_SECONDS,
        max_entries=cfg.MAX_CACHE_ENTRIES,
    )
    upstream = CountingUpstream()
    proxy = SemanticCacheProxy(
        settings=cfg,
        store=store,
        embedder=SemanticFeatureEmbedder(dim=cfg.EMBEDDING_DIM),
        upstream=upstream,
    )
    return proxy, upstream, store


def _req(prompt: str, model: str = "gpt-4o") -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content=prompt)],
        temperature=0.0,
    )


def test_proxy_l1_l2_miss_bypass_and_metrics(tmp_path: Path) -> None:
    proxy, upstream, store = _make_proxy(tmp_path)
    try:
        async def scenario() -> None:
            # 1. Seed miss
            r1 = await proxy.handle_chat_completion(_req("How do I reset my API token?"))
            assert r1.cache_status == "MISS"
            assert upstream.calls == 1
            assert r1.saved_usd == 0.0

            # 2. L1 exact repeat
            r2 = await proxy.handle_chat_completion(_req("How do I reset my API token?"))
            assert r2.cache_status == "EXACT_HIT"
            assert r2.similarity == 1.0
            assert r2.saved_usd > 0.0
            assert upstream.calls == 1

            # 3. L2 semantic paraphrase hit
            r3 = await proxy.handle_chat_completion(_req("Steps to regenerate my API key"))
            assert r3.cache_status == "SEMANTIC_HIT"
            assert r3.similarity >= 0.86
            assert r3.saved_usd > 0.0
            assert upstream.calls == 1

            # 4. Unrelated prompt misses
            r4 = await proxy.handle_chat_completion(
                _req("How do I optimize nested GraphQL resolver queries?")
            )
            assert r4.cache_status == "MISS"
            assert upstream.calls == 2

            # 5. Cache-Control: no-cache bypasses cache
            r5 = await proxy.handle_chat_completion(
                _req("How do I reset my API token?"),
                headers={"Cache-Control": "no-cache"},
            )
            assert r5.cache_status == "BYPASS"
            assert r5.similarity == 0.0
            assert r5.saved_usd == 0.0
            assert upstream.calls == 3

            # 6. X-Cache-Threshold > 1.0 disables L2 semantic matching (exact-only)
            r6 = await proxy.handle_chat_completion(
                _req("How can I rotate my API secret key?"),
                headers={"X-Cache-Threshold": "1.0001"},
            )
            assert r6.cache_status == "MISS"
            assert upstream.calls == 4

        asyncio.run(scenario())

        metrics = proxy.get_metrics()
        assert metrics.total_requests == 6
        assert metrics.exact_hits == 1
        assert metrics.semantic_hits == 1
        assert metrics.misses == 3
        assert metrics.bypasses == 1
        assert metrics.tokens_saved == 300
        assert metrics.usd_saved > 0.0
        assert metrics.hit_rate_pct == 40.0  # 2 hits / 5 cacheable requests
        assert metrics.cache_entries == 3
    finally:
        store.close()
