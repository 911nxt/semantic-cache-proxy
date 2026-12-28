"""Unit tests for persistent SQLite + NumPy SemanticCacheStore."""

from __future__ import annotations

from pathlib import Path

from semantic_cache_proxy.embedder import SemanticFeatureEmbedder, normalize_text
from semantic_cache_proxy.store import (
    SemanticCacheStore,
    compute_prompt_hash,
    temperature_bucket,
)


def _dummy_response(text: str, model: str = "gpt-4o-mini") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 40, "total_tokens": 60},
    }


def _store_prompt(
    store: SemanticCacheStore,
    embedder: SemanticFeatureEmbedder,
    prompt: str,
    answer: str,
    *,
    model: str = "gpt-4o-mini",
    temp: float = 0.0,
    ttl_seconds: int = 3600,
    now: float = 1000.0,
) -> None:
    tb = temperature_bucket(temp)
    ph = compute_prompt_hash(model, tb, normalize_text(prompt))
    emb = embedder.embed(prompt)
    store.put(
        model=model,
        temp_bucket=tb,
        prompt_hash=ph,
        prompt_text=prompt,
        response_payload=_dummy_response(answer, model=model),
        embedding=emb,
        prompt_tokens=20,
        completion_tokens=40,
        ttl_seconds=ttl_seconds,
        now=now,
    )


def test_exact_and_semantic_lookups_with_hit_count(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.db"
    embedder = SemanticFeatureEmbedder(dim=384)
    store = SemanticCacheStore(db_path=db_path, embedding_dim=384, ttl_seconds=3600, max_entries=10)
    try:
        prompt = "How do I reset my API token?"
        _store_prompt(store, embedder, prompt, "Rotate your key in settings.", now=100.0)

        tb = temperature_bucket(0.0)
        ph = compute_prompt_hash("gpt-4o-mini", tb, normalize_text(prompt))
        exact = store.lookup_exact("gpt-4o-mini", tb, ph, now=110.0)
        assert exact.status == "EXACT_HIT"
        assert exact.similarity == 1.0
        assert exact.entry is not None and exact.entry.hit_count == 1

        sem = store.lookup_semantic(
            "gpt-4o-mini",
            tb,
            embedder.embed("Steps to regenerate my API key"),
            threshold=0.86,
            now=120.0,
        )
        assert sem.status == "SEMANTIC_HIT"
        assert sem.similarity >= 0.86
        assert sem.entry is not None and sem.entry.hit_count == 2

        unrelated = store.lookup_semantic(
            "gpt-4o-mini",
            tb,
            embedder.embed("How do I optimize GraphQL resolvers?"),
            threshold=0.86,
            now=130.0,
        )
        assert unrelated.status == "MISS"
    finally:
        store.close()


def test_model_and_temperature_scoping(tmp_path: Path) -> None:
    embedder = SemanticFeatureEmbedder(dim=384)
    store = SemanticCacheStore(db_path=tmp_path / "scope.db", embedding_dim=384)
    try:
        prompt = "How do I reset my API token?"
        _store_prompt(store, embedder, prompt, "Answer", model="gpt-4o-mini", temp=0.0)

        # Different model must miss both exact and semantic lookup.
        other_model_hash = compute_prompt_hash("gpt-4o", "det", normalize_text(prompt))
        assert store.lookup_exact("gpt-4o", "det", other_model_hash).status == "MISS"
        assert (
            store.lookup_semantic("gpt-4o", "det", embedder.embed(prompt), threshold=0.86).status
            == "MISS"
        )

        # Same model but creative temperature bucket must miss.
        high_temp_bucket = temperature_bucket(1.2)
        high_temp_hash = compute_prompt_hash(
            "gpt-4o-mini", high_temp_bucket, normalize_text(prompt)
        )
        assert store.lookup_exact("gpt-4o-mini", high_temp_bucket, high_temp_hash).status == "MISS"
        assert (
            store.lookup_semantic(
                "gpt-4o-mini", high_temp_bucket, embedder.embed(prompt), threshold=0.86
            ).status
            == "MISS"
        )
    finally:
        store.close()


def test_ttl_expiration(tmp_path: Path) -> None:
    embedder = SemanticFeatureEmbedder(dim=384)
    store = SemanticCacheStore(db_path=tmp_path / "ttl.db", embedding_dim=384, ttl_seconds=60)
    try:
        prompt = "How do I configure SAML SSO with Okta?"
        _store_prompt(store, embedder, prompt, "SSO guide", ttl_seconds=60, now=1000.0)

        tb = temperature_bucket(0.0)
        ph = compute_prompt_hash("gpt-4o-mini", tb, normalize_text(prompt))

        assert store.lookup_exact("gpt-4o-mini", tb, ph, now=1050.0).status == "EXACT_HIT"
        assert store.lookup_exact("gpt-4o-mini", tb, ph, now=1061.0).status == "MISS"
        assert store.count() == 0

        # Also verify expiry on semantic lookup path.
        _store_prompt(store, embedder, prompt, "SSO guide 2", ttl_seconds=30, now=2000.0)
        assert (
            store.lookup_semantic(
                "gpt-4o-mini",
                tb,
                embedder.embed("Guide to set up Okta SAML single sign-on"),
                threshold=0.86,
                now=2050.0,
            ).status
            == "MISS"
        )
        assert store.count() == 0
    finally:
        store.close()


def test_lru_eviction(tmp_path: Path) -> None:
    embedder = SemanticFeatureEmbedder(dim=384)
    store = SemanticCacheStore(db_path=tmp_path / "lru.db", embedding_dim=384, max_entries=2)
    try:
        p1 = "How do I reset my API token?"
        p2 = "How do I configure SAML SSO with Okta?"
        p3 = "How do I export security audit logs to Amazon S3?"

        _store_prompt(store, embedder, p1, "a1", now=10.0)
        _store_prompt(store, embedder, p2, "a2", now=20.0)

        # Touch p1 so p2 becomes least-recently-used.
        tb = temperature_bucket(0.0)
        h1 = compute_prompt_hash("gpt-4o-mini", tb, normalize_text(p1))
        h2 = compute_prompt_hash("gpt-4o-mini", tb, normalize_text(p2))
        h3 = compute_prompt_hash("gpt-4o-mini", tb, normalize_text(p3))
        assert store.lookup_exact("gpt-4o-mini", tb, h1, now=30.0).status == "EXACT_HIT"

        _store_prompt(store, embedder, p3, "a3", now=40.0)
        assert store.count() == 2
        assert store.lookup_exact("gpt-4o-mini", tb, h1, now=50.0).status == "EXACT_HIT"
        assert store.lookup_exact("gpt-4o-mini", tb, h2, now=50.0).status == "MISS"
        assert store.lookup_exact("gpt-4o-mini", tb, h3, now=50.0).status == "EXACT_HIT"
    finally:
        store.close()


def test_sqlite_reload_persistence_and_clear(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    embedder = SemanticFeatureEmbedder(dim=384)

    store1 = SemanticCacheStore(db_path=db_path, embedding_dim=384, ttl_seconds=86400)
    prompt = "How do I reset my API token?"
    _store_prompt(store1, embedder, prompt, "persisted-mini", model="gpt-4o-mini", now=10**10)
    _store_prompt(store1, embedder, prompt, "persisted-4o", model="gpt-4o", now=10**10)
    store1.close()

    # Re-open a fresh store instance against the same SQLite database.
    store2 = SemanticCacheStore(db_path=db_path, embedding_dim=384, ttl_seconds=86400)
    try:
        assert store2.count() == 2
        sem = store2.lookup_semantic(
            "gpt-4o-mini",
            "det",
            embedder.embed("Steps to regenerate my API key"),
            threshold=0.86,
            now=10**10 + 5,
        )
        assert sem.status == "SEMANTIC_HIT"
        assert sem.response_payload["choices"][0]["message"]["content"] == "persisted-mini"

        cleared_mini = store2.clear(model="gpt-4o-mini")
        assert cleared_mini == 1
        assert store2.count() == 1

        entries, total = store2.list_entries(limit=10, offset=0)
        assert total == 1
        assert entries[0].model == "gpt-4o"

        assert store2.clear() == 1
        assert store2.count() == 0
    finally:
        store2.close()
