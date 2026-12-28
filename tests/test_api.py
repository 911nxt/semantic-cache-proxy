"""Integration tests for FastAPI endpoints and live dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from semantic_cache_proxy.api import create_app
from semantic_cache_proxy.config import Settings


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        SIMILARITY_THRESHOLD=0.86,
        DB_PATH=str(tmp_path / "api_test.db"),
        SIMULATED_LATENCY_MS=0.0,
    )
    return TestClient(create_app(settings=cfg))


def test_dashboard_and_health_endpoints(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert "semantic-cache-proxy" in root.text
        assert "Interactive Prompt Playground" in root.text

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["upstream_mode"] == "simulated"
        assert body["cache_entries"] == 0


def test_openai_proxy_headers_metrics_entries_and_clear(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # 1. Seed miss
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "How do I reset my API token?"}],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["X-Cache-Status"] == "MISS"
        assert float(r1.headers["X-Proxy-Latency-Ms"]) >= 0.0
        assert r1.headers["X-Cache-Saved-USD"] == "0.000000"
        assert r1.json()["object"] == "chat.completion"

        # 2. L1 exact hit
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "How do I reset my API token?"}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["X-Cache-Status"] == "EXACT_HIT"
        assert float(r2.headers["X-Cache-Similarity"]) == 1.0
        assert float(r2.headers["X-Cache-Saved-USD"]) > 0.0

        # 3. L2 semantic hit
        r3 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Steps to regenerate my API key"}],
            },
        )
        assert r3.status_code == 200
        assert r3.headers["X-Cache-Status"] == "SEMANTIC_HIT"
        assert float(r3.headers["X-Cache-Similarity"]) >= 0.86
        assert float(r3.headers["X-Cache-Saved-USD"]) > 0.0

        # 4. Bypass header
        r4 = client.post(
            "/v1/chat/completions",
            headers={"Cache-Control": "no-cache"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "How do I reset my API token?"}],
            },
        )
        assert r4.status_code == 200
        assert r4.headers["X-Cache-Status"] == "BYPASS"

        # 5. Another model entry for filtered clear test
        r5 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": "How do I deploy the gateway container with Docker?",
                    }
                ],
            },
        )
        assert r5.status_code == 200
        assert r5.headers["X-Cache-Status"] == "MISS"

        # Metrics check
        m_resp = client.get("/v1/metrics")
        assert m_resp.status_code == 200
        m = m_resp.json()
        assert m["exact_hits"] == 1
        assert m["semantic_hits"] == 1
        assert m["misses"] == 2
        assert m["bypasses"] == 1
        assert m["usd_saved"] > 0.0
        assert m["tokens_saved"] > 0

        # Entries pagination & model filter
        e_all = client.get("/v1/cache/entries?limit=10&offset=0").json()
        assert e_all["total"] == 2
        e_mini = client.get("/v1/cache/entries?model=gpt-4o-mini").json()
        assert e_mini["total"] == 1
        assert e_mini["entries"][0]["hit_count"] == 2

        # Model-scoped clear
        c_mini = client.post("/v1/cache/clear?model=gpt-4o-mini")
        assert c_mini.status_code == 200
        assert c_mini.json() == {
            "cleared_entries": 1,
            "model": "gpt-4o-mini",
            "remaining_entries": 1,
        }

        # Full clear
        c_all = client.post("/v1/cache/clear")
        assert c_all.status_code == 200
        assert c_all.json()["remaining_entries"] == 0


def test_validation_rejects_empty_messages(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        resp = client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []})
        assert resp.status_code == 422
