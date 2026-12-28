"""Pydantic v2 domain and API schemas for semantic-cache-proxy."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CacheStatus = Literal["EXACT_HIT", "SEMANTIC_HIT", "MISS", "BYPASS"]


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = ""
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request payload."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False
    user: str | None = None


class CacheEntry(BaseModel):
    """Metadata representation of a stored cache entry."""

    id: str
    model: str
    temperature_bucket: str
    prompt_hash: str
    normalized_prompt: str
    prompt_tokens: int
    completion_tokens: int
    hit_count: int
    created_at: float
    last_accessed_at: float
    expires_at: float
    ttl_remaining_seconds: float = 0.0


class CacheLookupResult(BaseModel):
    """Outcome of a cache lookup operation."""

    status: Literal["EXACT_HIT", "SEMANTIC_HIT", "MISS"]
    similarity: float = 0.0
    entry: CacheEntry | None = None
    response_payload: dict[str, Any] | None = None


class MetricsSummary(BaseModel):
    """Aggregated real-time telemetry snapshot."""

    total_requests: int
    exact_hits: int
    semantic_hits: int
    misses: int
    bypasses: int
    hit_rate_pct: float
    exact_hit_rate_pct: float
    semantic_hit_rate_pct: float
    tokens_saved: int
    prompt_tokens_saved: int
    completion_tokens_saved: int
    usd_saved: float
    estimated_total_usd_without_cache: float
    cost_reduction_pct: float
    avg_hit_latency_ms: float
    avg_miss_latency_ms: float
    p50_hit_latency_ms: float
    p95_hit_latency_ms: float
    p50_miss_latency_ms: float
    p95_miss_latency_ms: float
    latency_speedup_x: float
    cache_entries: int
    max_cache_entries: int
    similarity_threshold: float
    uptime_seconds: float


class PricingRate(BaseModel):
    """USD pricing per 1 million input/output tokens."""

    model: str
    input_per_1m_usd: float
    output_per_1m_usd: float


class BenchmarkResult(BaseModel):
    """Single-mode summary produced by the benchmark runner."""

    mode: str
    total_requests: int
    exact_hits: int
    semantic_hits: int
    misses: int
    hit_rate_pct: float
    false_hits: int
    false_hit_rate_pct: float
    total_cost_usd: float
    usd_saved: float
    cost_reduction_pct: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_speedup_x: float
    p95_speedup_x: float


class ClearCacheRequest(BaseModel):
    """Optional request body for POST /v1/cache/clear."""

    model: str | None = None


class ClearCacheResponse(BaseModel):
    """Response returned after clearing cached entries."""

    cleared_entries: int
    model: str | None = None
    remaining_entries: int
