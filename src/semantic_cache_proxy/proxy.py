"""Core semantic caching proxy orchestrator and real-time telemetry recorder."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from semantic_cache_proxy.config import Settings
from semantic_cache_proxy.embedder import Embedder, normalize_text
from semantic_cache_proxy.models import (
    CacheStatus,
    ChatCompletionRequest,
    MetricsSummary,
)
from semantic_cache_proxy.pricing import (
    calculate_cost_usd,
    estimate_messages_tokens,
    estimate_tokens,
    extract_message_text,
)
from semantic_cache_proxy.store import (
    SemanticCacheStore,
    compute_prompt_hash,
    temperature_bucket,
)
from semantic_cache_proxy.upstream import UpstreamLLM


@dataclass
class ProxyResult:
    """Outcome returned by SemanticCacheProxy.handle_chat_completion."""

    response_payload: dict[str, Any]
    cache_status: CacheStatus
    similarity: float
    saved_usd: float
    latency_ms: float
    entry_id: str | None = None

    def response_headers(self) -> dict[str, str]:
        return {
            "X-Cache-Status": self.cache_status,
            "X-Cache-Similarity": f"{self.similarity:.4f}",
            "X-Cache-Saved-USD": f"{self.saved_usd:.6f}",
            "X-Proxy-Latency-Ms": f"{self.latency_ms:.2f}",
        }


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _should_bypass(headers: Mapping[str, str]) -> bool:
    for key, val in headers.items():
        if key.lower() == "cache-control":
            directives = {part.strip().lower().split("=")[0] for part in val.split(",")}
            if "no-cache" in directives or "no-store" in directives:
                return True
    return False


def _extract_threshold_override(headers: Mapping[str, str], default_threshold: float) -> float:
    for key, val in headers.items():
        if key.lower() == "x-cache-threshold":
            try:
                parsed = float(val.strip())
            except ValueError:
                return default_threshold
            if parsed > 1.0:
                # Values > 1.0 intentionally disable L2 semantic matching (exact-only mode).
                return parsed
            return max(0.0, parsed)
    return default_threshold


def build_cache_key_text(request: ChatCompletionRequest) -> str:
    """Build canonical prompt text from chat messages for hashing and embedding."""
    if len(request.messages) == 1:
        return extract_message_text(request.messages[0])
    parts: list[str] = []
    for msg in request.messages:
        text = extract_message_text(msg).strip()
        if text:
            if msg.role == "user" and len(request.messages) == 1:
                parts.append(text)
            else:
                parts.append(f"{msg.role}: {text}")
    return "\n".join(parts)


def _extract_usage(
    request: ChatCompletionRequest,
    response_payload: dict[str, Any],
) -> tuple[int, int]:
    usage = response_payload.get("usage")
    if isinstance(usage, dict):
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        if p_tok > 0 or c_tok > 0:
            return p_tok, c_tok

    prompt_tokens = estimate_messages_tokens(request.messages)
    completion_text = ""
    choices = response_payload.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        if isinstance(msg.get("content"), str):
            completion_text = msg["content"]
    completion_tokens = estimate_tokens(completion_text)
    return prompt_tokens, completion_tokens


class SemanticCacheProxy:
    """Coordinates L1 exact lookup, L2 semantic lookup, upstream fallback, and telemetry."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SemanticCacheStore,
        embedder: Embedder,
        upstream: UpstreamLLM,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.upstream = upstream

        self._started_at = time.time()
        self._lock = threading.Lock()
        self._total_requests = 0
        self._exact_hits = 0
        self._semantic_hits = 0
        self._misses = 0
        self._bypasses = 0
        self._prompt_tokens_saved = 0
        self._completion_tokens_saved = 0
        self._usd_saved = 0.0
        self._estimated_total_usd = 0.0
        self._hit_latencies_ms: deque[float] = deque(maxlen=10_000)
        self._miss_latencies_ms: deque[float] = deque(maxlen=10_000)

    def _record_metrics(
        self,
        *,
        status: CacheStatus,
        latency_ms: float,
        request_cost_usd: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._estimated_total_usd += request_cost_usd
            if status == "EXACT_HIT":
                self._exact_hits += 1
                self._prompt_tokens_saved += prompt_tokens
                self._completion_tokens_saved += completion_tokens
                self._usd_saved += request_cost_usd
                self._hit_latencies_ms.append(latency_ms)
            elif status == "SEMANTIC_HIT":
                self._semantic_hits += 1
                self._prompt_tokens_saved += prompt_tokens
                self._completion_tokens_saved += completion_tokens
                self._usd_saved += request_cost_usd
                self._hit_latencies_ms.append(latency_ms)
            elif status == "MISS":
                self._misses += 1
                self._miss_latencies_ms.append(latency_ms)
            else:
                self._bypasses += 1
                self._miss_latencies_ms.append(latency_ms)

    async def handle_chat_completion(
        self,
        request: ChatCompletionRequest,
        headers: Mapping[str, str] | None = None,
    ) -> ProxyResult:
        """Process an OpenAI-compatible chat completion through L1/L2 caching layers."""
        started = time.perf_counter()
        hdrs = headers or {}
        model = (request.model or self.settings.DEFAULT_MODEL).strip()
        effective_request = (
            request if request.model else request.model_copy(update={"model": model})
        )
        temp_bucket = temperature_bucket(effective_request.temperature)
        bypass = _should_bypass(hdrs)
        threshold = _extract_threshold_override(hdrs, self.settings.SIMILARITY_THRESHOLD)

        prompt_text = build_cache_key_text(effective_request)
        norm_prompt = normalize_text(prompt_text)
        prompt_hash = compute_prompt_hash(model, temp_bucket, norm_prompt)

        if bypass:
            response_payload = await self.upstream.complete(effective_request)
            prompt_tokens, completion_tokens = _extract_usage(effective_request, response_payload)
            cost_usd = calculate_cost_usd(model, prompt_tokens, completion_tokens)
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._record_metrics(
                status="BYPASS",
                latency_ms=latency_ms,
                request_cost_usd=cost_usd,
            )
            return ProxyResult(
                response_payload=response_payload,
                cache_status="BYPASS",
                similarity=0.0,
                saved_usd=0.0,
                latency_ms=latency_ms,
            )

        # Tier L1: O(1) exact SHA-256 hash lookup.
        exact_hit = self.store.lookup_exact(model, temp_bucket, prompt_hash)
        if exact_hit.status == "EXACT_HIT" and exact_hit.entry and exact_hit.response_payload:
            p_tok = exact_hit.entry.prompt_tokens
            c_tok = exact_hit.entry.completion_tokens
            saved_usd = calculate_cost_usd(model, p_tok, c_tok)
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._record_metrics(
                status="EXACT_HIT",
                latency_ms=latency_ms,
                request_cost_usd=saved_usd,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
            )
            return ProxyResult(
                response_payload=exact_hit.response_payload,
                cache_status="EXACT_HIT",
                similarity=1.0,
                saved_usd=saved_usd,
                latency_ms=latency_ms,
                entry_id=exact_hit.entry.id,
            )

        # Compute embedding once (used for L2 lookup and write-through on miss).
        embedding = self.embedder.embed(prompt_text)

        # Tier L2: Vectorized cosine similarity search (skipped if threshold > 1.0).
        best_similarity = 0.0
        if threshold <= 1.0:
            sem_hit = self.store.lookup_semantic(model, temp_bucket, embedding, threshold)
            best_similarity = sem_hit.similarity
            if sem_hit.status == "SEMANTIC_HIT" and sem_hit.entry and sem_hit.response_payload:
                p_tok = sem_hit.entry.prompt_tokens
                c_tok = sem_hit.entry.completion_tokens
                saved_usd = calculate_cost_usd(model, p_tok, c_tok)
                latency_ms = (time.perf_counter() - started) * 1000.0
                self._record_metrics(
                    status="SEMANTIC_HIT",
                    latency_ms=latency_ms,
                    request_cost_usd=saved_usd,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )
                return ProxyResult(
                    response_payload=sem_hit.response_payload,
                    cache_status="SEMANTIC_HIT",
                    similarity=sem_hit.similarity,
                    saved_usd=saved_usd,
                    latency_ms=latency_ms,
                    entry_id=sem_hit.entry.id,
                )

        # Cache miss: invoke upstream LLM and write-through to SQLite + NumPy store.
        response_payload = await self.upstream.complete(effective_request)
        prompt_tokens, completion_tokens = _extract_usage(effective_request, response_payload)
        entry = self.store.put(
            model=model,
            temp_bucket=temp_bucket,
            prompt_hash=prompt_hash,
            prompt_text=prompt_text,
            response_payload=response_payload,
            embedding=embedding,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttl_seconds=self.settings.CACHE_TTL_SECONDS,
        )
        cost_usd = calculate_cost_usd(model, prompt_tokens, completion_tokens)
        latency_ms = (time.perf_counter() - started) * 1000.0
        self._record_metrics(
            status="MISS",
            latency_ms=latency_ms,
            request_cost_usd=cost_usd,
        )
        return ProxyResult(
            response_payload=response_payload,
            cache_status="MISS",
            similarity=best_similarity,
            saved_usd=0.0,
            latency_ms=latency_ms,
            entry_id=entry.id,
        )

    def get_metrics(self) -> MetricsSummary:
        """Build a live JSON telemetry snapshot."""
        with self._lock:
            total = self._total_requests
            exact = self._exact_hits
            semantic = self._semantic_hits
            misses = self._misses
            bypasses = self._bypasses
            cacheable = exact + semantic + misses
            hits = exact + semantic
            hit_rate = (hits / cacheable * 100.0) if cacheable > 0 else 0.0
            exact_rate = (exact / cacheable * 100.0) if cacheable > 0 else 0.0
            sem_rate = (semantic / cacheable * 100.0) if cacheable > 0 else 0.0

            p_saved = self._prompt_tokens_saved
            c_saved = self._completion_tokens_saved
            usd_saved = self._usd_saved
            est_total = self._estimated_total_usd
            cost_red = (usd_saved / est_total * 100.0) if est_total > 0.0 else 0.0

            hit_lats = list(self._hit_latencies_ms)
            miss_lats = list(self._miss_latencies_ms)

        avg_hit = (sum(hit_lats) / len(hit_lats)) if hit_lats else 0.0
        avg_miss = (sum(miss_lats) / len(miss_lats)) if miss_lats else 0.0
        speedup = (avg_miss / avg_hit) if (avg_hit > 0.0 and avg_miss > 0.0) else 0.0

        return MetricsSummary(
            total_requests=total,
            exact_hits=exact,
            semantic_hits=semantic,
            misses=misses,
            bypasses=bypasses,
            hit_rate_pct=round(hit_rate, 2),
            exact_hit_rate_pct=round(exact_rate, 2),
            semantic_hit_rate_pct=round(sem_rate, 2),
            tokens_saved=p_saved + c_saved,
            prompt_tokens_saved=p_saved,
            completion_tokens_saved=c_saved,
            usd_saved=round(usd_saved, 6),
            estimated_total_usd_without_cache=round(est_total, 6),
            cost_reduction_pct=round(cost_red, 2),
            avg_hit_latency_ms=round(avg_hit, 2),
            avg_miss_latency_ms=round(avg_miss, 2),
            p50_hit_latency_ms=round(_percentile(hit_lats, 50.0), 2),
            p95_hit_latency_ms=round(_percentile(hit_lats, 95.0), 2),
            p50_miss_latency_ms=round(_percentile(miss_lats, 50.0), 2),
            p95_miss_latency_ms=round(_percentile(miss_lats, 95.0), 2),
            latency_speedup_x=round(speedup, 2),
            cache_entries=self.store.count(),
            max_cache_entries=self.settings.MAX_CACHE_ENTRIES,
            similarity_threshold=self.settings.SIMILARITY_THRESHOLD,
            uptime_seconds=round(time.time() - self._started_at, 1),
        )
