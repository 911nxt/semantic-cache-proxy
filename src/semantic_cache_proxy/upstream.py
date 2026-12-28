"""Upstream LLM backends: live OpenAI-compatible HTTP client and offline simulator."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Protocol, runtime_checkable

import httpx

from semantic_cache_proxy.models import ChatCompletionRequest
from semantic_cache_proxy.pricing import (
    estimate_messages_tokens,
    estimate_tokens,
    extract_message_text,
)

_TOPIC_ANSWERS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("api", "token", "key", "regenerate", "rotate"),
        "To rotate your API key, open Dashboard -> Developer Settings -> API Keys, "
        "click 'Generate New Key', update your runtime secret manager (AWS Secrets Manager "
        "or Vault), verify traffic on the new key, and revoke the previous credential.",
    ),
    (
        ("rate", "limit", "quota", "throttl"),
        "Enterprise workspaces receive 1,200 requests/minute and 2,000,000 tokens/minute "
        "per region by default. Burst capacity supports 2x for 30 seconds; HTTP 429 responses "
        "include `Retry-After` and `X-RateLimit-Remaining` headers.",
    ),
    (
        ("saml", "sso", "okta"),
        "Configure SAML 2.0 SSO with Okta by adding our Assertion Consumer Service (ACS) URL "
        "and Entity ID in your Okta app, mapping `email` and `groups` attributes, uploading "
        "the IdP XML metadata under Security -> SSO, and enforcing SSO after a test login.",
    ),
    (
        ("webhook", "hmac", "signature"),
        "Verify incoming webhook requests by computing HMAC-SHA256 over the raw request body "
        "using your webhook signing secret and comparing the hex digest against the "
        "`X-Webhook-Signature` header using a constant-time comparison (`hmac.compare_digest`).",
    ),
    (
        ("invoice", "receipt", "billing", "pdf"),
        "Download monthly invoice PDFs from Settings -> Billing -> Invoices. Organization "
        "owners and billing admins can also enable automated email delivery to an accounts "
        "payable alias on the first day of each billing cycle.",
    ),
    (
        ("mfa", "two-factor", "two factor", "2fa"),
        "Enable MFA for your organization under Settings -> Security -> Multi-Factor Auth. "
        "Choose TOTP authenticator apps or WebAuthn passkeys, enforce a 7-day enrollment grace "
        "period, and download recovery codes for workspace administrators.",
    ),
    (
        ("audit", "log", "s3"),
        "Stream security audit logs to Amazon S3 under Security -> Audit Logs -> Destinations. "
        "Provide the bucket name, AWS region, and IAM role ARN with `s3:PutObject` permissions. "
        "Events are flushed every 5 minutes as gzipped JSON Lines.",
    ),
    (
        ("rbac", "role", "permission"),
        "Create a custom read-only RBAC role under Settings -> Access Control -> Roles. "
        "Click 'New Role', grant `projects:read`, `logs:read`, and `metrics:read`, leave write "
        "scopes unchecked, and assign the role to target groups or service accounts.",
    ),
    (
        ("504", "timeout", "sdk"),
        "HTTP 504 errors in the Python SDK typically indicate upstream proxy timeouts or large "
        "unstreamed completions. Increase client timeout to 60s, enable exponential backoff "
        "retries on 502/503/504, and switch long generations to streaming responses.",
    ),
    (
        ("cancel", "terminate", "subscription"),
        "Cancel your subscription in Settings -> Billing -> Plan -> Cancel Plan. Access remains "
        "active through the end of the current paid billing period, after which the workspace "
        "downgrades to the free tier and retains data for 30 days.",
    ),
    (
        ("retention", "deleted", "removed"),
        "Deleted records are soft-deleted for 30 days for point-in-time recovery, then permanently "
        "purged from primary storage. Encrypted backups age out automatically within 90 days "
        "in compliance with enterprise retention policies.",
    ),
    (
        ("docker", "container", "deploy"),
        "Build the image with `docker build -t semantic-cache-proxy .` and run it via "
        "`docker run -p 8000:8000 -v cache_data:/app/data semantic-cache-proxy`. Mount `/app/data` "
        "so the SQLite cache persists across container restarts.",
    ),
    (
        ("cursor", "pagination", "events"),
        "The events API uses opaque cursor pagination. Pass `?limit=100`, read `next_cursor` "
        "from the response payload, and supply `?cursor=<next_cursor>` on the next request "
        "until `has_more` returns `false`.",
    ),
    (
        ("allowlist", "whitelist", "ip"),
        "Configure an IP allowlist under Settings -> Security -> Network Access. Add CIDR ranges "
        "for your NAT gateways or VPN egress IPs, test from a staging key first, and enable "
        "enforcement for API and dashboard traffic.",
    ),
    (
        ("password", "forgotten", "recover"),
        "Reset a forgotten password via the 'Forgot password?' link on the sign-in screen. "
        "Open the single-use verification link sent to your email (valid for 15 minutes) "
        "and choose a passphrase with at least 12 characters.",
    ),
)


@runtime_checkable
class UpstreamLLM(Protocol):
    """Protocol for upstream LLM completion backends."""

    mode: str

    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """Execute a chat completion request and return an OpenAI-compatible payload."""
        ...

    async def aclose(self) -> None:
        """Release any underlying network resources."""
        ...


class OpenAICompatibleUpstream:
    """Async httpx client proxying to an OpenAI-compatible /v1/chat/completions API."""

    mode: str = "live"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(timeout=timeout_seconds)

    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = request.model_dump(exclude_none=True)
        response = await self._client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    async def aclose(self) -> None:
        await self._client.aclose()


class SimulatedLLMUpstream:
    """Deterministic offline upstream LLM with configurable latency and realistic tokens."""

    mode: str = "simulated"

    def __init__(self, latency_ms: float = 0.0, default_model: str = "gpt-4o-mini") -> None:
        self.latency_ms = max(0.0, latency_ms)
        self.default_model = default_model

    def _synthesize_answer(self, prompt_text: str) -> str:
        lowered = prompt_text.lower()
        best_score = 0
        best_answer: str | None = None
        for keywords, answer in _TOPIC_ANSWERS:
            score = sum(1 for kw in keywords if kw in lowered)
            if score > best_score:
                best_score = score
                best_answer = answer
        if best_score >= 2 and best_answer is not None:
            return best_answer
        return (
            f"Simulated enterprise assistant response for: '{prompt_text.strip()}'. "
            "Configure `UPSTREAM_BASE_URL` and `UPSTREAM_API_KEY` to forward cache misses "
            "to any OpenAI-compatible provider while retaining L1/L2 semantic caching."
        )

    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        if self.latency_ms > 0.0:
            await asyncio.sleep(self.latency_ms / 1000.0)

        model = request.model or self.default_model
        user_texts = [extract_message_text(m) for m in request.messages if m.role == "user"]
        prompt_text = user_texts[-1] if user_texts else extract_message_text(request.messages[-1])
        answer = self._synthesize_answer(prompt_text)

        prompt_tokens = estimate_messages_tokens(request.messages)
        completion_tokens = max(48, estimate_tokens(answer) * 2)
        total_tokens = prompt_tokens + completion_tokens
        digest = hashlib.sha256(f"{model}:{prompt_text}".encode()).hexdigest()[:12]

        return {
            "id": f"chatcmpl-sim-{digest}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        }

    async def aclose(self) -> None:
        return None
