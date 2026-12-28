"""Model token pricing table, token estimation, and USD savings calculator."""

from __future__ import annotations

import math

from semantic_cache_proxy.models import ChatMessage, PricingRate

PRICING_TABLE: dict[str, PricingRate] = {
    "gpt-4o": PricingRate(
        model="gpt-4o",
        input_per_1m_usd=2.50,
        output_per_1m_usd=10.00,
    ),
    "gpt-4o-mini": PricingRate(
        model="gpt-4o-mini",
        input_per_1m_usd=0.15,
        output_per_1m_usd=0.60,
    ),
    "claude-3-5-sonnet": PricingRate(
        model="claude-3-5-sonnet",
        input_per_1m_usd=3.00,
        output_per_1m_usd=15.00,
    ),
    "gemini-2.5-flash": PricingRate(
        model="gemini-2.5-flash",
        input_per_1m_usd=0.30,
        output_per_1m_usd=2.50,
    ),
    "gemini-2.5-pro": PricingRate(
        model="gemini-2.5-pro",
        input_per_1m_usd=1.25,
        output_per_1m_usd=10.00,
    ),
}

_DEFAULT_RATE = PRICING_TABLE["gpt-4o-mini"]


def get_pricing_rate(model: str) -> PricingRate:
    """Resolve pricing rate for an exact or versioned model identifier."""
    normalized = model.strip().lower()
    if normalized in PRICING_TABLE:
        return PRICING_TABLE[normalized]

    # Longest-prefix match handles versioned snapshots like gpt-4o-mini-2024-07-18.
    for key in sorted(PRICING_TABLE, key=len, reverse=True):
        if normalized.startswith(key):
            return PRICING_TABLE[key]

    return _DEFAULT_RATE


def estimate_tokens(text: str) -> int:
    """Estimate token count using a lightweight character/word heuristic."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    char_est = math.ceil(len(cleaned) / 4.0)
    word_est = math.ceil(len(cleaned.split()) * 1.3)
    return max(1, char_est, word_est)


def extract_message_text(message: ChatMessage) -> str:
    """Extract plain text from string or multimodal OpenAI message content."""
    if message.content is None:
        return ""
    if isinstance(message.content, str):
        return message.content
    parts: list[str] = []
    for item in message.content:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
    return " ".join(parts)


def estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    """Estimate prompt token count across chat messages including framing overhead."""
    total = 3
    for msg in messages:
        total += 4 + estimate_tokens(extract_message_text(msg))
    return total


def calculate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculate exact USD cost for a request/response token pair."""
    rate = get_pricing_rate(model)
    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * rate.input_per_1m_usd
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * rate.output_per_1m_usd
    return input_cost + output_cost
