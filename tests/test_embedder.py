"""Unit tests for SemanticFeatureEmbedder and text normalization."""

from __future__ import annotations

import numpy as np

from semantic_cache_proxy.embedder import SemanticFeatureEmbedder, normalize_text


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def test_normalize_text_strips_punctuation_and_case() -> None:
    assert normalize_text("  How do I reset my API-token?! ") == "how do i reset my api token"


def test_embeddings_are_deterministic_and_unit_normalized() -> None:
    embedder = SemanticFeatureEmbedder(dim=384)
    v1 = embedder.embed("How do I reset my API token?")
    v2 = embedder.embed("How do I reset my API token?")
    assert v1.shape == (384,)
    assert v1.dtype == np.float32
    assert np.allclose(v1, v2)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)


def test_paraphrases_produce_high_cosine_similarity() -> None:
    embedder = SemanticFeatureEmbedder(dim=384)
    pairs = [
        ("How do I reset my API token?", "Steps to regenerate my API key"),
        ("How do I configure SAML SSO with Okta?", "Guide to set up Okta SAML single sign-on"),
        (
            "How can I verify the webhook HMAC signature?",
            "Steps to validate the HMAC webhook signature",
        ),
        (
            "How do I enable two-factor authentication for my team?",
            "Steps to turn on MFA for our organization",
        ),
        (
            "How do I export security audit logs to Amazon S3?",
            "Can you show me how to send security audit logs to AWS S3?",
        ),
    ]
    for a, b in pairs:
        sim = _cosine(embedder.embed(a), embedder.embed(b))
        assert sim >= 0.86, f"Expected >= 0.86 for ({a!r}, {b!r}), got {sim:.4f}"


def test_unrelated_and_superficial_overlap_prompts_stay_below_threshold() -> None:
    embedder = SemanticFeatureEmbedder(dim=384)
    pairs = [
        ("How do I reset my API token?", "How do I reset my forgotten account password?"),
        (
            "How do I reset my API token?",
            "Can I reset my staging database schema from the CLI?",
        ),
        (
            "How do I configure SAML SSO with Okta?",
            "How do I optimize nested GraphQL resolver queries?",
        ),
        (
            "Where can I download my monthly billing invoice PDF?",
            "What are the VRAM requirements for quantized Llama inference?",
        ),
        (
            "How do I enable two-factor authentication for my team?",
            "How do I mute Slack alert notifications during maintenance windows?",
        ),
    ]
    for a, b in pairs:
        sim = _cosine(embedder.embed(a), embedder.embed(b))
        assert sim < 0.70, f"Unexpectedly high similarity {sim:.4f} for ({a!r}, {b!r})"


def test_empty_text_and_batch_embedding() -> None:
    embedder = SemanticFeatureEmbedder(dim=128)
    zero_vec = embedder.embed("   !!!  ")
    assert zero_vec.shape == (128,)
    assert float(np.linalg.norm(zero_vec)) == 0.0

    batch = embedder.embed_batch(["hello world", "api rate limits"])
    assert batch.shape == (2, 128)
    assert embedder.embed_batch([]).shape == (0, 128)
