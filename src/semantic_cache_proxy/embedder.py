"""Pluggable text embedders for semantic similarity caching."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import httpx
import numpy as np

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")

_PHRASE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("two factor authentication", "mfa"),
    ("two factor auth", "mfa"),
    ("2 factor authentication", "mfa"),
    ("multi factor authentication", "mfa"),
    ("single sign on", "sso"),
    ("set up", "configure"),
    ("turn on", "enable"),
    ("switch on", "enable"),
    ("turn off", "disable"),
    ("rate limits", "rate limit"),
    ("throttling quotas", "rate limit"),
    ("throttling quota", "rate limit"),
    ("request quota", "rate limit"),
    ("request quotas", "rate limit"),
    ("gateway timeout", "timeout"),
    ("http 504", "504"),
    ("http 429", "429"),
    ("http 401", "401"),
    ("events endpoint", "events api"),
    ("cursor based", "cursor"),
    ("read only", "readonly"),
    ("sign in", "login"),
    ("log in", "login"),
    ("forgot", "forgotten"),
    ("secret key", "api key"),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "give",
        "guide",
        "had",
        "has",
        "have",
        "help",
        "her",
        "here",
        "his",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "like",
        "make",
        "may",
        "me",
        "might",
        "my",
        "need",
        "of",
        "on",
        "onto",
        "or",
        "our",
        "please",
        "shall",
        "should",
        "show",
        "some",
        "step",
        "steps",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "use",
        "using",
        "via",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "work",
        "works",
        "working",
        "would",
        "you",
        "your",
    }
)

_SYNONYMS: dict[str, str] = {
    # Auth / keys / resets
    "token": "key",
    "secret": "key",
    "credential": "key",
    "apikey": "key",
    "regenerate": "reset",
    "rotate": "reset",
    "renew": "reset",
    "reissue": "reset",
    "refresh": "reset",
    "replace": "reset",
    "recover": "reset",
    "restore": "reset",
    # Config / lifecycle verbs
    "setup": "configure",
    "config": "configure",
    "activate": "enable",
    "integration": "",
    "build": "create",
    "generate": "create",
    "add": "create",
    "terminate": "cancel",
    "unsubscribe": "cancel",
    "stop": "cancel",
    "remove": "delete",
    "removed": "delete",
    "deleted": "delete",
    "erase": "delete",
    "purge": "delete",
    # Verification & observability
    "validate": "verify",
    "check": "verify",
    "confirm": "verify",
    "send": "export",
    "stream": "export",
    "transfer": "export",
    "fetch": "download",
    "retrieve": "download",
    "pull": "download",
    # Errors & infra
    "throw": "error",
    "return": "error",
    "returning": "error",
    "throws": "error",
    "client": "sdk",
    "proxy": "gateway",
    "run": "deploy",
    "launch": "deploy",
    "endpoint": "api",
    "call": "request",
    "fix": "resolve",
    "troubleshoot": "resolve",
    "debug": "resolve",
    # Billing / org / security
    "quota": "limit",
    "throttle": "rate",
    "throttling": "rate",
    "tier": "plan",
    "receipt": "invoice",
    "bill": "invoice",
    "billing": "billing",
    "payment": "billing",
    "team": "org",
    "organization": "org",
    "company": "org",
    "workspace": "org",
    "user": "account",
    "profile": "account",
    "2fa": "mfa",
    "twofactor": "mfa",
    "amazon": "aws",
    "whitelist": "allowlist",
    "window": "policy",
    "permission": "role",
    "readonly": "readonly",
    "plan": "plan",
}


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    lowered = text.lower().replace("-", " ").replace("_", " ")
    cleaned = _PUNCT_RE.sub(" ", lowered)
    return _SPACE_RE.sub(" ", cleaned).strip()


def _stem(word: str) -> str:
    """Apply conservative English suffix stripping."""
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
            stem = stem[:-1]
        return stem
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if len(stem) > 3 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
            stem = stem[:-1]
        return stem
    if word.endswith("es") and len(word) > 4 and word[-3] in ("s", "x", "z", "h"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def canonicalize_tokens(text: str) -> list[str]:
    """Convert raw text into canonical concept tokens for semantic hashing."""
    normalized = normalize_text(text)
    if not normalized:
        return []

    for phrase, replacement in _PHRASE_REPLACEMENTS:
        if phrase in normalized:
            normalized = normalized.replace(phrase, replacement)
    normalized = _SPACE_RE.sub(" ", normalized).strip()

    tokens: list[str] = []
    for raw in normalized.split(" "):
        if not raw or raw in _STOPWORDS:
            continue
        mapped = _SYNONYMS.get(raw)
        if mapped is None:
            stemmed = _stem(raw)
            mapped = _SYNONYMS.get(stemmed, stemmed)
        if not mapped or mapped in _STOPWORDS:
            continue
        tokens.append(mapped)

    return tokens


def _hash_bucket_and_sign(feature: str, dim: int) -> tuple[int, float]:
    """Deterministically hash a feature string to a vector index and +/-1 sign."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False)
    idx = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return idx, sign


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by all text embedders."""

    dim: int

    def embed(self, text: str) -> np.ndarray:
        """Return a 1-D float32 L2-normalized embedding vector."""
        ...

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return a 2-D float32 array of shape (len(texts), dim)."""
        ...


class SemanticFeatureEmbedder:
    """Fast offline NumPy embedder using canonical concept + char n-gram hashing.

    Combines synonym-canonicalized stems, order-independent concept bigrams, and
    character 3-5 grams projected via deterministic signed hashing and L2-normalized
    so paraphrased prompts yield high cosine similarity without external API keys.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _add_feature(self, vec: np.ndarray, feature: str, weight: float) -> None:
        idx, sign = _hash_bucket_and_sign(feature, self.dim)
        vec[idx] += sign * weight

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = canonicalize_tokens(text)

        if not tokens:
            fallback = normalize_text(text)
            if not fallback:
                return vec
            tokens = fallback.split(" ")

        # Deduplicated canonical concepts keep short paraphrases evenly weighted.
        unique_tokens = sorted(set(tokens))
        for token in unique_tokens:
            self._add_feature(vec, f"u:{token}", 1.0)

        # Order-independent concept bigrams capture paired intent ("okta"+"saml").
        if len(unique_tokens) >= 2:
            for i in range(len(unique_tokens)):
                for j in range(i + 1, min(len(unique_tokens), i + 4)):
                    pair = f"{unique_tokens[i]}_{unique_tokens[j]}"
                    self._add_feature(vec, f"b:{pair}", 0.28)

        # Character 3-5 grams on canonical phrase add typo and inflection resilience.
        canonical_phrase = " ".join(unique_tokens)
        padded = f"^{canonical_phrase}$"
        for n in (3, 4, 5):
            if len(padded) < n:
                continue
            for i in range(len(padded) - n + 1):
                ngram = padded[i : i + n]
                self._add_feature(vec, f"c{n}:{ngram}", 0.06)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts]).astype(np.float32, copy=False)


class OpenAICompatibleEmbedder:
    """Optional httpx client calling an OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self._client = httpx.Client(timeout=timeout_seconds)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = self._client.post(
            f"{self.base_url}/embeddings",
            headers=headers,
            json={"model": self.model, "input": texts},
        )
        response.raise_for_status()
        payload = response.json()
        vectors = [item["embedding"] for item in sorted(payload["data"], key=lambda x: x["index"])]
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        arr /= norms
        self.dim = arr.shape[1]
        return arr

    def close(self) -> None:
        self._client.close()
