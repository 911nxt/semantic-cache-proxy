"""Runtime configuration powered by Pydantic BaseSettings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for semantic-cache-proxy."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    SIMILARITY_THRESHOLD: float = Field(default=0.86, ge=0.0, le=1.0)
    CACHE_TTL_SECONDS: int = Field(default=86400, ge=1)
    MAX_CACHE_ENTRIES: int = Field(default=5000, ge=1)
    EMBEDDING_DIM: int = Field(default=384, ge=32, le=4096)
    DB_PATH: str = Field(default="data/semantic_cache.db")

    UPSTREAM_BASE_URL: str = Field(default="")
    UPSTREAM_API_KEY: str = Field(default="")
    DEFAULT_MODEL: str = Field(default="gpt-4o-mini")

    EMBEDDING_BASE_URL: str = Field(default="")
    EMBEDDING_API_KEY: str = Field(default="")
    EMBEDDING_MODEL: str = Field(default="text-embedding-3-small")

    SIMULATED_LATENCY_MS: float = Field(default=0.0, ge=0.0)
    LOG_LEVEL: str = Field(default="INFO")
