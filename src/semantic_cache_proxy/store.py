"""Persistent SQLite + in-memory NumPy vector matrix cache store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from semantic_cache_proxy.embedder import normalize_text
from semantic_cache_proxy.models import CacheEntry, CacheLookupResult

ScopeKey = tuple[str, str]  # (model, temperature_bucket)


def temperature_bucket(temperature: float | None) -> str:
    """Map continuous temperature values into discrete cache isolation buckets."""
    temp = 0.0 if temperature is None else float(temperature)
    if temp <= 0.1:
        return "det"
    if temp <= 0.4:
        return "low"
    if temp <= 0.8:
        return "med"
    return "high"


def compute_prompt_hash(model: str, temp_bucket: str, normalized_prompt: str) -> str:
    """Compute a SHA-256 cache key scoped to model and temperature bucket."""
    canonical = f"{model.strip().lower()}|{temp_bucket}|{normalized_prompt}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class _Record:
    id: str
    model: str
    temperature_bucket: str
    prompt_hash: str
    normalized_prompt: str
    response_json: str
    embedding: np.ndarray
    prompt_tokens: int
    completion_tokens: int
    hit_count: int
    created_at: float
    last_accessed_at: float
    expires_at: float

    def to_model(self, now: float) -> CacheEntry:
        return CacheEntry(
            id=self.id,
            model=self.model,
            temperature_bucket=self.temperature_bucket,
            prompt_hash=self.prompt_hash,
            normalized_prompt=self.normalized_prompt,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            hit_count=self.hit_count,
            created_at=self.created_at,
            last_accessed_at=self.last_accessed_at,
            expires_at=self.expires_at,
            ttl_remaining_seconds=max(0.0, round(self.expires_at - now, 1)),
        )


class _ScopeMatrix:
    """Vectorized NumPy matrix for fast cosine similarity search within one scope."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.ids: list[str] = []
        self.vectors: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._dirty = False

    def add(self, entry_id: str, vec: np.ndarray) -> None:
        self.ids.append(entry_id)
        self.vectors.append(vec.astype(np.float32, copy=False))
        self._dirty = True

    def remove(self, entry_id: str) -> None:
        try:
            idx = self.ids.index(entry_id)
        except ValueError:
            return
        self.ids.pop(idx)
        self.vectors.pop(idx)
        self._dirty = True

    def replace_vector(self, entry_id: str, vec: np.ndarray) -> None:
        try:
            idx = self.ids.index(entry_id)
        except ValueError:
            self.add(entry_id, vec)
            return
        self.vectors[idx] = vec.astype(np.float32, copy=False)
        self._dirty = True

    def matrix(self) -> np.ndarray:
        if self._dirty or self._matrix is None:
            if not self.vectors:
                self._matrix = np.zeros((0, self.dim), dtype=np.float32)
            else:
                self._matrix = np.vstack(self.vectors).astype(np.float32, copy=False)
            self._dirty = False
        return self._matrix


class SemanticCacheStore:
    """Two-tier (L1 SHA-256 + L2 NumPy cosine) cache backed by SQLite persistence."""

    def __init__(
        self,
        db_path: str | Path = "data/semantic_cache.db",
        embedding_dim: int = 384,
        ttl_seconds: int = 86400,
        max_entries: int = 5000,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._records: dict[str, _Record] = {}
        self._exact_index: dict[str, str] = {}  # prompt_hash -> entry_id
        self._matrices: dict[ScopeKey, _ScopeMatrix] = {}
        self._load_from_db()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    temperature_bucket TEXT NOT NULL DEFAULT 'det',
                    prompt_hash TEXT NOT NULL UNIQUE,
                    normalized_prompt TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_scope "
                "ON cache_entries (model, temperature_bucket);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_lru "
                "ON cache_entries (last_accessed_at ASC);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_expires "
                "ON cache_entries (expires_at ASC);"
            )

    def _load_from_db(self) -> None:
        now = time.time()
        with self._lock:
            self._records.clear()
            self._exact_index.clear()
            self._matrices.clear()

            with self._conn:
                self._conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (now,))

            rows = self._conn.execute(
                """
                SELECT id, model, temperature_bucket, prompt_hash, normalized_prompt,
                       response_json, embedding_blob, prompt_tokens, completion_tokens,
                       hit_count, created_at, last_accessed_at, expires_at
                FROM cache_entries
                ORDER BY last_accessed_at ASC
                """
            ).fetchall()

            for row in rows:
                vec = np.frombuffer(row["embedding_blob"], dtype=np.float32).copy()
                if vec.shape[0] != self.embedding_dim:
                    continue
                record = _Record(
                    id=row["id"],
                    model=row["model"],
                    temperature_bucket=row["temperature_bucket"],
                    prompt_hash=row["prompt_hash"],
                    normalized_prompt=row["normalized_prompt"],
                    response_json=row["response_json"],
                    embedding=vec,
                    prompt_tokens=row["prompt_tokens"],
                    completion_tokens=row["completion_tokens"],
                    hit_count=row["hit_count"],
                    created_at=row["created_at"],
                    last_accessed_at=row["last_accessed_at"],
                    expires_at=row["expires_at"],
                )
                self._index_record(record)

    def _index_record(self, record: _Record) -> None:
        self._records[record.id] = record
        self._exact_index[record.prompt_hash] = record.id
        scope = (record.model, record.temperature_bucket)
        scope_mat = self._matrices.get(scope)
        if scope_mat is None:
            scope_mat = _ScopeMatrix(self.embedding_dim)
            self._matrices[scope] = scope_mat
        scope_mat.add(record.id, record.embedding)

    def _remove_record_locked(self, entry_id: str, delete_sql: bool = True) -> bool:
        record = self._records.pop(entry_id, None)
        if record is None:
            return False
        if self._exact_index.get(record.prompt_hash) == entry_id:
            self._exact_index.pop(record.prompt_hash, None)
        scope = (record.model, record.temperature_bucket)
        scope_mat = self._matrices.get(scope)
        if scope_mat is not None:
            scope_mat.remove(entry_id)
            if not scope_mat.ids:
                self._matrices.pop(scope, None)
        if delete_sql:
            with self._conn:
                self._conn.execute("DELETE FROM cache_entries WHERE id = ?", (entry_id,))
        return True

    def _touch_hit_locked(self, record: _Record, now: float) -> None:
        record.hit_count += 1
        record.last_accessed_at = now
        with self._conn:
            self._conn.execute(
                "UPDATE cache_entries SET hit_count = ?, last_accessed_at = ? WHERE id = ?",
                (record.hit_count, record.last_accessed_at, record.id),
            )

    def _purge_expired_locked(self, now: float) -> int:
        expired_ids = [eid for eid, rec in self._records.items() if rec.expires_at <= now]
        if not expired_ids:
            return 0
        for eid in expired_ids:
            self._remove_record_locked(eid, delete_sql=False)
        with self._conn:
            self._conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (now,))
        return len(expired_ids)

    def _evict_lru_locked(self) -> int:
        overflow = len(self._records) - self.max_entries
        if overflow <= 0:
            return 0
        candidates = sorted(
            self._records.values(),
            key=lambda r: (r.last_accessed_at, r.created_at),
        )
        to_evict = [rec.id for rec in candidates[:overflow]]
        for eid in to_evict:
            self._remove_record_locked(eid, delete_sql=False)
        with self._conn:
            self._conn.executemany(
                "DELETE FROM cache_entries WHERE id = ?",
                [(eid,) for eid in to_evict],
            )
        return len(to_evict)

    def purge_expired(self, now: float | None = None) -> int:
        """Delete expired cache entries from memory and SQLite."""
        ts = time.time() if now is None else now
        with self._lock:
            return self._purge_expired_locked(ts)

    def lookup_exact(
        self,
        model: str,
        temp_bucket: str,
        prompt_hash: str,
        *,
        now: float | None = None,
    ) -> CacheLookupResult:
        """Perform an O(1) L1 SHA-256 lookup scoped by model and temperature bucket."""
        ts = time.time() if now is None else now
        with self._lock:
            entry_id = self._exact_index.get(prompt_hash)
            if entry_id is None:
                return CacheLookupResult(status="MISS", similarity=0.0)

            record = self._records.get(entry_id)
            if record is None:
                self._exact_index.pop(prompt_hash, None)
                return CacheLookupResult(status="MISS", similarity=0.0)

            if record.expires_at <= ts:
                self._remove_record_locked(entry_id, delete_sql=True)
                return CacheLookupResult(status="MISS", similarity=0.0)

            if record.model != model or record.temperature_bucket != temp_bucket:
                return CacheLookupResult(status="MISS", similarity=0.0)

            self._touch_hit_locked(record, ts)
            return CacheLookupResult(
                status="EXACT_HIT",
                similarity=1.0,
                entry=record.to_model(ts),
                response_payload=json.loads(record.response_json),
            )

    def lookup_semantic(
        self,
        model: str,
        temp_bucket: str,
        embedding: np.ndarray,
        threshold: float,
        *,
        now: float | None = None,
    ) -> CacheLookupResult:
        """Perform vectorized L2 cosine similarity lookup within the model/temp scope."""
        ts = time.time() if now is None else now
        query = np.asarray(embedding, dtype=np.float32)
        qnorm = float(np.linalg.norm(query))
        if qnorm == 0.0:
            return CacheLookupResult(status="MISS", similarity=0.0)
        if abs(qnorm - 1.0) > 1e-5:
            query = query / qnorm

        with self._lock:
            scope = (model, temp_bucket)
            scope_mat = self._matrices.get(scope)
            if scope_mat is None or not scope_mat.ids:
                return CacheLookupResult(status="MISS", similarity=0.0)

            mat = scope_mat.matrix()
            scores = mat @ query
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])

            # Check if the top hit is expired; if so, purge and retry once against fresh items.
            while best_score >= threshold:
                best_id = scope_mat.ids[best_idx]
                record = self._records.get(best_id)
                if record is None or record.expires_at <= ts:
                    self._remove_record_locked(best_id, delete_sql=True)
                    scope_mat = self._matrices.get(scope)
                    if scope_mat is None or not scope_mat.ids:
                        return CacheLookupResult(status="MISS", similarity=0.0)
                    mat = scope_mat.matrix()
                    scores = mat @ query
                    best_idx = int(np.argmax(scores))
                    best_score = float(scores[best_idx])
                    continue

                self._touch_hit_locked(record, ts)
                return CacheLookupResult(
                    status="SEMANTIC_HIT",
                    similarity=min(1.0, max(0.0, round(best_score, 6))),
                    entry=record.to_model(ts),
                    response_payload=json.loads(record.response_json),
                )

            return CacheLookupResult(
                status="MISS",
                similarity=min(1.0, max(0.0, round(best_score, 6))),
            )

    def put(
        self,
        *,
        model: str,
        temp_bucket: str,
        prompt_hash: str,
        prompt_text: str,
        response_payload: dict[str, Any],
        embedding: np.ndarray,
        prompt_tokens: int,
        completion_tokens: int,
        ttl_seconds: int | None = None,
        now: float | None = None,
    ) -> CacheEntry:
        """Persist a new or updated cache entry, enforcing TTL cleanup and LRU eviction."""
        ts = time.time() if now is None else now
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        expires_at = ts + ttl
        norm_prompt = normalize_text(prompt_text)
        response_json = json.dumps(response_payload, ensure_ascii=False)

        vec = np.asarray(embedding, dtype=np.float32).copy()
        norm = float(np.linalg.norm(vec))
        if norm > 0.0 and abs(norm - 1.0) > 1e-5:
            vec /= norm
        blob = vec.tobytes()

        with self._lock:
            self._purge_expired_locked(ts)

            existing_id = self._exact_index.get(prompt_hash)
            if existing_id is not None and existing_id in self._records:
                rec = self._records[existing_id]
                rec.normalized_prompt = norm_prompt
                rec.response_json = response_json
                rec.embedding = vec
                rec.prompt_tokens = prompt_tokens
                rec.completion_tokens = completion_tokens
                rec.last_accessed_at = ts
                rec.expires_at = expires_at
                scope_mat = self._matrices.get((rec.model, rec.temperature_bucket))
                if scope_mat is not None:
                    scope_mat.replace_vector(rec.id, vec)
                with self._conn:
                    self._conn.execute(
                        """
                        UPDATE cache_entries
                        SET normalized_prompt = ?, response_json = ?, embedding_blob = ?,
                            prompt_tokens = ?, completion_tokens = ?, last_accessed_at = ?,
                            expires_at = ?
                        WHERE id = ?
                        """,
                        (
                            norm_prompt,
                            response_json,
                            blob,
                            prompt_tokens,
                            completion_tokens,
                            ts,
                            expires_at,
                            rec.id,
                        ),
                    )
                return rec.to_model(ts)

            entry_id = uuid.uuid4().hex
            rec = _Record(
                id=entry_id,
                model=model,
                temperature_bucket=temp_bucket,
                prompt_hash=prompt_hash,
                normalized_prompt=norm_prompt,
                response_json=response_json,
                embedding=vec,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                hit_count=0,
                created_at=ts,
                last_accessed_at=ts,
                expires_at=expires_at,
            )
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO cache_entries (
                        id, model, temperature_bucket, prompt_hash, normalized_prompt,
                        response_json, embedding_blob, prompt_tokens, completion_tokens,
                        hit_count, created_at, last_accessed_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.id,
                        rec.model,
                        rec.temperature_bucket,
                        rec.prompt_hash,
                        rec.normalized_prompt,
                        rec.response_json,
                        blob,
                        rec.prompt_tokens,
                        rec.completion_tokens,
                        rec.hit_count,
                        rec.created_at,
                        rec.last_accessed_at,
                        rec.expires_at,
                    ),
                )
            self._index_record(rec)
            self._evict_lru_locked()
            return rec.to_model(ts)

    def list_entries(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        model: str | None = None,
    ) -> tuple[list[CacheEntry], int]:
        """Return paginated non-expired cache entries sorted by most recently accessed."""
        now = time.time()
        with self._lock:
            self._purge_expired_locked(now)
            records = list(self._records.values())
            if model:
                target = model.strip().lower()
                records = [r for r in records if r.model.lower() == target]
            records.sort(key=lambda r: r.last_accessed_at, reverse=True)
            total = len(records)
            page = records[offset : offset + limit]
            return [r.to_model(now) for r in page], total

    def clear(self, model: str | None = None) -> int:
        """Delete all entries, or only entries matching a given model namespace."""
        with self._lock:
            if not model:
                count = len(self._records)
                self._records.clear()
                self._exact_index.clear()
                self._matrices.clear()
                with self._conn:
                    self._conn.execute("DELETE FROM cache_entries")
                return count

            target = model.strip().lower()
            to_delete = [eid for eid, rec in self._records.items() if rec.model.lower() == target]
            for eid in to_delete:
                self._remove_record_locked(eid, delete_sql=False)
            with self._conn:
                self._conn.execute("DELETE FROM cache_entries WHERE lower(model) = ?", (target,))
            return len(to_delete)

    def count(self) -> int:
        """Return current number of cached entries in memory."""
        with self._lock:
            return len(self._records)

    def close(self) -> None:
        """Close the underlying SQLite database connection."""
        with self._lock:
            self._conn.close()
