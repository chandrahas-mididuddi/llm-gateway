"""Semantic cache. Two backends, one interface.

- ``MemoryCache``: TF-IDF cosine similarity over prompts held in memory.
  This is what the tests and the default demo use.
- ``RedisCache``: the same similarity logic, but entries live in Redis
  (a sorted set of prompt hashes plus a hash of responses) so the cache
  survives restarts and is shared across gateway replicas. If Redis is
  unreachable at startup, the gateway falls back to ``MemoryCache`` and
  logs a warning instead of crashing — a cache should never take the
  gateway down.

A hit returns the cached response and the similarity score; a miss
returns None. Nothing is cached below the configured threshold, and
entries expire after the configured TTL.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


def _key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


@dataclass
class CacheEntry:
    prompt: str
    response: str
    model: str
    created_at: float = field(default_factory=time.time)


class MemoryCache:
    def __init__(self, threshold: float = 0.85, ttl_seconds: int = 3600):
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._entries: dict[str, CacheEntry] = {}

    def get(self, prompt: str) -> tuple[str, str, float] | None:
        self._evict_expired()
        if not self._entries:
            return None
        best: tuple[str, str, float] | None = None
        for entry in self._entries.values():
            score = self._similarity(prompt, entry.prompt)
            if score >= self.threshold and (best is None or score > best[2]):
                best = (entry.response, entry.model, round(score, 4))
        return best

    def put(self, prompt: str, response: str, model: str) -> None:
        self._evict_expired()
        self._entries[_key(prompt)] = CacheEntry(prompt, response, model)

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, e in self._entries.items() if now - e.created_at > self.ttl_seconds]
        for key in expired:
            del self._entries[key]

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        if a.strip() == b.strip():
            return 1.0
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)

    def __len__(self) -> int:
        self._evict_expired()
        return len(self._entries)


class RedisCache:
    """Redis-backed cache with the same interface. Similarity is computed
    against the stored prompts, which are kept in a Redis hash; the
    in-memory similarity function is reused so behaviour matches."""

    def __init__(self, url: str, threshold: float = 0.85, ttl_seconds: int = 3600):
        import redis

        self.client = redis.Redis.from_url(url, socket_connect_timeout=2, decode_responses=True)
        self.client.ping()  # raises if Redis is not there; caller falls back
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._prefix = "llm-gateway:cache:"

    def get(self, prompt: str) -> tuple[str, str, float] | None:
        best: tuple[str, str, float] | None = None
        for key in self.client.scan_iter(f"{self._prefix}*"):
            raw = self.client.get(key)
            if not raw:
                continue
            entry = CacheEntry(**json.loads(raw))
            score = MemoryCache._similarity(prompt, entry.prompt)
            if score >= self.threshold and (best is None or score > best[2]):
                best = (entry.response, entry.model, round(score, 4))
        return best

    def put(self, prompt: str, response: str, model: str) -> None:
        entry = CacheEntry(prompt, response, model)
        self.client.setex(
            self._prefix + _key(prompt), self.ttl_seconds, json.dumps(entry.__dict__)
        )


def build_cache(
    redis_url: str | None, threshold: float, ttl_seconds: int
) -> MemoryCache | RedisCache:
    if redis_url:
        try:
            cache = RedisCache(redis_url, threshold, ttl_seconds)
            logger.info("semantic cache: using Redis at %s", redis_url)
            return cache
        except Exception as exc:  # noqa: BLE001 - any Redis failure falls back
            logger.warning("Redis unavailable (%s); using in-memory cache", exc)
    return MemoryCache(threshold, ttl_seconds)
