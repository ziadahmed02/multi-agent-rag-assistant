"""Conversation state store: Redis when available, in-memory otherwise.

The production system kept conversation state in Redis so any worker could
resume a paused thread. This module preserves that contract — ``save`` /
``load`` by thread id — and falls back to a dict when Redis is not running,
so the demo and tests need no infrastructure.
"""
from __future__ import annotations

import json
import os


class InMemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, dict] = {}

    def save(self, thread_id: str, state: dict) -> None:
        self._data[thread_id] = json.loads(json.dumps(state, default=str))

    def load(self, thread_id: str) -> dict | None:
        return self._data.get(thread_id)


class RedisStore:
    def __init__(self, url: str):
        import redis  # imported lazily; optional dependency at runtime

        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._client.ping()

    def save(self, thread_id: str, state: dict) -> None:
        self._client.set(f"thread:{thread_id}", json.dumps(state, default=str))

    def load(self, thread_id: str) -> dict | None:
        raw = self._client.get(f"thread:{thread_id}")
        return json.loads(raw) if raw else None


def make_store():
    url = os.environ.get("REDIS_URL")
    if url:
        try:
            return RedisStore(url)
        except Exception:
            pass  # fall through to in-memory; never fail startup on cache
    return InMemoryStore()
