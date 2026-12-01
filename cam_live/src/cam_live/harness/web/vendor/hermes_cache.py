# Vendored from Hermes Agent (https://github.com/NousResearch/hermes-agent),
# commit 68a579f098e57b22e4b7d768735af81cd8246059, file tools/web_result_cache.py.
# Copyright (c) 2025 Nous Research. MIT License: see LICENSE.hermes-agent in this directory.
#
# Modifications for CAM Live (2026-12-01):
# * only the in-memory search memo (TTL + single-flight), the limit buckets and the helpers it needs are kept; the
#   disk-backed extract cache is replaced by CAM's document store (cam_live.harness.web.store);
# * the TTL and the clock are constructor arguments (CAM's ``Clock``) instead of Hermes config / hermes_time;
# * the memo key carries the SearXNG parameters as well as the query (``params_key``).
"""Search memo for web.search: TTL-bounded, only successful responses cache, concurrent identical queries share one
upstream request. Limits bucket to 10/20/50/100 so near-identical requests share an entry."""

import json
import logging
import re
import threading
from typing import Callable, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Requested limits round UP to a bucket so cache keys collide on purpose.
_LIMIT_BUCKETS = (10, 20, 50, 100)

DEFAULT_TTL_MINUTES = 20


def bucket_limit(limit: int) -> int:
    """Round a requested result count up to the nearest bucket."""
    return next((b for b in _LIMIT_BUCKETS if limit <= b), _LIMIT_BUCKETS[-1])


def normalize_query(query: str) -> str:
    """Case-fold and collapse whitespace so trivial variants share an entry."""
    return re.sub(r"\s+", " ", (query or "").strip().lower())


def host_slug(url: str) -> str:
    """Filesystem-safe hostname slug for cache filenames (``"page"`` when hostless)."""
    host = (urlparse(url).hostname or "page").replace(":", "_")
    return re.sub(r"[^A-Za-z0-9._-]", "-", host)[:60].strip("-") or "page"


def _deep_copy(response: dict) -> dict:
    """Defensive copy so callers mutating a hit never corrupt the cached entry."""
    return json.loads(json.dumps(response))


class SearchMemo:
    """TTL memo + single-flight coalescer for search responses. Thread-safe: identical queries can race (parallel
    actions); per-key locks make the losers wait for (and share) the winner's response."""

    def __init__(self, now: Callable[[], float], ttl_s: float = DEFAULT_TTL_MINUTES * 60.0) -> None:
        self._now, self.ttl_s = now, float(ttl_s)
        self._store: dict[tuple, tuple[float, dict]] = {}  # key -> (expires_at, response)
        self._store_lock = threading.Lock()
        self._key_locks: dict[tuple, threading.Lock] = {}

    @staticmethod
    def _key(provider: str, query: str, limit: int, params_key: str = "") -> tuple:
        return (provider, normalize_query(query), bucket_limit(limit), params_key)

    def lookup(self, provider: str, query: str, limit: int, params_key: str = "") -> Optional[dict]:
        if self.ttl_s <= 0:
            return None
        key = self._key(provider, query, limit, params_key)
        with self._store_lock:
            hit = self._store.get(key)
            if hit is None or self._now() >= hit[0]:
                self._store.pop(key, None)
                return None
        logger.info("web_search cache hit: %r via %s", query, provider)
        return _deep_copy(hit[1])

    def store(self, provider: str, query: str, limit: int, response: dict, params_key: str = "") -> None:
        """Cache a SUCCESSFUL response for the bucketed key."""
        if self.ttl_s <= 0 or not isinstance(response, dict) or not response.get("success"):
            return
        key = self._key(provider, query, limit, params_key)
        with self._store_lock:
            now = self._now()  # opportunistic expiry sweep bounds memory
            for k in [k for k, (exp, _) in self._store.items() if now >= exp]:
                del self._store[k]
            self._store[key] = (now + self.ttl_s, _deep_copy(response))

    def flight_lock(self, provider: str, query: str, limit: int, params_key: str = "") -> threading.Lock:
        """Per-key lock held around lookup-miss → upstream request → store."""
        key = self._key(provider, query, limit, params_key)
        with self._store_lock:
            lock = self._key_locks.get(key)
            if lock is None:
                # Bound the lock table, but never evict a HELD lock: dropping one lets a concurrent
                # identical request mint a fresh lock and issue a duplicate upstream call.
                if len(self._key_locks) > 256:
                    self._key_locks = {k: v for k, v in self._key_locks.items() if v.locked()}
                lock = self._key_locks[key] = threading.Lock()
            return lock

    def clear(self) -> None:
        """Drop all cached entries (tests; config changes)."""
        with self._store_lock:
            self._store.clear()
            self._key_locks.clear()


def slice_search_response(response: dict, limit: int) -> dict:
    """Trim a bucketed response's result list down to the caller's limit."""
    try:
        web = response.get("data", {}).get("web")
        if isinstance(web, list) and len(web) > limit:
            out = _deep_copy(response)
            out["data"]["web"] = out["data"]["web"][:limit]
            if isinstance(out["data"].get("extra"), list):         # CAM: the per-row extras follow the rows
                out["data"]["extra"] = out["data"]["extra"][:limit]
            return out
    except Exception:
        pass
    return response


def content_sha(content: str) -> str:
    """Digest of text as it reads back from a text file (CRLF/CR -> LF, leading BOM dropped)."""
    import hashlib
    normalized = content.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


__all__ = ["SearchMemo", "bucket_limit", "normalize_query", "slice_search_response", "host_slug", "content_sha",
           "DEFAULT_TTL_MINUTES"]
