# Vendored from Hermes Agent (https://github.com/NousResearch/hermes-agent),
# commit 68a579f098e57b22e4b7d768735af81cd8246059, file plugins/web/searxng/provider.py.
# Copyright (c) 2025 Nous Research. MIT License: see LICENSE.hermes-agent in this directory.
#
# Modifications for CAM Live (2026-12-01):
# * the instance URL is given to the constructor (CAM's executor configuration) instead of being read from the
#   ``SEARXNG_URL`` environment variable at call time; the Hermes base class / setup schema are dropped;
# * ``search`` accepts SearXNG's documented query parameters (categories, engines, language, time_range, pageno,
#   safesearch) in ``params`` and the HTTP ``get`` callable of the caller (see hermes_common.http_get_json);
# * besides Hermes's ``data.web`` rows (unchanged shape), the reply carries ``data.meta`` (unresponsive engines,
#   suggestions, answers, corrections, number of results) and ``data.extra`` (per row: engines, category,
#   publishedDate, score), so CAM can report which upstream engines answered and why the others did not.
"""SearXNG search via a self-hosted instance (``/search?format=json``).

Search-only — SearXNG aggregates upstream engines but does not fetch URLs.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

from .hermes_common import http_get_json, search_fail, search_ok, titled_rows

logger = logging.getLogger(__name__)

#: SearXNG query parameters CAM passes through (https://docs.searxng.org/dev/search_api.html)
PASS_THROUGH = ("categories", "engines", "language", "time_range", "pageno", "safesearch")


class SearXNGWebSearchProvider:
    """Search via a self-hosted SearXNG instance."""

    NAME = "searxng"
    DISPLAY_NAME = "SearXNG"

    def __init__(self, base_url: str, timeout_s: float = 15.0):
        self.base_url = (base_url or "").rstrip("/")
        self.timeout_s = timeout_s

    name = property(lambda self: self.NAME)
    display_name = property(lambda self: self.DISPLAY_NAME)

    def is_available(self) -> bool:
        return bool(self.base_url)

    def search(self, query: str, limit: int = 5, *, params: Optional[Dict[str, Any]] = None,
               get: Callable[..., Any]) -> dict[str, Any]:
        base_url = self.base_url
        if not base_url:
            return search_fail("SEARXNG_URL is not set")
        q: Dict[str, Any] = {"q": query, "format": "json", "pageno": 1}
        for k in PASS_THROUGH:
            v = (params or {}).get(k)
            if v not in (None, "", []):
                q[k] = ",".join(str(x) for x in v) if isinstance(v, (list, tuple)) else v
        data, failure = http_get_json(
            "SearXNG", f"{base_url}/search", params=q,
            headers={"Accept": "application/json"}, timeout=self.timeout_s, logger=logger,
            reach_target=f"SearXNG at {base_url}", get=get,
        )
        if failure is not None:
            return failure
        raw_results = data.get("results", []) if isinstance(data, dict) else []
        # SearXNG may return a score field; sort descending and cap to limit.
        sorted_results = sorted(raw_results, key=lambda r: float(r.get("score", 0) or 0), reverse=True)[:limit]
        web_results = titled_rows(sorted_results, "content")
        logger.info("SearXNG search '%s': %d results (from %d raw, limit %d)", query, len(web_results),
                    len(raw_results), limit)
        out = search_ok(web_results)
        # CAM addition: what SearXNG reports beside the rows
        out["data"]["extra"] = [{"engines": [str(e) for e in (r.get("engines") or [])][:12],
                                 "category": str(r.get("category") or ""),
                                 "publishedDate": str(r.get("publishedDate") or ""),
                                 "score": float(r.get("score", 0) or 0)} for r in sorted_results]
        out["data"]["meta"] = {
            "number_of_results": len(raw_results),
            "unresponsive_engines": [[str(x) for x in pair][:2] for pair in (data.get("unresponsive_engines") or [])
                                     if isinstance(pair, (list, tuple))],
            "suggestions": [str(s) for s in (data.get("suggestions") or [])][:10],
            "corrections": [str(s) for s in (data.get("corrections") or [])][:10],
            "answers": [str(a.get("answer", a) if isinstance(a, dict) else a) for a in (data.get("answers") or [])][:5],
        }
        return out
