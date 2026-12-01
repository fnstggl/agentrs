# Vendored from Hermes Agent (https://github.com/NousResearch/hermes-agent),
# commit 68a579f098e57b22e4b7d768735af81cd8246059, file plugins/web/_common.py.
# Copyright (c) 2025 Nous Research. MIT License: see LICENSE.hermes-agent in this directory.
#
# Modifications for CAM Live (2026-12-01):
# * only the result shapes, the origin-status helpers, ``titled_rows`` and ``http_get_json`` are kept (the keyless
#   ring, vendor SDK caching, interrupt guards, setup schemas and the provider base class are not used by CAM);
# * ``http_get_json`` takes the HTTP ``get`` callable as an argument instead of calling ``httpx.get`` itself, so the
#   request goes through the CAM executor's authorized client (one ``ExecContext.check`` per request); its error
#   texts and classification are unchanged.
"""Shared plumbing for web-search providers: result shapes and origin-status helpers (from Hermes Agent)."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

import httpx

SEARCH_LIMIT_CAP = 20  # every vendor here caps max_results at 20 server-side


# --- Result shapes (key order is part of the contract — it reaches the model as JSON) ---
def search_ok(web_results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"success": True, "data": {"web": web_results}}


def search_fail(error: str) -> dict[str, Any]:
    return {"success": False, "error": error}


def title_hit(title: str, url: str, description: str, position: int) -> dict[str, Any]:
    """Title-first row — the historical wire shape of brave/searxng/ddgs/tavily/xai."""
    return {"title": title, "url": url, "description": description, "position": position}


def document(url: str, title: str, content: str, *, source_url: Optional[str] = None) -> dict[str, Any]:
    """Successful extract entry; ``raw_content`` mirrors ``content`` for the legacy pipeline."""
    return {
        "url": url, "title": title, "content": content, "raw_content": content,
        "metadata": {"sourceURL": url if source_url is None else source_url, "title": title},
    }


def page_error(url: str, error: str) -> dict[str, Any]:
    return {"url": url, "title": "", "content": "", "error": error}


# --- Origin HTTP status (the target page's answer, not the vendor API's) ---
_ORIGIN_HTTP_ERROR_RE = re.compile(r"HTTP \d{3} from origin(?::|$)")


def is_origin_http_error(error: Any) -> bool:
    """True for an ``error`` string built by ``origin_http_error`` (the target page's own answer)."""
    return isinstance(error, str) and _ORIGIN_HTTP_ERROR_RE.match(error) is not None


def origin_http_error(status: Any, reason: Any = None) -> Optional[str]:
    """``HTTP <status> from origin[: reason]`` when the target answered >= 400, else None."""
    if isinstance(status, bool):
        return None
    try:
        code = int(status)
    except (TypeError, ValueError):
        return None
    if code < 400:
        return None
    detail = str(reason or "").strip()
    return f"HTTP {code} from origin: {detail}" if detail else f"HTTP {code} from origin"


def with_origin_status(entry: dict[str, Any], status: Any, reason: Any = None) -> dict[str, Any]:
    """Set ``error`` on an extract entry whose target answered >= 400; the error page body
    stays in ``content`` (it can still explain the refusal)."""
    if error := origin_http_error(status, reason):
        entry["error"] = error
    return entry


# --- HTTP helpers ---
def http_get_json(
    label: str, url: str, *, params: dict[str, Any], headers: dict[str, str], timeout: float,
    logger: logging.Logger, reach_target: Optional[str] = None, get: Callable[..., Any],
) -> tuple[Any, Optional[dict[str, Any]]]:
    """GET ``url`` and parse JSON → ``(data, None)`` or ``(None, failure_dict)``.
    ``reach_target`` overrides the "Could not reach ..." subject (SearXNG includes its URL).
    CAM: ``get(url, params=, headers=, timeout=)`` is the caller's authorized HTTP GET returning an httpx.Response."""
    try:
        resp = get(url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.warning("%s HTTP error: %s", label, exc)
        return None, search_fail(f"{label} returned HTTP {exc.response.status_code}")
    except httpx.RequestError as exc:
        logger.warning("%s request error: %s", label, exc)
        return None, search_fail(f"Could not reach {reach_target or label}: {exc}")
    try:
        return resp.json(), None
    except Exception as exc:
        logger.warning("%s response parse error: %s", label, exc)
        return None, search_fail(f"Could not parse {label} response as JSON")


def titled_rows(raw_results: list[dict[str, Any]], description_key: str) -> list[dict[str, Any]]:
    """Brave/SearXNG row normalizer: ``str()`` every field, 1-based positions."""
    return [
        title_hit(str(r.get("title", "")), str(r.get("url", "")), str(r.get(description_key, "")), i + 1)
        for i, r in enumerate(raw_results)
    ]
