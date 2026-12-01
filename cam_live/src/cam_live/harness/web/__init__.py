"""cam_live.harness.web — keyless internet research for CAM (``web.search``, ``web.fetch``, ``web.fetch_many``).

Search: a private SearXNG instance on this machine (supervisor service ``searxng``, ``http://127.0.0.1:8888``),
queried through the SearXNG provider vendored from Hermes Agent (``vendor/``, MIT, upstream commit recorded there).
Extraction: trafilatura (static pages), crawl4ai on CAM's Chromium behind the harness's network guard (JavaScript
pages, parallel rendering). See :mod:`.executor` for the tools and the authorization model.
"""
from .executor import DEFAULT_SEARXNG_URL, ENV_SEARXNG_URL, WebConfig, WebResearchExecutor

__all__ = ["WebResearchExecutor", "WebConfig", "DEFAULT_SEARXNG_URL", "ENV_SEARXNG_URL"]
