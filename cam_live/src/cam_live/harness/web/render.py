"""JavaScript rendering for the web executor: crawl4ai (Playwright Chromium) behind the harness's network guard.

crawl4ai drives CAM's shared Chromium (``harness.browser.find_chromium`` / ``PLAYWRIGHT_BROWSERS_PATH``) through a
private, password-protected forward proxy (the browser executor's :class:`~cam_live.harness.browser._NetGuard`): the
browser has no other way out. Every connection the page makes is decided before it is forwarded:

* only public addresses (an IP literal or a name that resolves to a non-public address is refused; the proxy
  connects to exactly the addresses it resolved);
* only reads (GET / HEAD / OPTIONS, and CONNECT tunnels judged per host); any other method is refused, also in
  the page itself (a route handler aborts it), service workers and WebTransport are disabled;
* each new host is put to the authorization layer as ``web.request`` (part of loading the page the granted
  ``web.fetch`` loads; rate limits apply).

Rendering is honest about being automated: crawl4ai's ``--disable-blink-features=AutomationControlled`` flag is
removed, no stealth / user simulation / navigator overrides are used, and a challenge page is reported, never
solved.
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence, Tuple
from urllib.parse import urlsplit

from .net import address_reason, host_reason

#: (method, url, tunnel "host:port" or "", resolved peer addresses) -> (allowed, reason)
Decide = Callable[[str, str, str, List[str]], Tuple[bool, str]]
READ_METHODS = ("GET", "HEAD", "OPTIONS")
_EVASION_FLAGS = ("--disable-blink-features=AutomationControlled",)


@dataclass
class Rendered:
    url: str
    final_url: str = ""
    status: int = 0
    html: str = ""
    markdown: str = ""
    error: str = ""
    elapsed_s: float = 0.0
    blocked: List[Dict[str, str]] = field(default_factory=list)


def crawl4ai_available() -> Tuple[bool, str]:
    try:
        import importlib.util
        if importlib.util.find_spec("crawl4ai") is None:
            return False, "crawl4ai is not installed"
    except Exception as e:  # noqa: BLE001
        return False, f"crawl4ai cannot be found ({type(e).__name__})"
    from ..browser import find_chromium
    if not find_chromium(os.getuid(), os.getgid()) and not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        return False, "no Chromium executable for this uid (PLAYWRIGHT_BROWSERS_PATH / shared install)"
    return True, ""


def headless_user_agent() -> str:
    """The user agent headless Chromium sends by itself (``HeadlessChrome/<version>``, the version of the Chromium
    Playwright drives) -- what CAM's own browser sends; crawl4ai needs one spelled out."""
    ver = "0.0.0.0"
    try:
        import json
        import playwright
        p = os.path.join(os.path.dirname(playwright.__file__), "driver", "package", "browsers.json")
        with open(p, encoding="utf-8") as f:
            ver = next(b["browserVersion"] for b in json.load(f)["browsers"] if b.get("name") == "chromium")
    except Exception:  # noqa: BLE001 — an unknown version is still an honest headless user agent
        pass
    return f"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/{ver} Safari/537.36"


def _browsers_path() -> str:
    from ..browser import SHARED_BROWSERS_DIR, find_chromium
    pbp = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
    if pbp and pbp != "0":
        return pbp
    exe = find_chromium(os.getuid(), os.getgid())
    if exe:                                    # .../<browsers dir>/chromium-<rev>/chrome-linux*/chrome
        return os.path.dirname(os.path.dirname(os.path.dirname(exe)))
    return SHARED_BROWSERS_DIR


class Renderer:
    def __init__(self, base_dir: str, *, max_concurrent: int = 2, user_agent: str = "",
                 settle_s: float = 1.0):
        self.base_dir = os.path.abspath(base_dir)
        self.user_agent, self.settle_s = user_agent, settle_s
        self._sem = threading.BoundedSemaphore(max(1, int(max_concurrent)))

    def _prepare_env(self) -> None:
        os.makedirs(self.base_dir, mode=0o700, exist_ok=True)
        # crawl4ai keeps its own small database and logs under $CRAWL4_AI_BASE_DIRECTORY/.crawl4ai (read at import)
        os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", self.base_dir)
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", _browsers_path())
        os.environ.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")     # no advertising banner on the service's stdout

    def render(self, urls: Sequence[str], decide: Decide, *, timeout_s: float = 30.0) -> Dict[str, Rendered]:
        """Render ``urls`` in one guarded browser (in parallel when several); one :class:`Rendered` per URL."""
        self._prepare_env()
        box: Dict[str, Any] = {}

        def run() -> None:
            try:
                box["out"] = asyncio.run(self._run(list(urls), decide, timeout_s))
            except BaseException as e:  # noqa: BLE001 — reported per URL below
                box["error"] = e
        with self._sem:
            t = threading.Thread(target=run, name="web-render", daemon=True)
            t.start()
            t.join(timeout_s * max(1, len(urls)) + 60.0)
        if "out" in box:
            return box["out"]
        err = box.get("error")
        why = f"{type(err).__name__}: {err}" if err is not None else "the renderer did not finish in time"
        return {u: Rendered(url=u, error=f"render failed: {why}"[:600]) for u in urls}

    async def _run(self, urls: List[str], decide: Decide, timeout_s: float) -> Dict[str, Rendered]:
        import logging
        import warnings
        logging.getLogger("crawl4ai").setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
            from crawl4ai.async_configs import ProxyConfig
        from ..browser import _GUARD_JS, _NO_SW_JS, EXTRA_DISABLED_FEATURES, _NetGuard, playwright_disabled_features

        loop = asyncio.get_running_loop()
        blocked: List[Dict[str, str]] = []

        class _Adapter:
            """The part of BrowserExecutor that _NetGuard calls."""

            async def _net_decide(self, sess: Any, method: str, url: str, *, tunnel: str = "", document: bool = False,
                                  main: bool = False, resource: str = "", peer_ips: Sequence[str] = ()) -> Tuple[bool, str]:
                ok, why = await loop.run_in_executor(None, decide, method.upper(), url, tunnel, list(peer_ips))
                if not ok:
                    blocked.append({"url": url[:300], "method": method.upper(), "reason": why[:300]})
                return ok, why

        guard = _NetGuard(_Adapter(), None)
        await guard.start()
        out: Dict[str, Rendered] = {}
        try:
            bcfg = BrowserConfig(
                headless=True, verbose=False, java_script_enabled=True, ignore_https_errors=False,
                proxy_config=ProxyConfig(server=f"http://127.0.0.1:{guard.port}", username=guard.user,
                                         password=guard.password),
                user_agent=self.user_agent or headless_user_agent(),
                init_scripts=[_NO_SW_JS, _GUARD_JS],
                extra_args=["--proxy-bypass-list=<-loopback>", "--disable-quic",
                            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                            "--webrtc-ip-handling-policy=disable_non_proxied_udp",
                            "--disable-background-networking", "--disable-component-update", "--no-first-run"]
                + _disabled_features(playwright_disabled_features(), EXTRA_DISABLED_FEATURES))
            rcfg = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, page_timeout=int(timeout_s * 1000),
                                    wait_until="load", delay_before_return_html=self.settle_s, verbose=False,
                                    semaphore_count=min(4, max(1, len(urls))), stream=False,
                                    exclude_external_images=True, check_robots_txt=False, magic=False,
                                    simulate_user=False, override_navigator=False)
            crawler = AsyncWebCrawler(config=bcfg)
            _without_evasion_flags(crawler)

            async def on_context(page: Any, context: Any = None, **_: Any) -> Any:
                async def route(r: Any) -> None:
                    req = r.request
                    scheme = urlsplit(req.url).scheme
                    if scheme in ("data", "blob", "about"):
                        return await r.continue_()
                    if scheme not in ("http", "https") or req.method.upper() not in READ_METHODS:
                        blocked.append({"url": req.url[:300], "method": req.method.upper(),
                                        "reason": "rendering issues read requests only"})
                        return await r.abort("blockedbyclient")
                    await r.continue_()
                ctx = context if context is not None else page.context
                await ctx.route("**/*", route)
                return page

            crawler.crawler_strategy.set_hook("on_page_context_created", on_context)
            t0 = time.perf_counter()
            await crawler.start()
            try:
                if len(urls) == 1:
                    results = [await crawler.arun(urls[0], config=rcfg)]
                else:
                    results = list(await crawler.arun_many(urls, config=rcfg))
            finally:
                await crawler.close()
            elapsed = time.perf_counter() - t0
            by_url = {}
            for r in results:
                by_url.setdefault(getattr(r, "url", ""), r)
            for i, u in enumerate(urls):
                r = by_url.get(u) or (results[i] if i < len(results) else None)
                if r is None:
                    out[u] = Rendered(url=u, error="the renderer returned no result", elapsed_s=elapsed)
                    continue
                md = getattr(r, "markdown", None)
                md_text = str(getattr(md, "raw_markdown", "") or (md if isinstance(md, str) else "") or "")
                out[u] = Rendered(url=u, final_url=str(getattr(r, "redirected_url", "") or u),
                                  status=int(getattr(r, "status_code", 0) or 0),
                                  html=str(getattr(r, "html", "") or ""), markdown=md_text,
                                  error="" if getattr(r, "success", False) else
                                  str(getattr(r, "error_message", "") or "render failed")[:600],
                                  elapsed_s=elapsed)
        finally:
            await guard.close()
        for r in out.values():
            r.blocked = [b for b in blocked][:40]
        return out


def _disabled_features(pw: List[str], extra: Sequence[str]) -> List[str]:
    """Chromium honours only the last ``--disable-features``: Playwright's own list plus the harness's (background
    requests a page did not cause), as the browser executor launches it."""
    feats = list(dict.fromkeys(list(pw) + list(extra) + ["OptimizationHints", "NetworkTimeServiceQuerying",
                                                         "PreconnectToSearch", "MediaRouter"]))
    return ["--disable-features=" + ",".join(feats)] if pw else []


def _without_evasion_flags(crawler: Any) -> None:
    """crawl4ai launches Chromium with ``--disable-blink-features=AutomationControlled`` (hides
    ``navigator.webdriver``); CAM does not evade bot detection, so the flag is removed from the launch arguments."""
    bm = getattr(getattr(crawler, "crawler_strategy", None), "browser_manager", None)
    build = getattr(bm, "_build_browser_args", None)
    if not callable(build):
        return

    def honest() -> Dict[str, Any]:
        args = build()
        args["args"] = [a for a in args.get("args", []) if a not in _EVASION_FLAGS]
        return args
    bm._build_browser_args = honest          # noqa: SLF001 — instance-level: this crawler only


def render_decider(check: Callable[[str, str, str], Tuple[bool, str]]) -> Decide:
    """A :data:`Decide` for one render: public addresses and read methods only; each new origin is put to ``check``
    (``(method, url, origin) -> (allowed, reason)``) once."""
    lock = threading.Lock()
    allowed: Dict[str, bool] = {}

    def decide(method: str, url: str, tunnel: str, peer_ips: List[str]) -> Tuple[bool, str]:
        if method not in READ_METHODS + ("CONNECT",):
            return False, f"{method} requests are not issued while rendering (read requests only)"
        try:
            u = urlsplit(url)
            host = (u.hostname or "").lower()
            port = u.port or (443 if u.scheme == "https" else 80)
        except ValueError:
            return False, "unusable URL"
        why = host_reason(host)
        if why:
            return False, f"{host} is an address or name of this machine or its networks ({why})"
        for ip in peer_ips:
            r = address_reason(ip)
            if r:
                return False, f"{host} resolves to {ip} ({r})"
        origin = f"{u.scheme}://{host}:{port}"
        with lock:
            if allowed.get(origin):
                return True, ""
        ok, reason = check(method, url, origin)
        if ok:
            with lock:
                allowed[origin] = True
        return ok, reason
    return decide
