"""cam_live.harness.web.executor — keyless internet research tools for CAM: ``web.search``, ``web.fetch``,
``web.fetch_many`` (modality ``api``; read-only).

* ``web.search`` asks the operator's private SearXNG instance (``WebConfig.searxng_url``, default
  ``http://127.0.0.1:8888``; SearXNG's own engine adapters query the public engines). The request goes through the
  SearXNG provider vendored from Hermes Agent (``vendor/hermes_searxng.py``) and its search memo. The executor only
  ever connects to that configured endpoint; the policy sees each search as an external read of that registered
  local service (``destinations.local_services``).
* ``web.fetch`` / ``web.fetch_many`` retrieve public pages: static HTTP first (:mod:`.net`: public addresses only,
  every hop authorized, DNS pinned), main text by trafilatura (:mod:`.extract`), and a JavaScript render by crawl4ai
  in CAM's Chromium behind the network guard when the page needs it or ``render: "js"`` asks for it
  (:mod:`.render`). Each URL is checked by ``ExecContext.check`` as its destination; no address of this machine or
  its networks is ever fetched, whatever the policy says.
* Every result and every failure is an ``Observation`` (``Trust.UNTRUSTED``): the source URL, title, a bounded slice
  of the extracted text, links, metadata, retrieval time and size, or the failure with its exact reason. The whole
  document is kept in the run's store (``<run>/web``, reference ``webdoc:<id>``) and paged with ``offset``.
* No API key, paid or metered service, or public SearXNG instance is used. Bot challenges / CAPTCHAs are reported
  as such (``PLATFORM_RESTRICTION``) and never solved or worked around.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import socket
import threading
import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlsplit

import httpx

from ...contracts import (ActionResult, ActionSpec, AuthVerdict, Clock, Cost, ExecContext, FailureClass, Level,
                          Modality, Observation, OutcomeKind, PrimitiveOp, Provenance, Quantity, ResultStatus,
                          ToolDescriptor, Trust, WallClock, new_id)
from ..failures import FailureEvidence, FailureReport, authorization_result, classify, failed_result, \
    failure_observation
from ..http_api import schema_errors
from . import extract as X
from .net import Blocked, FetchFailed, check_url, fetch as net_fetch, resolve
from .render import Renderer, crawl4ai_available, render_decider
from .store import DOC_PREFIX, DocStore, page
from .vendor.hermes_cache import SearchMemo, bucket_limit, slice_search_response
from .vendor.hermes_searxng import SearXNGWebSearchProvider

ENV_SEARXNG_URL = "CAM_LIVE_SEARXNG_URL"
DEFAULT_SEARXNG_URL = "http://127.0.0.1:8888"
USER_AGENT = "Mozilla/5.0 (compatible; CAM-Live-research/1.0; automated research agent; +no-reply)"
CATEGORIES = ["general", "news", "it", "science", "images", "videos", "files", "social media", "map", "music"]
TIME_RANGES = ["day", "week", "month", "year"]
RENDER = ["auto", "static", "js"]
OPS = ("web.search", "web.fetch", "web.fetch_many")


@dataclass
class WebConfig:
    searxng_url: str = ""                    # "" = $CAM_LIVE_SEARXNG_URL, else DEFAULT_SEARXNG_URL
    search_timeout_s: float = 15.0
    fetch_timeout_s: float = 20.0
    render_timeout_s: float = 30.0
    max_fetch_bytes: int = 5_000_000
    max_redirects: int = 5
    default_max_chars: int = 6000
    max_chars: int = 20000
    many_max_urls: int = 8
    many_default_max_chars: int = 3000
    many_max_chars: int = 8000
    parallel: int = 4
    cache_ttl_s: float = 1200.0              # Hermes's default: 20 minutes (search memo and stored documents)
    max_links: int = 40
    render_enabled: bool = True
    user_agent: str = USER_AGENT

    def endpoint(self) -> str:
        return (self.searxng_url or os.environ.get(ENV_SEARXNG_URL, "") or DEFAULT_SEARXNG_URL).rstrip("/")


def _tool(name: str, desc: str, props: Dict[str, Any], required: Tuple[str, ...], seconds: float) -> ToolDescriptor:
    return ToolDescriptor(name=name, modality=Modality.API, description=desc, level=Level.PRIMITIVE,
                          auth_scope="web.read", side_effects="external_read",
                          arg_schema={"type": "object", "properties": props, "required": list(required),
                                      "additionalProperties": False},
                          est_cost=Cost(seconds=seconds, primitive_ops=1))


_URL = {"type": "string", "minLength": 8, "maxLength": 4096}
_RENDER = {"type": "string", "enum": RENDER,
           "description": "auto (default): static first, JavaScript render when the page needs it; static; js"}


def tool_descriptors(cfg: WebConfig) -> List[ToolDescriptor]:
    return [
        _tool("web.search",
              "Search the web (private metasearch over public engines; no API keys). Returns ranked results: title, "
              "URL, snippet, answering engines. Read a result with web.fetch. Filters: categories (general, news, it, "
              "science, ...), engines, time_range, page.",
              {"query": {"type": "string", "minLength": 1, "maxLength": 400,
                         "description": "search words; site:example.com and \"exact phrase\" work where an engine "
                                        "supports them"},
               "categories": {"type": "array", "items": {"type": "string", "enum": CATEGORIES}, "minItems": 1,
                              "maxItems": 4},
               "engines": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 40,
                                                      "pattern": r"^[A-Za-z0-9 ._\-]+$"},
                           "minItems": 1, "maxItems": 8,
                           "description": "SearXNG engine names, e.g. github, arxiv, stackoverflow, hackernews"},
               "time_range": {"type": "string", "enum": TIME_RANGES},
               "language": {"type": "string", "pattern": r"^(all|auto|[a-z]{2}(-[A-Z]{2})?)$"},
               "page": {"type": "integer", "minimum": 1, "maximum": 10},
               "max_results": {"type": "integer", "minimum": 1, "maximum": 20}},
              ("query",), 3.0),
        _tool("web.fetch",
              "Read one web page, PDF or text document by URL: extracted main text, title, links, metadata. Long "
              "documents are stored whole: continue with offset (or doc + offset, no new request). JavaScript pages "
              "are rendered when needed.",
              {"url": _URL,
               "doc": {"type": "string", "pattern": r"^webdoc:[0-9a-f]{32}$",
                       "description": "a stored document from an earlier web.fetch, paged without a new request"},
               "offset": {"type": "integer", "minimum": 0, "description": "character offset into the document"},
               "max_chars": {"type": "integer", "minimum": 200, "maximum": cfg.max_chars},
               "render": _RENDER,
               "refresh": {"type": "boolean", "description": "fetch again even if a fresh stored copy exists"},
               "links": {"type": "boolean", "description": "include the page's links (default: on the first page)"}},
              (), 4.0),
        _tool("web.fetch_many",
              f"Read up to {cfg.many_max_urls} web pages in parallel: one document observation per URL (main text, "
              f"title, links) or the exact reason it failed. Each page is stored whole for paging with web.fetch "
              f"(doc + offset).",
              {"urls": {"type": "array", "items": _URL, "minItems": 1, "maxItems": cfg.many_max_urls},
               "max_chars": {"type": "integer", "minimum": 200, "maximum": cfg.many_max_chars,
                             "description": "characters of text per page"},
               "render": _RENDER},
              ("urls",), 8.0),
    ]


class _Refused(Exception):
    def __init__(self, decision: Any):
        super().__init__("; ".join(getattr(decision, "reasons", []) or []) or "refused")
        self.decision = decision


@dataclass
class _Outcome:
    """What retrieving one URL produced."""
    url: str
    doc: Optional[Dict[str, Any]] = None
    doc_ref: str = ""
    cached: bool = False
    report: Optional[FailureReport] = None
    decision: Any = None                      # a refusal by the authorization layer
    error_body: str = ""                      # an error page's own text (it can explain the refusal)
    status: int = 0
    elapsed_s: float = 0.0
    notes: List[str] = field(default_factory=list)
    pending_render: bool = False              # checked and waiting for a shared JavaScript render (fetch_many)
    needs_js: bool = False                    # the static page looks like a JavaScript application shell


class WebResearchExecutor:
    """``ModalityExecutor`` member of the ``api`` modality (see ``http_api.ApiModality``)."""

    modality = Modality.API

    def __init__(self, run_dir: str, *, clock: Optional[Clock] = None, config: Optional[WebConfig] = None,
                 transport: Optional[httpx.BaseTransport] = None, renderer: Any = None, fetcher: Any = None,
                 resolver: Any = None):
        self.cfg = config or WebConfig()
        self.clock = clock or WallClock()
        self.root = os.path.join(os.path.abspath(run_dir or "."), "web")
        self.store = DocStore(self.root)
        self.provider = SearXNGWebSearchProvider(self.cfg.endpoint(), timeout_s=self.cfg.search_timeout_s)
        self.memo = SearchMemo(now=_time.monotonic, ttl_s=self.cfg.cache_ttl_s)
        self._search_client = httpx.Client(transport=transport, follow_redirects=False, trust_env=False,
                                           headers={"User-Agent": self.cfg.user_agent})
        self._renderer = renderer
        self._fetch = fetcher or net_fetch                 # tests substitute the network
        self._resolve = resolver or resolve
        self._health: Tuple[float, bool, str] = (0.0, True, "")
        self._lock = threading.Lock()

    # ---- ModalityExecutor ------------------------------------------------------------------------------------
    def tools(self) -> List[ToolDescriptor]:
        out = tool_descriptors(self.cfg)
        ok, why = self._search_health()
        if not ok:
            out[0].available, out[0].unavailable_reason = False, why
        if not X.trafilatura_available():
            for t in out[1:]:
                t.description += " (trafilatura is not installed: the visible body text is used)"
        return out

    def capabilities(self) -> Dict[str, Any]:
        r_ok, r_why = crawl4ai_available() if self.cfg.render_enabled else (False, "disabled")
        return {"search_endpoint": self.cfg.endpoint(), "search_available": self._search_health()[0],
                "extractor": "trafilatura" if X.trafilatura_available() else "body_text",
                "js_render": "crawl4ai" if r_ok else f"unavailable: {r_why}", "store": self.root}

    def validate(self, action: ActionSpec) -> List[str]:
        if action.operation not in OPS:
            return [f"unknown operation {action.operation!r} for the web executor"]
        schema = next(t.arg_schema for t in tool_descriptors(self.cfg) if t.name == action.operation)
        a = action.arguments if isinstance(action.arguments, dict) else {}
        errs = schema_errors(schema, a)
        if errs:
            return errs
        if action.operation == "web.search" and not str(a.get("query", "")).strip():
            errs.append("arguments.query: empty")
        if action.operation == "web.fetch":
            if bool(a.get("url")) == bool(a.get("doc")):
                errs.append("arguments: give exactly one of 'url' (fetch) or 'doc' (page a stored document)")
            if a.get("url"):
                errs += self._url_errors("arguments.url", a["url"])
        if action.operation == "web.fetch_many":
            for i, u in enumerate(a.get("urls") or []):
                errs += self._url_errors(f"arguments.urls[{i}]", u)
        return errs

    @staticmethod
    def _url_errors(path: str, url: str) -> List[str]:
        try:
            u = urlsplit(url)
        except ValueError as e:
            return [f"{path}: unusable URL ({e})"]
        if u.scheme not in ("http", "https"):
            return [f"{path}: scheme {u.scheme!r} is not fetched (http and https only)"]
        if not u.hostname:
            return [f"{path}: no host"]
        if u.username or u.password:
            return [f"{path}: credentials must not be embedded in the URL"]
        return []

    def close(self) -> None:
        self._search_client.close()

    def execute(self, action: ActionSpec, ctx: ExecContext) -> ActionResult:
        started = ctx.clock.now()
        errs = self.validate(action)
        if errs:
            return failed_result(action, classify(FailureEvidence(arg_errors=errs, modality=Modality.API)),
                                 ctx.clock, started)
        if action.operation == "web.search":
            return self._search(action, ctx, started)
        if action.operation == "web.fetch":
            return self._fetch_one(action, ctx, started)
        return self._fetch_many(action, ctx, started)

    # ---- shared ----------------------------------------------------------------------------------------------
    def _search_health(self) -> Tuple[bool, str]:
        now = _time.monotonic()
        with self._lock:
            ts, ok, why = self._health
            if now - ts < 60.0 and ts > 0:
                return ok, why
        ep = self.cfg.endpoint()
        if not ep:
            res = (False, "no search endpoint configured (WebConfig.searxng_url / $CAM_LIVE_SEARXNG_URL)")
        else:
            try:
                r = self._search_client.get(ep + "/healthz", timeout=2.0)
                res = (True, "") if r.status_code < 400 else (False, f"the search service at {ep} answered HTTP "
                                                                     f"{r.status_code} to its health check")
            except httpx.HTTPError as e:
                res = (False, f"the search service at {ep} is not reachable ({type(e).__name__}); it runs as the "
                              f"supervisor service 'searxng'")
        with self._lock:
            self._health = (now, res[0], res[1])
        return res

    @staticmethod
    def _op(name: str, ctx: ExecContext, url: str, **extra: Any) -> PrimitiveOp:
        return PrimitiveOp(op=name, modality=Modality.API, started=ctx.clock.now(),
                           arguments={"url": url, "method": "GET", **extra})

    def _obs(self, action: ActionSpec, ctx: ExecContext, kind: str, text: str, *, source: str, uri: str,
             sha: str = "", quantities: Optional[List[Quantity]] = None, data: Optional[Dict[str, Any]] = None,
             refs: Optional[Dict[str, str]] = None) -> Observation:
        now = ctx.clock.now()
        return Observation(obs_id=new_id("obs"), ts=now, kind=kind, text=text, quantities=list(quantities or []),
                           refs=dict(refs or {}),
                           provenance=Provenance(source=source, uri=uri, retrieved_at=now, trust=Trust.UNTRUSTED,
                                                 content_sha256=sha or hashlib.sha256(text.encode()).hexdigest()),
                           parent_action_id=action.action_id, data=dict(data or {}))

    # ---- web.search ------------------------------------------------------------------------------------------
    def _search(self, action: ActionSpec, ctx: ExecContext, started: float) -> ActionResult:
        a = action.arguments
        query = str(a["query"]).strip()
        limit = int(a.get("max_results", 8))
        params = {"categories": a.get("categories"), "engines": a.get("engines"), "time_range": a.get("time_range"),
                  "language": a.get("language"), "pageno": int(a.get("page", 1))}
        pkey = json.dumps({k: v for k, v in params.items() if v not in (None, [], "")}, sort_keys=True)
        ops: List[PrimitiveOp] = []
        ep = self.cfg.endpoint()
        t0 = _time.perf_counter()

        def get(url: str, params: Dict[str, Any], headers: Dict[str, str], timeout: float) -> httpx.Response:
            full = f"{url}?{urlencode(params, doseq=True)}"
            op = self._op("web.search", ctx, full, query=query[:400], service="searxng")
            ops.append(op)
            dec = ctx.check(op, action)
            if getattr(dec, "verdict", AuthVerdict.DENY) != AuthVerdict.ALLOW:
                op.status, op.ended = ResultStatus.DENIED, ctx.clock.now()
                raise _Refused(dec)
            try:
                return self._search_client.get(url, params=params, headers=headers, timeout=timeout)
            finally:
                op.ended = ctx.clock.now()

        cached = True
        try:
            resp = self.memo.lookup(self.provider.name, query, limit, pkey)
            if resp is None:
                with self.memo.flight_lock(self.provider.name, query, limit, pkey):
                    resp = self.memo.lookup(self.provider.name, query, limit, pkey)
                    if resp is None:
                        cached = False
                        resp = self.provider.search(query, min(bucket_limit(limit), 20), params=params, get=get)
                        self.memo.store(self.provider.name, query, limit, resp, pkey)
            resp = slice_search_response(resp, limit)
        except _Refused as r:
            return authorization_result(action, r.decision, ctx.clock, started, ops=ops)
        elapsed = _time.perf_counter() - t0
        if not resp.get("success"):
            err = str(resp.get("error", "search failed"))
            for op in ops:
                op.status, op.failure_class = ResultStatus.FAILED, FailureClass.TRANSIENT_NETWORK
            rep = classify(FailureEvidence(exception=ConnectionError(err) if "reach" in err else None,
                                           http_status=_status_in(err), modality=Modality.API,
                                           detail=f"web.search via {ep}: {err}"))
            return failed_result(action, rep, ctx.clock, started, ops=ops)
        data = resp.get("data", {})
        rows, extra, meta = data.get("web", []), data.get("extra", []), data.get("meta", {})
        results = []
        for i, r in enumerate(rows):
            x = extra[i] if i < len(extra) else {}
            results.append({"position": r.get("position", i + 1), "title": r.get("title", "")[:300],
                            "url": r.get("url", "")[:2048], "snippet": r.get("description", "")[:600],
                            "engines": x.get("engines", []), "published": x.get("publishedDate", ""),
                            "category": x.get("category", "")})
        unresp = meta.get("unresponsive_engines", [])
        lines = [f'web.search "{query}"' + (f" (page {params['pageno']})" if params["pageno"] > 1 else "")
                 + f": {len(results)} result(s) of {meta.get('number_of_results', len(results))} from the metasearch"
                 + (" [cached]" if cached else "")]
        for r in results:
            tail = ", ".join(r["engines"][:4]) + (f"; {r['published'][:10]}" if r["published"] else "")
            lines.append(f"{r['position']}. {r['title']}\n   {r['url']}\n   {r['snippet'][:300]}"
                         + (f"\n   [{tail}]" if tail else ""))
        if meta.get("answers"):
            lines.append("Answers: " + " | ".join(meta["answers"])[:600])
        if meta.get("suggestions"):
            lines.append("Suggestions: " + "; ".join(meta["suggestions"][:8]))
        if meta.get("corrections"):
            lines.append("Corrections: " + "; ".join(meta["corrections"][:5]))
        if unresp:
            lines.append("Engines that did not answer: "
                         + "; ".join(f"{p[0]} ({p[1] if len(p) > 1 else '?'})" for p in unresp[:12]))
        if not results:
            lines.append("No results." + (" Every engine asked failed to answer." if unresp else ""))
        text = "\n".join(lines)
        q = [Quantity("web.search.results", float(len(results)), kind=OutcomeKind.COUNT),
             Quantity("web.search.elapsed_s", float(elapsed), unit="s"),
             Quantity("web.search.unresponsive_engines", float(len(unresp)), kind=OutcomeKind.COUNT)]
        obs = self._obs(action, ctx, "search_results", text, source="web.search", uri=f"{ep}/search?"
                        + urlencode({"q": query}), quantities=q,
                        data={"query": query, "params": {k: v for k, v in params.items() if v not in (None, [], "")},
                              "provider": "searxng", "results": results, "unresponsive_engines": unresp,
                              "suggestions": meta.get("suggestions", []), "answers": meta.get("answers", []),
                              "corrections": meta.get("corrections", []),
                              "number_of_results": meta.get("number_of_results", len(results)), "cached": cached,
                              "retrieved_at": ctx.clock.now(), "elapsed_s": elapsed})
        for op in ops:
            op.obs_after = obs.obs_id
        if not results and unresp and not meta.get("number_of_results"):
            rep = classify(FailureEvidence(exception=ConnectionError("no engine answered"), modality=Modality.API,
                                           detail="web.search: no engine answered: " + "; ".join(
                                               f"{p[0]} ({p[1] if len(p) > 1 else '?'})" for p in unresp[:8])))
            return failed_result(action, rep, ctx.clock, started, ops=ops, observations=[obs])
        return ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=started, ended=ctx.clock.now(),
                            observations=[obs], ops=ops, cost=Cost(seconds=elapsed, primitive_ops=len(ops)))

    # ---- retrieval of one URL ----------------------------------------------------------------------------------
    def _retrieve(self, action: ActionSpec, ctx: ExecContext, url: str, render: str, refresh: bool,
                  ops: List[PrimitiveOp], ops_lock: threading.Lock, *, allow_render: bool = True) -> _Outcome:
        out = _Outcome(url=url)
        t0 = _time.perf_counter()
        now = ctx.clock.now()
        if not refresh:
            for mode in ([render] if render != "auto" else ["js", "static"]):      # a rendered copy is the fuller one
                d = self.store.fresh(url, mode, now, self.cfg.cache_ttl_s)
                if d is not None:
                    out.doc, out.doc_ref, out.cached = d, DOC_PREFIX + d["doc_id"], True
                    out.status = int(d.get("status", 200))
                    return out

        def check(u: str, hop: int, addrs: List[str]) -> None:
            op = self._op("web.fetch", ctx, u, hop=hop, peer_ip=addrs[0] if addrs else "",
                          via="static" if render != "js" else "render")
            with ops_lock:
                ops.append(op)
            dec = ctx.check(op, action)
            op.ended = ctx.clock.now()
            if getattr(dec, "verdict", AuthVerdict.DENY) != AuthVerdict.ALLOW:
                op.status = ResultStatus.DENIED
                raise Blocked("; ".join(getattr(dec, "reasons", []) or []) or "refused", kind="policy", url=u,
                              decision=dec)

        static: Optional[X.Extracted] = None
        fetched = None
        try:
            if render == "js":
                _s, host, port = check_url(url)
                check(url, 0, self._resolve(host, port))
                if not allow_render:
                    out.pending_render = True
                    return out
            else:
                fetched = self._fetch(url, check=check, timeout_s=self.cfg.fetch_timeout_s,
                                      max_bytes=self.cfg.max_fetch_bytes, max_redirects=self.cfg.max_redirects,
                                      headers={"User-Agent": self.cfg.user_agent,
                                               "Accept": "text/html,application/xhtml+xml,application/pdf,"
                                                         "text/plain;q=0.9,*/*;q=0.5",
                                               "Accept-Language": "en;q=0.9,*;q=0.5"},
                                      cancel=ctx.cancel, deadline=ctx.deadline, clock=ctx.clock.now)
        except Blocked as b:
            return self._blocked(out, b, ctx)
        except FetchFailed as f:
            # a name that does not exist is a wrong assumption about the site; a temporary DNS failure is transient
            exc = f.exception if f.kind != "dns" or getattr(f.exception, "errno", None) == socket.EAI_AGAIN else None
            out.report = classify(FailureEvidence(exception=exc, timed_out=f.timed_out,
                                                  target_missing=f.kind in ("dns", "redirects"),
                                                  modality=Modality.API, detail=f"{url}: {f.reason}"))
            out.elapsed_s = _time.perf_counter() - t0
            return out

        final_url, status, headers, peer = url, 200, {}, ""
        if fetched is not None:
            final_url, status, headers, peer = fetched.final_url, fetched.status, fetched.headers, fetched.peer_ip
            out.status = status
            static = X.extract(fetched.body, content_type=fetched.content_type, charset=fetched.charset,
                               url=final_url, status=status)
            if fetched.truncated:
                out.notes.append(f"the response was cut at {self.cfg.max_fetch_bytes} bytes")
            if status >= 400 or static.challenge:
                return self._http_failure(out, url, final_url, status, static, headers, t0)
            if static.kind == "binary":
                out.report = classify(FailureEvidence(target_missing=True, modality=Modality.API,
                                                      detail=f"{final_url}: {static.note}"))
                out.elapsed_s = _time.perf_counter() - t0
                return out
        chosen, mode = static, "static"
        out.needs_js = bool(static is not None and static.kind == "html"
                            and (static.needs_js or len(static.text.strip()) < 200))
        want_js = render == "js" or (render == "auto" and static is not None and static.kind == "html"
                                     and (static.needs_js or len(static.text.strip()) < 200))
        rendered = None
        if want_js and allow_render:
            rendered = self._render([final_url], action, ctx, ops, ops_lock).get(final_url)
            if rendered is not None and not rendered.error and rendered.html:
                rx = X.extract_html(rendered.html, rendered.final_url or final_url, status=rendered.status or 200)
                if len(rx.text.strip()) < 200 and len(rendered.markdown.strip()) > len(rx.text.strip()):
                    rx.text, rx.extractor = rendered.markdown.strip(), "crawl4ai_markdown"
                if rx.challenge:
                    return self._http_failure(out, url, rendered.final_url or final_url, rendered.status or 200, rx,
                                              {}, t0, rendered=True)
                if static is None or len(rx.text.strip()) > len(static.text.strip()):
                    chosen, mode = rx, "js"
                    final_url, status = rendered.final_url or final_url, rendered.status or status
                    out.status = status
                if rendered.blocked:
                    out.notes.append(f"{len(rendered.blocked)} request(s) of the page were not allowed while "
                                     f"rendering (e.g. {rendered.blocked[0]['url'][:120]}: "
                                     f"{rendered.blocked[0]['reason'][:160]})")
            elif rendered is not None:
                if static is None:
                    out.report = classify(FailureEvidence(exception=RuntimeError(rendered.error), modality=Modality.API,
                                                          timed_out="timeout" in rendered.error.lower(),
                                                          detail=f"{url}: JavaScript render failed: {rendered.error}"))
                    out.elapsed_s = _time.perf_counter() - t0
                    return out
                out.notes.append(f"JavaScript render failed ({rendered.error[:200]}); the static page is used")
        elif want_js:
            out.notes.append("the page seems to need JavaScript, which is not available here; the static page is used")
        if chosen is None:                                       # render requested, nothing rendered
            out.report = classify(FailureEvidence(modality=Modality.API, detail=f"{url}: nothing was retrieved"))
            return out
        if not chosen.text.strip():
            out.notes.append("no text could be extracted" + (f" ({chosen.note})" if chosen.note else ""))
        doc = {"url": url, "final_url": final_url, "title": chosen.title, "text": X.bounded(chosen.text),
               "links": chosen.links, "metadata": chosen.metadata, "kind": chosen.kind,
               "extractor": chosen.extractor, "status": status, "content_type": headers.get("content-type", ""),
               "fetched_at": ctx.clock.now(), "bytes": len(fetched.body) if fetched is not None else
               len(rendered.html.encode()) if rendered is not None else 0,
               "redirects": list(fetched.redirects) if fetched is not None else [], "peer_ip": peer,
               "notes": out.notes, "last_modified": headers.get("last-modified", "")}
        out.doc_ref = self.store.put(doc, requested_url=url, render=mode)
        out.doc = self.store.get(out.doc_ref) or dict(doc, doc_id=out.doc_ref[len(DOC_PREFIX):], render=mode)
        out.elapsed_s = _time.perf_counter() - t0
        return out

    def _blocked(self, out: _Outcome, b: Blocked, ctx: ExecContext) -> _Outcome:
        if b.kind == "policy":
            out.decision = b.decision
            return out
        if b.kind == "url":
            out.report = classify(FailureEvidence(arg_errors=[f"{out.url}: {b.reason}"], modality=Modality.API))
            return out
        out.report = classify(FailureEvidence(exception=PermissionError(b.reason), modality=Modality.API,
                                              detail=f"{out.url}: not fetched: {b.reason}"))
        return out

    def _http_failure(self, out: _Outcome, url: str, final_url: str, status: int, ex: X.Extracted,
                      headers: Dict[str, str], t0: float, rendered: bool = False) -> _Outcome:
        out.error_body = ex.text[:1500]
        if ex.challenge:
            detail = (f"{final_url} answered with a bot challenge ({ex.challenge}"
                      + (f", HTTP {status}" if status >= 400 else "") + "); it is not solved or worked around")
            out.report = classify(FailureEvidence(http_status=status if status >= 400 else None, platform_rule=True,
                                                  modality=Modality.API, detail=detail))
        else:
            retry = headers.get("retry-after", "")
            out.report = classify(FailureEvidence(http_status=status, limit_exceeded=status == 429,
                                                  retry_after_s=float(retry) if retry.isdigit() else None,
                                                  modality=Modality.API,
                                                  detail=f"{final_url}: HTTP {status} from origin"
                                                         + (f" ({ex.title})" if ex.title else "")))
        out.elapsed_s = _time.perf_counter() - t0
        return out

    def _render(self, urls: List[str], action: ActionSpec, ctx: ExecContext, ops: List[PrimitiveOp],
                ops_lock: threading.Lock) -> Dict[str, Any]:
        ok, why = crawl4ai_available() if self.cfg.render_enabled else (False, "JavaScript rendering is disabled")
        if not ok and self._renderer is None:
            from .render import Rendered
            return {u: Rendered(url=u, error=why) for u in urls}
        if self._renderer is None:
            self._renderer = Renderer(os.path.join(self.root, "crawl4ai"), user_agent="")
        pre = set()
        for u in urls:
            p = urlsplit(u)
            pre.add(f"{p.scheme}://{(p.hostname or '').lower()}:{p.port or (443 if p.scheme == 'https' else 80)}")

        def check(method: str, url: str, origin: str) -> Tuple[bool, str]:
            if origin in pre:                                    # the page itself: checked as web.fetch already
                return True, ""
            op = self._op("web.request", ctx, url, method=method, via="render")
            with ops_lock:
                ops.append(op)
            dec = ctx.check(op, action)
            op.ended = ctx.clock.now()
            if getattr(dec, "verdict", AuthVerdict.DENY) == AuthVerdict.ALLOW:
                return True, ""
            op.status = ResultStatus.DENIED
            return False, "; ".join(getattr(dec, "reasons", []) or []) or "refused"

        return self._renderer.render(urls, render_decider(check), timeout_s=self.cfg.render_timeout_s)

    # ---- observations of one document --------------------------------------------------------------------------
    def _doc_observation(self, action: ActionSpec, ctx: ExecContext, o: _Outcome, offset: int, max_chars: int,
                         links: bool) -> Observation:
        d = o.doc or {}
        text = d.get("text", "")
        chunk, start, nxt = page(text, offset, max_chars)
        title = d.get("title", "")
        head = (f"{title}\n{d.get('final_url') or d.get('url')}\n" if title else f"{d.get('final_url') or d.get('url')}\n")
        span = (f"[characters {start}-{start + len(chunk)} of {len(text)}"
                + (f"; continue with offset={nxt} or doc={DOC_PREFIX}{d.get('doc_id')}" if nxt is not None else "")
                + "]")
        body = head + span + "\n\n" + chunk
        if d.get("notes"):
            body += "\n\n[notes: " + "; ".join(d["notes"])[:600] + "]"
        lk = d.get("links", [])[: self.cfg.max_links] if links else []
        q = [Quantity("web.fetch.status", float(d.get("status", 0) or 0)),
             Quantity("web.fetch.total_chars", float(len(text)), kind=OutcomeKind.COUNT),
             Quantity("web.fetch.returned_chars", float(len(chunk)), kind=OutcomeKind.COUNT),
             Quantity("web.fetch.bytes", float(d.get("bytes", 0) or 0), unit="bytes", kind=OutcomeKind.COUNT),
             Quantity("web.fetch.links", float(len(d.get("links", []))), kind=OutcomeKind.COUNT),
             Quantity("web.fetch.elapsed_s", float(o.elapsed_s), unit="s")]
        data = {"url": d.get("url", o.url), "final_url": d.get("final_url", ""), "title": title,
                "status": d.get("status", 0), "content_type": d.get("content_type", ""), "kind": d.get("kind", ""),
                "extractor": d.get("extractor", ""), "render": d.get("render", ""),
                "doc": DOC_PREFIX + str(d.get("doc_id", "")), "offset": start, "returned_chars": len(chunk),
                "total_chars": len(text), "next_offset": nxt, "truncated": nxt is not None,
                "links": lk, "links_total": len(d.get("links", [])), "metadata": d.get("metadata", {}),
                "redirects": d.get("redirects", []), "fetched_at": d.get("fetched_at", 0.0),
                "retrieved_at": ctx.clock.now(), "elapsed_s": o.elapsed_s, "cached": o.cached,
                "notes": d.get("notes", []), "last_modified": d.get("last_modified", "")}
        return self._obs(action, ctx, "document", body, source="web.fetch", uri=d.get("final_url") or o.url,
                         sha=d.get("content_sha256", ""), quantities=q, data=data,
                         refs={"doc": DOC_PREFIX + str(d.get("doc_id", ""))})

    def _error_observation(self, action: ActionSpec, ctx: ExecContext, o: _Outcome) -> Observation:
        if o.decision is not None:
            res = authorization_result(action, o.decision, ctx.clock, ctx.clock.now())
            obs = res.observations[-1] if res is not None and res.observations else None
        else:
            obs = failure_observation(o.report or classify(FailureEvidence(detail="unknown failure")), action,
                                      ctx.clock, elapsed_s=o.elapsed_s, source="web.fetch")
        if obs is None:
            obs = failure_observation(classify(FailureEvidence(detail="refused")), action, ctx.clock, source="web.fetch")
        obs.provenance.uri = o.url
        obs.provenance.source = "web.fetch"
        obs.data["url"] = o.url
        if o.status:
            obs.data["status"] = o.status
        if o.error_body:
            obs.data["error_page_text"] = o.error_body
            obs.text = (obs.text + "\n[the error page says: " + o.error_body[:400].replace("\n", " ") + "]")[:1200]
        return obs

    # ---- web.fetch ---------------------------------------------------------------------------------------------
    def _fetch_one(self, action: ActionSpec, ctx: ExecContext, started: float) -> ActionResult:
        a = action.arguments
        offset = int(a.get("offset", 0))
        max_chars = int(a.get("max_chars", self.cfg.default_max_chars))
        links = bool(a.get("links", offset == 0))
        ops: List[PrimitiveOp] = []
        if a.get("doc"):
            d = self.store.get(a["doc"])
            if d is None:
                rep = classify(FailureEvidence(target_missing=True, modality=Modality.API,
                                               detail=f"no stored document {a['doc']} in this run"))
                return failed_result(action, rep, ctx.clock, started)
            o = _Outcome(url=d.get("url", ""), doc=d, doc_ref=a["doc"], cached=True, status=int(d.get("status", 0)))
        else:
            o = self._retrieve(action, ctx, a["url"], a.get("render", "auto"), bool(a.get("refresh", False)), ops,
                               threading.Lock())
        if o.doc is None:
            if o.decision is not None:
                return authorization_result(action, o.decision, ctx.clock, started, ops=ops) or \
                    failed_result(action, classify(FailureEvidence(detail="refused")), ctx.clock, started, ops=ops)
            obs = self._error_observation(action, ctx, o)
            rep = o.report or classify(FailureEvidence(detail="unknown failure"))
            for op in ops:
                if op.status == ResultStatus.OK:
                    op.failure_class = rep.failure_class
            res = failed_result(action, rep, ctx.clock, started, ops=ops)
            res.observations = [obs]                 # the failure observation, with the URL and error page
            return res
        obs = self._doc_observation(action, ctx, o, offset, max_chars, links)
        for op in ops:
            op.obs_after = obs.obs_id
        return ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=started,
                            ended=ctx.clock.now(), observations=[obs], ops=ops, artifacts={"doc": o.doc_ref},
                            cost=Cost(seconds=ctx.clock.now() - started, primitive_ops=len(ops)))

    # ---- web.fetch_many ------------------------------------------------------------------------------------------
    def _fetch_many(self, action: ActionSpec, ctx: ExecContext, started: float) -> ActionResult:
        a = action.arguments
        urls = list(dict.fromkeys(str(u) for u in a["urls"]))
        render = a.get("render", "auto")
        max_chars = int(a.get("max_chars", self.cfg.many_default_max_chars))
        ops: List[PrimitiveOp] = []
        lock = threading.Lock()
        t0 = _time.perf_counter()
        outcomes: Dict[str, _Outcome] = {}
        first_mode = "static" if render == "auto" else render
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(self.cfg.parallel, len(urls))),
                                                   thread_name_prefix="web-fetch") as pool:
            futs = {pool.submit(self._retrieve, action, ctx, u, first_mode, False, ops, lock,
                                allow_render=False): u for u in urls}
            for f in concurrent.futures.as_completed(futs):
                u = futs[f]
                try:
                    outcomes[u] = f.result()
                except Exception as e:  # noqa: BLE001 — one URL's bug is that URL's failure
                    outcomes[u] = _Outcome(url=u, report=classify(FailureEvidence(
                        exception=e, modality=Modality.API, detail=f"{u}: {type(e).__name__}: {e}")))
        # JavaScript: the pages that asked for it or look like application shells, rendered together in one browser
        need = [u for u in urls if outcomes[u].pending_render or
                (render == "auto" and outcomes[u].doc is not None and not outcomes[u].cached and outcomes[u].needs_js)]
        if need:
            finals = {u: (outcomes[u].doc or {}).get("final_url") or u for u in need}
            rendered = self._render(list(finals.values()), action, ctx, ops, lock)
            for u in need:
                r = rendered.get(finals[u])
                o = outcomes[u]
                if r is None or r.error or not r.html:
                    if o.doc is None:
                        o.report = classify(FailureEvidence(exception=RuntimeError(getattr(r, "error", "")),
                                                            modality=Modality.API,
                                                            detail=f"{u}: JavaScript render failed: "
                                                                   f"{getattr(r, 'error', 'no result')}"))
                    else:
                        o.doc.setdefault("notes", []).append("JavaScript render failed; the static page is used")
                    continue
                rx = X.extract_html(r.html, r.final_url or finals[u], status=r.status or 200)
                if len(rx.text.strip()) < 200 and len(r.markdown.strip()) > len(rx.text.strip()):
                    rx.text, rx.extractor = r.markdown.strip(), "crawl4ai_markdown"
                if rx.challenge:
                    self._http_failure(o, u, r.final_url or u, r.status or 200, rx, {}, t0, rendered=True)
                    o.doc = None
                    continue
                if o.doc is not None and len(rx.text.strip()) <= len(o.doc.get("text", "").strip()):
                    continue
                doc = {"url": u, "final_url": r.final_url or finals[u], "title": rx.title,
                       "text": X.bounded(rx.text), "links": rx.links, "metadata": rx.metadata, "kind": "html",
                       "extractor": rx.extractor, "status": r.status or 200, "content_type": "text/html",
                       "fetched_at": ctx.clock.now(), "bytes": len(r.html.encode()), "redirects": [], "peer_ip": "",
                       "notes": ([f"{len(r.blocked)} request(s) of the page were not allowed while rendering"]
                                 if r.blocked else []), "last_modified": ""}
                o.report = None
                o.doc_ref = self.store.put(doc, requested_url=u, render="js")
                o.doc = self.store.get(o.doc_ref) or dict(doc, doc_id=o.doc_ref[len(DOC_PREFIX):], render="js")
        elapsed = _time.perf_counter() - t0
        observations: List[Observation] = []
        good = [u for u in urls if outcomes[u].doc is not None]
        for u in urls:
            o = outcomes[u]
            if o.doc is not None:
                observations.append(self._doc_observation(action, ctx, o, 0, max_chars, True))
            else:
                observations.append(self._error_observation(action, ctx, o))
        summary_lines = [f"web.fetch_many: {len(good)} of {len(urls)} page(s) retrieved in {elapsed:.1f} s "
                         f"(parallel {min(self.cfg.parallel, len(urls))})"]
        for u, ob in zip(urls, observations):
            summary_lines.append(("ok    " if outcomes[u].doc is not None else "failed") + f" {u}"
                                 + ("" if outcomes[u].doc is not None else f" - {ob.text[:200]}"))
        summary = self._obs(action, ctx, "tool_result", "\n".join(summary_lines), source="web.fetch_many",
                            uri="", quantities=[Quantity("web.fetch_many.ok", float(len(good)), kind=OutcomeKind.COUNT),
                                                Quantity("web.fetch_many.failed", float(len(urls) - len(good)),
                                                         kind=OutcomeKind.COUNT),
                                                Quantity("web.fetch_many.elapsed_s", float(elapsed), unit="s")],
                            data={"urls": urls, "ok": good, "failed": [u for u in urls if u not in good],
                                  "docs": {u: outcomes[u].doc_ref for u in good}, "elapsed_s": elapsed,
                                  "parallel": min(self.cfg.parallel, len(urls))})
        observations.insert(0, summary)
        artifacts = {f"doc:{i}": outcomes[u].doc_ref for i, u in enumerate(urls) if outcomes[u].doc is not None}
        if good:
            return ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=started,
                                ended=ctx.clock.now(), observations=observations, ops=ops, artifacts=artifacts,
                                cost=Cost(seconds=elapsed, primitive_ops=len(ops)))
        first = outcomes[urls[0]]
        if all(outcomes[u].decision is not None for u in urls):
            res = authorization_result(action, first.decision, ctx.clock, started, ops=ops)
            if res is not None:
                res.observations = observations + res.observations[-1:]
                return res
        rep = first.report or classify(FailureEvidence(detail="no page could be retrieved"))
        res = failed_result(action, rep, ctx.clock, started, ops=ops)
        res.observations = observations
        return res


def _status_in(err: str) -> Optional[int]:
    import re
    m = re.search(r"HTTP (\d{3})", err or "")
    return int(m.group(1)) if m else None
