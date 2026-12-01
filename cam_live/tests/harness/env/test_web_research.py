"""The web research executor (harness/web): web.search over a mocked SearXNG, web.fetch / web.fetch_many over a
substituted network, the local-address guard, paging through stored documents, rendering through a substituted
renderer. CPU only, no network."""
import threading
import time

import httpx
import pytest

from cam_live.contracts import FailureClass, Modality, Observation, ResultStatus, TaskSpec, Trust
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.http_api import ApiModality, HttpApiExecutor
from cam_live.harness.web import WebConfig, WebResearchExecutor
from cam_live.harness.web import net
from cam_live.harness.web.render import Rendered

from eb_support import Driver, GrantPolicy

SEARX = "http://127.0.0.1:18888"
PAGE = """<!doctype html><html><head><title>Field notes on community building</title>
<meta name="author" content="A. Writer"></head><body><nav><a href="/">Home</a></nav>
<article><h1>Field notes on community building</h1>
<p>{body}</p>
<p>See <a href="https://example.org/guide">the guide</a> and <a href="/about#team">about us</a>.</p>
</article><footer>footer text</footer></body></html>"""
SHELL = """<!doctype html><html><head><title>App</title><script src="/a.js"></script><script src="/b.js"></script>
<script>window.x=1</script><script>window.y=2</script></head><body><div id="root"></div>
<noscript>You need to enable JavaScript to run this app.</noscript></body></html>"""
CHALLENGE = """<html><head><title>Just a moment...</title></head><body><div id="cf-chl-widget">Verify you are human</div>
<script src="/cdn-cgi/challenge-platform/h/b/orchestrate"></script></body></html>"""


def searx_reply(q):
    return {"query": q, "number_of_results": 0,
            "results": [{"title": "Low", "url": "https://low.example/", "content": "low score", "score": 0.5,
                         "engines": ["yahoo"], "category": "general"},
                        {"title": "High", "url": "https://high.example/", "content": "high score", "score": 3.0,
                         "engines": ["google cse", "yahoo"], "category": "general", "publishedDate": "2026-11-02"}],
            "answers": [], "corrections": [], "infoboxes": [], "suggestions": ["community tools list"],
            "unresponsive_engines": [["brave", "too many requests"]]}


class Searx:
    """A mocked SearXNG (httpx.MockTransport): records the queries it answered."""

    def __init__(self, status=200, down=False):
        self.calls, self.status, self.down = [], status, down

    def __call__(self, request):
        if request.url.path == "/healthz":
            return httpx.Response(200, text="OK")
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        self.calls.append(dict(request.url.params))
        if self.status != 200:
            return httpx.Response(self.status, text="error")
        return httpx.Response(200, json=searx_reply(request.url.params.get("q")))


class Net:
    """Substitute for net.fetch: pages by URL, every hop put to ``check`` exactly as the real one does."""

    def __init__(self, pages, delay=0.0):
        self.pages, self.delay, self.calls = pages, delay, []
        self.lock = threading.Lock()

    def __call__(self, url, *, check, **kw):
        cur, hops = url, []
        for hop in range(6):
            net.check_url(cur)                                     # the real address guard
            check(cur, hop, ["93.184.216.34"])
            with self.lock:
                self.calls.append(cur)
            p = self.pages.get(cur)
            if p is None:
                raise net.FetchFailed(f"the name {cur} does not resolve", kind="dns", url=cur)
            if p[0] in (301, 302):
                hops.append(cur)
                cur = p[1]
                continue
            time.sleep(self.delay)
            status, ctype, body = p
            return net.Fetched(url=url, final_url=cur, status=status, headers={"content-type": ctype}, body=body,
                               truncated=False, redirects=hops, peer_ip="93.184.216.34", elapsed_s=self.delay)
        raise net.FetchFailed("too many redirects", kind="redirects", url=cur)


class FakeRenderer:
    """Substitute for the crawl4ai renderer: asks the decider about the page's connections like the guard does."""

    def __init__(self, html):
        self.html, self.asked = html, []

    def render(self, urls, decide, *, timeout_s=30.0):
        out = {}
        for u in urls:
            for method, url, peers in (("CONNECT", "https://cdn.example:443/", ["93.184.216.35"]),
                                       ("CONNECT", "https://intranet.local:443/", []),
                                       ("CONNECT", "https://rebind.example:443/", ["10.0.0.7"]),
                                       ("POST", "http://tracker.example/collect", ["93.184.216.36"])):
                self.asked.append((method, url, decide(method, url, "", peers)))
            out[u] = Rendered(url=u, final_url=u, status=200, html=self.html)
        return out


def big_body(n=60):
    return " ".join(f"Sentence {i} about how communities grow through useful shared work." for i in range(n))


@pytest.fixture
def web(tmp_path):
    def make(pages=None, searx=None, renderer=None, policy=None, **cfg):
        searx = searx or Searx()
        pol = policy or GrantPolicy()
        run = str(tmp_path / f"run{len(made)}")
        env = ComputerEnvironment(run, pol)
        fetcher = Net(pages or {})
        ex = WebResearchExecutor(run, clock=env.clock,
                                 config=WebConfig(searxng_url=SEARX, **cfg),
                                 transport=httpx.MockTransport(searx), renderer=renderer, fetcher=fetcher,
                                 resolver=lambda host, port, **_: ["93.184.216.34"])
        env.register(ApiModality([HttpApiExecutor(), ex]))
        d = Driver(env, pol, TaskSpec("obj_web", "web research tools", mode="staging"))
        d.searx, d.net, d.ex = searx, fetcher, ex
        return d
    made = []
    yield lambda *a, **k: made.append(make(*a, **k)) or made[-1]
    for d in made:
        d.env.close()


def test_tools_are_read_only_api_tools(web):
    d = web()
    tools = {t.name: t for t in d.env.discover_tools() if t.name.startswith("web.")}
    assert sorted(tools) == ["web.fetch", "web.fetch_many", "web.search"]
    for t in tools.values():
        assert t.modality == Modality.API and t.side_effects == "external_read" and t.available
        assert t.arg_schema["additionalProperties"] is False
    assert tools["web.fetch_many"].arg_schema["properties"]["urls"]["maxItems"] == 8
    bad = [("web.fetch", {"url": "file:///etc/passwd"}), ("web.fetch", {"url": "https://a.example/", "doc": "webdoc:" + "0" * 32}),
           ("web.fetch", {}), ("web.search", {"query": ""}), ("web.search", {"query": "x", "categories": ["porn"]}),
           ("web.fetch_many", {"urls": [f"https://e.example/{i}" for i in range(9)]}),
           ("web.fetch", {"url": "https://user:pw@a.example/"})]
    for op, args in bad:
        r = d.do(op, **args)
        assert r.status == ResultStatus.FAILED and r.failure_class == FailureClass.INVALID_ARGUMENTS, (op, args)


def test_search_returns_ranked_results_as_an_untrusted_observation(web):
    d = web()
    r = d.ok("web.search", query="community tools", categories=["general", "it"], time_range="month", max_results=5)
    (o,) = r.observations
    assert o.kind == "search_results" and o.provenance.trust == Trust.UNTRUSTED and o.provenance.source == "web.search"
    assert [x["url"] for x in o.data["results"]] == ["https://high.example/", "https://low.example/"]   # by score
    assert o.data["results"][0]["engines"] == ["google cse", "yahoo"] and o.data["results"][0]["published"]
    assert o.data["unresponsive_engines"] == [["brave", "too many requests"]]
    assert "1. High" in o.text and "brave (too many requests)" in o.text
    assert {q.name: q.value for q in o.quantities}["web.search.results"] == 2
    (call,) = d.searx.calls
    assert call["q"] == "community tools" and call["format"] == "json" and call["categories"] == "general,it"
    assert call["time_range"] == "month"
    (p,) = [p for p in d.policy.primitives if p[0] == "web.search"]
    assert p[1]["url"].startswith(SEARX + "/search?") and p[1]["method"] == "GET"
    # the memo (Hermes's search cache): the same query again is answered without a new request
    again = d.ok("web.search", query="Community  TOOLS", categories=["general", "it"], time_range="month",
                 max_results=5).observations[0]
    assert again.data["cached"] is True and len(d.searx.calls) == 1


def test_search_refused_or_failing_is_an_observation_too(web):
    d = web(policy=GrantPolicy(deny_urls=["/search?"]))
    r = d.do("web.search", query="anything")
    assert r.status == ResultStatus.DENIED and d.searx.calls == []
    assert r.observations and r.observations[-1].kind == "error"
    down = web(searx=Searx(down=True))
    r = down.do("web.search", query="anything")
    assert r.status == ResultStatus.FAILED and r.failure_class == FailureClass.TRANSIENT_NETWORK
    assert "Could not reach SearXNG" in r.failure_detail and r.observations[-1].kind == "error"
    err = web(searx=Searx(status=500))
    r = err.do("web.search", query="anything")
    assert r.status == ResultStatus.FAILED and "HTTP 500" in r.failure_detail


def test_fetch_extracts_main_text_links_and_metadata_and_pages_by_offset(web):
    url = "https://blog.example/notes"
    d = web(pages={"http://blog.example/notes": (301, url),
                   url: (200, "text/html; charset=utf-8", PAGE.format(body=big_body()).encode())})
    r = d.ok("web.fetch", url="http://blog.example/notes", max_chars=600)
    (o,) = r.observations
    assert o.kind == "document" and o.provenance.trust == Trust.UNTRUSTED and o.provenance.uri == url
    assert o.data["title"] == "Field notes on community building" and o.data["extractor"] == "trafilatura"
    assert o.data["redirects"] == ["http://blog.example/notes"] and o.data["final_url"] == url
    assert "Sentence 0 about" in o.text and "footer text" not in o.text            # boilerplate dropped
    assert {"url": "https://example.org/guide", "text": "the guide"} in o.data["links"]
    assert any(x["url"] == "https://blog.example/about" for x in o.data["links"])   # absolute, fragment dropped
    assert o.data["total_chars"] > 600 and o.data["next_offset"] and o.data["doc"].startswith("webdoc:")
    assert [p[1]["url"] for p in d.policy.primitives if p[0] == "web.fetch"] == ["http://blog.example/notes", url]
    # the next page from the stored document: no new request, no new primitive
    n = len(d.policy.primitives)
    p2 = d.ok("web.fetch", doc=o.data["doc"], offset=o.data["next_offset"], max_chars=600).observations[0]
    assert p2.data["offset"] == o.data["next_offset"] and p2.data["doc"] == o.data["doc"]
    assert len(d.policy.primitives) == n and len(d.net.calls) == 2
    # the same URL again within the TTL is the stored copy
    again = d.ok("web.fetch", url="http://blog.example/notes", offset=600).observations[0]
    assert again.data["cached"] is True and len(d.net.calls) == 2


def test_fetch_failures_are_classified_observations(web):
    d = web(pages={"https://gone.example/x": (404, "text/html", b"<html><title>Not found</title>Nothing here</html>"),
                   "https://cf.example/": (403, "text/html", CHALLENGE.encode()),
                   "https://img.example/a.png": (200, "image/png", b"\x89PNG\r\n\x1a\n" + b"\0" * 64)})
    r = d.do("web.fetch", url="https://gone.example/x")
    assert r.status == ResultStatus.FAILED and r.failure_class == FailureClass.WRONG_SITE_ASSUMPTION
    (o,) = r.observations
    assert o.kind == "error" and o.data["url"] == "https://gone.example/x" and o.data["status"] == 404
    assert "HTTP 404 from origin" in o.text and "Nothing here" in o.data["error_page_text"]
    r = d.do("web.fetch", url="https://cf.example/")
    assert r.failure_class == FailureClass.PLATFORM_RESTRICTION and "bot challenge" in r.failure_detail
    assert "not solved" in r.failure_detail
    r = d.do("web.fetch", url="https://img.example/a.png")
    assert r.status == ResultStatus.FAILED and "PNG" in r.failure_detail
    r = d.do("web.fetch", url="https://nxdomain.example/")
    assert r.status == ResultStatus.FAILED and "does not resolve" in r.failure_detail


def test_no_local_address_is_ever_fetched(web):
    d = web()
    for url in ("http://127.0.0.1:8888/search?q=x", "http://localhost:11111/", "http://[::1]/", "http://10.2.3.4/",
                "http://169.254.169.254/latest/meta-data/", "http://metadata.google.internal/", "http://intranet/",
                "http://192.168.1.1/admin", "http://[::ffff:127.0.0.1]/"):
        r = d.do("web.fetch", url=url)
        assert r.status == ResultStatus.FAILED and r.failure_class == FailureClass.MISSING_PERMISSION, url
        assert "public addresses only" in r.failure_detail and r.observations[0].data["url"] == url
    assert d.net.calls == [] and [p for p in d.policy.primitives if p[0] == "web.fetch"] == []
    with pytest.raises(net.Blocked):                       # a public name resolving privately is refused as well
        net.resolve("127.0.0.1", 80)
    assert net.address_reason("93.184.216.34") == "" and net.address_reason("100.64.0.1")
    with pytest.raises(net.Blocked):                       # the real fetcher: refused before any check or request
        net.fetch("http://127.0.0.1:9/", check=lambda *a: pytest.fail("checked a local address"))


def test_policy_refusal_of_a_page_or_a_redirect_hop(web):
    d = web(pages={"https://a.example/": (302, "https://blocked.example/"),
                   "https://blocked.example/": (200, "text/html", b"<html>secret</html>")},
            policy=GrantPolicy(deny_urls=["blocked.example"]))
    r = d.do("web.fetch", url="https://a.example/")
    assert r.status == ResultStatus.DENIED and "blocked.example" in r.failure_detail
    assert d.net.calls == ["https://a.example/"]            # the refused hop was never requested


def test_fetch_many_runs_in_parallel_with_one_observation_per_url(web):
    pages = {f"https://site{i}.example/": (200, "text/html", PAGE.format(body=big_body(10 + i)).encode())
             for i in range(4)}
    pages["https://down.example/"] = (503, "text/html", b"<html>maintenance</html>")
    d = web(pages=pages)
    d.net.delay = 0.4
    urls = list(pages)
    t0 = time.time()
    r = d.ok("web.fetch_many", urls=urls, max_chars=400)
    assert time.time() - t0 < 1.6                           # 5 pages x 0.4 s, four at a time
    summary, *per_url = r.observations
    assert summary.kind == "tool_result" and summary.data["failed"] == ["https://down.example/"]
    assert [o.data["url"] for o in per_url] == urls
    assert [o.kind for o in per_url] == ["document"] * 4 + ["error"]
    assert all(isinstance(o, Observation) and o.provenance.trust == Trust.UNTRUSTED for o in r.observations)
    assert all(o.data["returned_chars"] <= 400 for o in per_url[:4])
    assert sorted(r.artifacts) == ["doc:0", "doc:1", "doc:2", "doc:3"]
    assert sorted(p[1]["url"] for p in d.policy.primitives if p[0] == "web.fetch") == sorted(urls)
    # every page failing: the action fails, every failure still an observation
    bad = d.do("web.fetch_many", urls=["https://down.example/", "https://nowhere.example/"])
    assert bad.status == ResultStatus.FAILED and [o.kind for o in bad.observations[1:]] == ["error", "error"]


def test_javascript_pages_are_rendered_behind_the_guard(web):
    rendered = PAGE.format(body=big_body(20)).replace("Field notes", "Rendered notes")
    fake = FakeRenderer(rendered)
    d = web(pages={"https://app.example/": (200, "text/html", SHELL.encode())}, renderer=fake)
    o = d.ok("web.fetch", url="https://app.example/").observations[0]
    assert o.data["render"] == "js" and "Rendered notes" in o.data["title"] and "Sentence 3 about" in o.text
    verdicts = {(m, u): ok for m, u, (ok, _why) in fake.asked}
    assert verdicts == {("CONNECT", "https://cdn.example:443/"): True,
                        ("CONNECT", "https://intranet.local:443/"): False,
                        ("CONNECT", "https://rebind.example:443/"): False,
                        ("POST", "http://tracker.example/collect"): False}
    req = [p for p in d.policy.primitives if p[0] == "web.request"]
    assert [p[1]["url"] for p in req] == ["https://cdn.example:443/"]          # only the public read was put to it
    # static only: no render; js only: no static request
    s = d.ok("web.fetch", url="https://app.example/", render="static", refresh=True).observations[0]
    assert s.data["render"] == "static"
    n = len(d.net.calls)
    j = d.ok("web.fetch", url="https://app.example/", render="js", refresh=True).observations[0]
    assert j.data["render"] == "js" and len(d.net.calls) == n


def test_registered_by_the_api_factory(tmp_path):
    from cam_live.harness.factories import api
    ex = api(str(tmp_path))
    try:
        names = [t.name for t in ex.tools()]
        assert {"web.search", "web.fetch", "web.fetch_many", "http.get"} <= set(names)
        assert ex.validate(type("A", (), {"operation": "web.fetch", "arguments": {"url": "https://a.example/"}})()) == []
        assert "WebResearchExecutor" in ex.capabilities()
    finally:
        ex.close()
