"""The web research tools against the real internet, through CAM's tool interface (``Driver`` + the computer
environment), as CAM's executor uid runs them (run with ``-m network``; the JavaScript test also needs
``-m browser``; e.g. ``sudo -u cambrowser ... pytest -m "network or browser" -s``).

Needs the private SearXNG service (supervisor program ``searxng`` on 127.0.0.1:8888) and outbound internet. Prints
what it saw, so a run doubles as a record of what the tools return from this machine."""
import os
import re
import time

import pytest

from cam_live import contracts as C
from cam_live.contracts import Observation, ResultStatus, TaskSpec, Trust
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.factories import api
from cam_live.harness.web import WebConfig

from eb_support import Driver, GrantPolicy

pytestmark = pytest.mark.network


def start(run_dir, policy=None, task=None):
    policy = policy or GrantPolicy()
    env = ComputerEnvironment(str(run_dir), policy)
    env.register(api(str(run_dir), env.clock))                     # the api modality exactly as the exec service has it
    return Driver(env, policy, task or TaskSpec("obj_web_net", "research the web", mode="staging"))


def show(tag, res):
    print(f"\n=== {tag}: {res.status} {res.failure_class} {res.failure_detail[:200]}")
    for o in res.observations:
        print(f"--- {o.kind} [{o.provenance.source}] {o.provenance.uri} trust={o.provenance.trust}")
        print("    " + o.text[:700].replace("\n", "\n    "))


def all_observations(res):
    assert res.observations and all(isinstance(o, Observation) for o in res.observations)
    assert all(o.provenance.trust == Trust.UNTRUSTED for o in res.observations)
    assert all(o.parent_action_id == res.action_id for o in res.observations)


def test_search_fetch_and_fetch_many_on_the_live_web(tmp_path):
    keys = sorted(k for k in os.environ if re.search(r"API_?KEY|_TOKEN$|^TOKEN$|SECRET|ACCESS_KEY", k.upper()))
    assert keys == [], keys                                         # (f) no key of any provider in the environment
    assert not [f for f in WebConfig.__dataclass_fields__ if "key" in f.lower() or "token" in f.lower()]
    d = start(tmp_path)
    try:
        # (a) a general query
        t0 = time.time()
        res = d.ok("web.search", query="how to grow an online community", max_results=8)
        show(f"web.search general ({time.time() - t0:.1f} s)", res)
        all_observations(res)
        (o,) = res.observations
        results = o.data["results"]
        assert o.kind == "search_results" and len(results) >= 3
        assert all(r["url"].startswith(("http://", "https://")) for r in results)
        (p,) = [p for p in d.policy.primitives if p[0] == "web.search"]
        assert p[1]["url"].startswith("http://127.0.0.1:8888/search?") and "auth" not in p[1]   # (f) keyless
        # a category query (SearXNG's own engine adapters for IT sources)
        it = d.ok("web.search", query="python html main text extraction library", categories=["it"], max_results=6)
        show("web.search categories=it", it)
        assert it.observations[0].data["results"]

        # (b) web.fetch of a URL the search returned (the first one that can be read)
        doc = None
        for r in results[:6]:
            t0 = time.time()
            f = d.do("web.fetch", url=r["url"], max_chars=1200)
            show(f"web.fetch {r['url']} ({time.time() - t0:.1f} s)", f)
            all_observations(f)
            if f.status == ResultStatus.OK and f.observations[0].data["total_chars"] > 500:
                doc = f.observations[0]
                break
        assert doc is not None, "no search result could be read"
        assert doc.kind == "document" and doc.data["doc"].startswith("webdoc:") and doc.data["title"]
        if doc.data["next_offset"]:
            nxt = d.ok("web.fetch", doc=doc.data["doc"], offset=doc.data["next_offset"], max_chars=600)
            show("web.fetch next page (stored document, no request)", nxt)
            assert nxt.observations[0].data["offset"] == doc.data["next_offset"]

        # (c) several pages in parallel
        urls = ["https://en.wikipedia.org/wiki/Online_community", "https://github.com/searxng/searxng",
                "https://arxiv.org/abs/1706.03762", "https://www.python.org/about/",
                "https://this-host-does-not-exist.invalid/"]
        t0 = time.time()
        many = d.ok("web.fetch_many", urls=urls, max_chars=500)
        elapsed = time.time() - t0
        show(f"web.fetch_many ({elapsed:.1f} s)", many)
        all_observations(many)
        summary, *per = many.observations
        assert [o.data["url"] for o in per] == urls
        assert len(summary.data["ok"]) >= 3 and "https://this-host-does-not-exist.invalid/" in summary.data["failed"]
        assert per[-1].kind == "error" and ("resolve" in per[-1].text or "DNS" in per[-1].text)

        # a local address is refused whatever the URL looks like
        loc = d.do("web.fetch", url="http://127.0.0.1:8888/search?q=x&format=json")
        show("web.fetch of the local search service", loc)
        assert loc.failure_class == C.FailureClass.MISSING_PERMISSION
    finally:
        d.env.close()


@pytest.mark.browser
def test_a_javascript_page_is_rendered_by_crawl4ai_behind_the_guard(tmp_path):
    d = start(tmp_path)
    try:
        t0 = time.time()
        res = d.ok("web.fetch", url="https://quotes.toscrape.com/js/", max_chars=800)
        show(f"web.fetch JavaScript page ({time.time() - t0:.1f} s)", res)
        all_observations(res)
        o = res.observations[0]
        assert o.data["render"] == "js" and "Einstein" in o.text            # the quotes exist only after rendering
        req = [p[1]["url"] for p in d.policy.primitives if p[0] == "web.request"]
        print("page connections put to the policy:", req)
    finally:
        d.env.close()


def test_reads_are_charged_to_the_read_rate_by_the_real_authorization_service(tmp_path):
    """The default policy in live mode with a signed record that allows reading https://* and http://*."""
    from cam_live.harness.auth import PolicyService, liveauth
    from cam_live.harness.auth.limits import ext_rate_key, read_rate_key
    clock = C.WallClock()
    svc = PolicyService(str(tmp_path / "auth"), clock=clock, fsync=False)
    t = TaskSpec(objective_id="obj-web-live", objective="research", mode="live",
                 interfaces=["api", "internal"],
                 limits=C.Limits(duration_s=3600.0, money=1.0, compute_s=1000.0, max_external_actions=10,
                                 max_decisions=100),
                 resources={"authorized_tools": ["web.*", "internal.*"],
                            "adaptive_limits": {"enabled": True, "external_actions_per_hour": 1,
                                                "read_actions_per_hour": 240}})
    priv, pub = str(tmp_path / "op.key"), str(tmp_path / "op.pub")
    liveauth.generate_operator_key(priv, pub)
    os.makedirs(svc.keys_dir, exist_ok=True)
    with open(pub, "rb") as a, open(os.path.join(svc.keys_dir, "operator.pub"), "wb") as b:
        b.write(a.read())
    now = clock.now()
    rec = {"record_id": "rec-web", "task_id": t.objective_id, "task_hash": t.content_hash(), "accounts": [],
           "owned": [], "read": ["https://*", "http://*"], "preauthorized": [], "interactive": [],
           "opted_in_recipients": [], "budgets": {"money": 1.0, "money_per_action": 1.0, "money_per_day": 1.0,
                                                  "compute_s": 1000.0, "max_external_actions": 10,
                                                  "max_decisions": 100, "duration_s": 3600.0},
           "not_before": now - 10.0, "not_after": now + 3600.0, "issued_by": "test operator", "issued_at": now}
    svc.register_live_authorization(liveauth.sign_live_authorization(rec, priv), "operator")
    d = start(tmp_path / "exec", policy=svc, task=t)
    try:
        s = d.ok("web.search", query="discord community moderation guide", max_results=3)
        f = d.ok("web.fetch", url="https://example.com/", max_chars=400)
        show("web.search under the authorization service", s)
        show("web.fetch under the authorization service", f)
        reads = svc.ledger.rate_count(read_rate_key(t.objective_id), 3600.0, clock.now())
        ext = svc.ledger.rate_count(ext_rate_key(t.objective_id), 3600.0, clock.now())
        print(f"read rate used: {reads}; consequential rate used: {ext}")
        assert reads == 2 and ext == 0
        bad = d.do("web.fetch", url="http://127.0.0.1:11111/capabilities")
        show("web.fetch of a local address under the authorization service", bad)
        assert bad.status == ResultStatus.DENIED and "address of this machine" in bad.failure_detail
    finally:
        d.env.close()
        svc.close()
