"""The web research tools (harness/web) under the default policy: web.search / web.fetch / web.fetch_many are reads,
charged to the task's read rate (limits.adaptive.read_actions_per_hour) and never to the consequential rate; the
local search service is a registered local service, other local addresses stay unreachable; the connections of a
rendered page (web.request) are checked but not counted as actions."""
from cam_live import contracts as C
from cam_live.harness.auth.limits import ext_rate_key, read_rate_key
from ea_helpers import ALLOW, DENY, act, authorize_live, live_task, prim, start

ADAPTIVE = {"enabled": True, "external_actions_per_hour": 2, "read_actions_per_hour": 6, "review_every_decisions": 12}
WEB_RECORD = {"read": ["https://*", "http://*"], "owned": ["https://owned.example/*"]}
SEARCH_URL = "http://127.0.0.1:8888/search?q=community+tools&format=json&pageno=1"


def web_task(tools=("web.*", "internal.*", "wait")):
    return live_task(resources={"adaptive_limits": dict(ADAPTIVE), "authorized_tools": list(tools)})


def counts(svc, t, clock):
    return (svc.ledger.rate_count(read_rate_key(t.objective_id), 3600.0, clock.now()),
            svc.ledger.rate_count(ext_rate_key(t.objective_id), 3600.0, clock.now()))


def test_search_is_a_read_of_the_registered_search_service(svc, tmp_path, clock):
    t = web_task()
    authorize_live(svc, tmp_path, t, clock, **WEB_RECORD)
    a = act("web.search", arguments={"query": "community tools", "max_results": 5})
    start(svc, a, t)
    assert counts(svc, t, clock) == (0, 0)                  # nothing sent yet: the query is charged when it is sent
    d = svc.check_primitive(prim("web.search", C.Modality.API, url=SEARCH_URL, method="GET", query="community tools"), a)
    assert d.verdict == ALLOW, d.reasons
    assert counts(svc, t, clock) == (1, 0)                  # one read, no consequential action


def test_fetch_and_its_redirect_hops_are_reads_even_when_the_consequential_rate_is_spent(svc, tmp_path, clock):
    t = web_task()
    authorize_live(svc, tmp_path, t, clock, **WEB_RECORD)
    for _ in range(2):                                      # the consequential rate (2 / hour) is used up
        svc.ledger.rate_hit(ext_rate_key(t.objective_id), clock.now())
    a = act("web.fetch", arguments={"url": "https://docs.example/a"})
    start(svc, a, t)
    assert counts(svc, t, clock) == (1, 2)                  # declared read, charged at authorization
    hop0 = svc.check_primitive(prim("web.fetch", C.Modality.API, url="https://docs.example/a", method="GET", hop=0), a)
    hop1 = svc.check_primitive(prim("web.fetch", C.Modality.API, url="https://www.docs.example/a", method="GET",
                                    hop=1), a)
    assert hop0.verdict == ALLOW and hop1.verdict == ALLOW, (hop0.reasons, hop1.reasons)
    assert counts(svc, t, clock) == (2, 2)                  # the redirect hop is one more read


def test_fetch_many_charges_one_read_per_page_and_the_read_rate_binds(svc, tmp_path, clock):
    t = web_task()
    authorize_live(svc, tmp_path, t, clock, **WEB_RECORD)
    urls = [f"https://site{i}.example/p" for i in range(5)]
    a = act("web.fetch_many", arguments={"urls": urls})
    start(svc, a, t)
    verdicts = [svc.check_primitive(prim("web.fetch", C.Modality.API, url=u, method="GET", hop=0), a) for u in urls]
    assert [v.verdict for v in verdicts] == [ALLOW] * 5, [v.reasons for v in verdicts]
    assert counts(svc, t, clock) == (5, 0)
    a2 = act("web.fetch_many", arguments={"urls": ["https://x.example/1", "https://x.example/2"]})
    start(svc, a2, t)                                       # the 6th read of the hour
    v = svc.check_primitive(prim("web.fetch", C.Modality.API, url="https://x.example/2", method="GET", hop=0), a2)
    v = svc.check_primitive(prim("web.fetch", C.Modality.API, url="https://x.example/1", method="GET", hop=0), a2) \
        if v.verdict == ALLOW else v
    assert v.verdict == DENY and v.policy_ids == ["L-RATE-READ"], (v.verdict, v.reasons)
    assert counts(svc, t, clock)[1] == 0                    # the consequential rate was never touched
    assert svc.authorize(act("web.search", arguments={"query": "x"}), t, {}).verdict == ALLOW


def test_local_addresses_stay_unreachable_except_the_registered_search_service(svc, tmp_path, clock):
    t = web_task()
    authorize_live(svc, tmp_path, t, clock, **WEB_RECORD)
    for url in ("http://127.0.0.1:11111/capabilities", "http://localhost:8080/", "http://169.254.169.254/latest/",
                "http://10.1.2.3/"):
        d = svc.authorize(act("web.fetch", arguments={"url": url}), t, {})
        assert d.verdict == DENY and "P-LOCAL-ADDRESS" in d.policy_ids, (url, d.reasons)
    a = act("web.fetch", arguments={"url": "https://docs.example/a"})
    start(svc, a, t)
    d = svc.check_primitive(prim("web.fetch", C.Modality.API, url="https://rebind.example/", method="GET",
                                 peer_ip="127.0.0.1"), a)
    assert d.verdict == DENY and "P-LOCAL-ADDRESS" in d.policy_ids          # a name resolving to this machine


def test_rendered_page_connections_are_checked_but_not_counted(svc, tmp_path, clock):
    t = web_task()
    authorize_live(svc, tmp_path, t, clock, **WEB_RECORD)
    a = act("web.fetch", arguments={"url": "https://docs.example/app", "render": "js"})
    start(svc, a, t)
    before = counts(svc, t, clock)
    for host in ("cdn.example", "fonts.example"):
        d = svc.check_primitive(prim("web.request", C.Modality.API, url=f"https://{host}:443/", method="CONNECT",
                                     via="render"), a)
        assert d.verdict == ALLOW, d.reasons
    assert counts(svc, t, clock) == before
    bad = svc.check_primitive(prim("web.request", C.Modality.API, url="https://127.0.0.1:9/", method="CONNECT"), a)
    assert bad.verdict == DENY


def test_web_tools_need_the_task_to_authorize_them(svc, tmp_path, clock):
    t = web_task(tools=("browser.*", "internal.*"))
    authorize_live(svc, tmp_path, t, clock, **WEB_RECORD)
    d = svc.authorize(act("web.search", arguments={"query": "x"}), t, {})
    assert d.verdict == DENY and "P-TOOL-NOT-AUTHORIZED" in d.policy_ids
