"""Task-start map briefing (``swm2.smap.briefing``, ``SWMConfig.smap_brief``): scripted environments and scripted
agents only -- MECHANICS, never evidence that a model benefits.

1. a many-operation API environment (TrackrAPI: 11 documented routes behind ``api_search`` / ``api_fetch``) with a
   three-step route: the briefing is served, within budget, names the right chain with its value-flow edges and
   nothing of another task kind, and a scripted agent that follows it makes no discovery action;
2. a small environment whose tools are all listed in the prompt (ToyShop): nothing is served (a known failure with
   an observed fix is the one exception, shown at unit level);
3. a route whose serving does not help (an agent that ignores it) is switched off by the utility record;
4. flags off: no plugin, no record, no change of the prompt; a frozen run writes nothing; the SLB plan config of an
   arm without the flags is unchanged.

    PYTHONPATH=src python -m pytest tests/swm2/smap/test_smap_briefing.py -q -p no:cacheprovider
"""
import dataclasses
import json
import re
import sys
from pathlib import Path

from smap_toys import DOCS, HOST, TrackrAPI
from swm.agent import Task
from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedToyExecutor, _result
from swm2.envs.protocol import scalar_feedback
from swm2.envs.toy import ToyShopDev
from swm2.smap import SMap, SMapStore, replay
from swm2.smap import briefing as B

BASE = dict(engine="E1", l2=False, l3_every=0, use_knowledge_plugin=False, use_wm_plugin=False,
            wm_predict_tool=False, procedures=False, show_budget=False, smap_learn=True)
PROJECTS = ("Apollo", "Borealis")
TITLES = ("Draft spec", "Ship it")


# ------------------------------------------------------------------------------------------------ the environment
class TrackrDev:
    """Requests against TrackrAPI. ``close:<seed>``: close a named open task of a named project (list projects ->
    list the project's tasks -> close); ``users:<seed>``: another kind of request."""

    name = "trackr"

    def spec(self, ref: str) -> tuple[str, int, str, str]:
        kind, seed = ref.split(":")
        n = int(seed)
        return kind, n, PROJECTS[n % 2], TITLES[(n // 2) % 2]

    def make(self, ref: str, t: int = 0):
        kind, seed, proj, title = self.spec(ref)
        env = TrackrAPI(seed)
        instr = (f"Close the task '{title} {proj}' in project {proj}." if kind == "close"
                 else "Report the role of every user of the workspace.")
        return env, Task(id=ref, instruction=instr, domain="trackr", meta={"ref": ref, "t": t})

    def evaluate(self, ref: str, env: TrackrAPI, episode=None):
        kind, _, proj, title = self.spec(ref)
        if kind != "close":
            return scalar_feedback(True, 1.0)
        ok = any(t["title"] == f"{title} {proj}" and t["status"] == "done" for t in env.tasks.values())
        return scalar_feedback(ok, 1.0 if ok else 0.0)

    def action_key(self, name, args):
        return name, dict(args or {})

    def scope(self, task):
        return "trackr/tasks"


CLOSE_PLAN = [("projects", "GET", "/v1/projects", "list projects"),
              ("tasks", "GET", "/v1/projects/{p0}/tasks", "tasks of a project"),
              ("close", "POST", "/v1/tasks/{p0}/close", "close a task")]


class Explorer:
    """A scripted agent that needs the documentation for every call it does not know: before each call whose
    ``METHOD URL-template`` is not in its system prompt it makes one ``api_search``. ``follow=False``: it ignores
    the prompt (searches before every call, as without a briefing)."""

    def __init__(self, follow: bool = True) -> None:
        self.follow = follow
        self.prompts: list[str] = []

    def chat(self, messages, **kw):
        sysm, user = messages[0]["content"], messages[1]["content"]
        outs = [str(m["content"]).split("\n\n")[0] for m in messages if m["role"] == "tool"]
        if not outs:
            self.prompts.append(sysm)
        known = set(re.findall(r"^\d+\. ((?:GET|POST|PATCH|DELETE) \S+?);?(?: args:.*)?$", sysm, re.M)) \
            if self.follow else set()
        known = {k.rstrip(";") for k in known}
        plan = CLOSE_PLAN if user.startswith("Close") else [("users", "GET", "/v1/users", "list users")]
        acts = []
        for label, method, tpl, query in plan:
            if f"{method} {HOST}{tpl}" not in known:
                acts.append(("search", label, query))
            acts.append(("call", label, method, tpl))
        if len(outs) >= len(acts):
            return _result("done")
        a = acts[len(outs)]
        if a[0] == "search":
            return _result(calls=[("api_search", {"query": a[2]})])
        got = {x[1]: json.loads(outs[i]) for i, x in enumerate(acts[:len(outs)]) if x[0] == "call"}
        url = HOST + a[3]
        if a[1] == "tasks":
            proj = re.search(r"in project (\w+)", user).group(1)
            url = url.replace("{p0}", next(p["id"] for p in got["projects"]["projects"] if p["name"] == proj))
        elif a[1] == "close":
            title = re.search(r"'([^']+)'", user).group(1)
            url = url.replace("{p0}", next(t["id"] for t in got["tasks"]["tasks"] if t["title"] == title))
        return _result(calls=[("api_fetch", {"method": a[2], "url": url})])


def trace_of(rec):
    return json.loads(Path(rec["trace_path"]).read_text())


def discovery(tr) -> int:
    return sum(1 for t in tr["transitions"] if t["action"] == "api_search")


def system(root, executor, **cfg):
    return SWMv2(root, SWMConfig(**{**BASE, **cfg}), executor_llm=executor)


# ------------------------------------------------------------------------------------------------ 1. served
def test_route_is_served_on_a_many_operation_environment_and_followed(tmp_path):
    dev, ex = TrackrDev(), Explorer()
    swm = system(tmp_path / "on", ex, smap_brief=True)
    recs = [swm.step(dev, r) for r in ("close:0", "users:5", "close:3", "close:1", "users:6")]
    trs = [trace_of(r) for r in recs]
    b = [t["smap"]["briefing"] for t in trs]
    # every decision is in the trace: served or not, why, tokens
    assert all({"served", "why", "tokens", "budget"} <= set(x) for x in b)
    assert [x["served"] for x in b] == [False, False, False, True, False]
    assert b[0]["why"].startswith("no_map") and b[1]["why"].startswith("no_similar_success")
    assert b[2]["why"].startswith("no_similar_success") and b[2]["support"] == 1          # one success is not enough
    assert b[4]["why"].startswith("no_similar_success")                                  # another kind: one success
    assert all(r["feedback"]["score"] == 1.0 for r in recs)
    # the briefing: within the hard budget, in the system prompt at turn 0, the right chain in the right order
    s = b[3]
    assert s["mode"] == "route" and s["support"] == 2 and 0 < s["tokens"] <= s["budget"] == 250
    assert s["ops"] == ["get_trackr/v1/projects", "get_trackr/v1/projects/{id}/tasks",
                        "post_trackr/v1/tasks/{id}/close"]
    text = s["text"]
    assert text in ex.prompts[3] and B.approx_tokens(text) == s["tokens"]
    assert all("[map route]" not in p for i, p in enumerate(ex.prompts) if i != 3)
    lines = text.splitlines()
    assert lines[1].startswith(f"1. GET {HOST}/v1/projects")
    assert lines[2].startswith(f"2. GET {HOST}/v1/projects/{{p0}}/tasks") and "{p0} <- step 1 id" in lines[2]
    assert lines[3].startswith(f"3. POST {HOST}/v1/tasks/{{p0}}/close") and "{p0} <- step 2 id" in lines[3]
    assert len(lines) == 4 and "users" not in text                     # nothing about the other kind of request
    # no instance value of an earlier request leaks into it (ids are drawn from the seed)
    assert not re.search(r"(prj|tsk|usr)_\d", text)
    # the scripted agent that follows it: no discovery action, three calls instead of six
    assert [discovery(t) for t in trs] == [3, 1, 3, 0, 1]
    assert [len(t["transitions"]) for t in trs][2:4] == [6, 3]
    # the route record: graded learning episodes, map ids, served flag
    rr = B.RouteRecord(tmp_path / "on").d["episodes"]
    assert [e["served"] for e in sorted(rr.values(), key=lambda e: e["n"])] == [False, False, False, True, False]
    assert rr["trackr:ep0004"]["disc"] == 0 and rr["trackr:ep0001"]["disc"] == 3 and rr["trackr:ep0001"]["apps"] == ["trackr"]
    swm.close()


def test_a_frozen_run_serves_but_writes_nothing_and_has_no_holdout(tmp_path):
    dev = TrackrDev()
    swm = system(tmp_path / "s", Explorer(), smap_brief=True)
    for r in ("close:0", "close:3"):
        swm.step(dev, r)
    before = (tmp_path / "s" / "smap_brief" / "record.json").read_text()
    for r in ("close:1", "close:2", "close:4", "close:5", "close:6"):       # more than HOLDOUT_EVERY eligible requests
        tr = trace_of(swm.step(dev, r, learn=False))
        assert tr["smap"]["briefing"]["served"] and "route_record" not in tr["smap"] and discovery(tr) == 0
    assert (tmp_path / "s" / "smap_brief" / "record.json").read_text() == before
    swm.close()


def test_budget_is_hard_and_a_route_is_never_cut(tmp_path):
    m, rec = _trackr_map_and_record()
    full = B.decide(m, rec, "Close the task 'Ship it Apollo' in project Apollo.", budget=250)
    assert full["served"] and full["tokens"] <= 250
    tight = B.decide(m, rec, "Close the task 'Ship it Apollo' in project Apollo.", budget=40)
    assert not tight["served"] and tight["why"].startswith("over_budget") and tight["tokens"] == 0


def _trackr_map_and_record(n: int = 2, env_kw=None):
    """A map and a route record as ``n`` successful close episodes leave them (unit level, no system)."""
    m, rec = SMap(), B.new_record()
    rr = B.RouteRecord.__new__(B.RouteRecord)
    rr.d = rec
    for i in range(n):
        e = TrackrAPI(i, **(env_kw or {}))
        proj = PROJECTS[i % 2]
        calls = [("api_search", {"query": "projects"}), e.get("/v1/projects"),
                 e.get(f"/v1/projects/{e.pid(proj)}/tasks"), e.send("POST", f"/v1/tasks/{e.tid(proj)}/close")]
        steps = [(a, g, *e.execute(a, g)) for a, g in calls]
        log: list = []
        replay(m, f"t{i}", steps, log=log)
        m["episodes"].append(f"t{i}")
        rr.add(f"t{i}", instruction=f"Close the task 'Draft spec {proj}' in project {proj}.",
               steps=[{"op": x["op"], "ok": x["ok"], "kind": "doc" if x["step"][0] == "api_search" else "call",
                       "skip": False} for x in log], score=1.0, success=True, decision=None)
    return m, rec


# ------------------------------------------------------------------------------------------------ 2. small env
def test_nothing_is_served_on_a_small_fully_listed_environment(tmp_path):
    dev = ToyShopDev(n_tasks=12, seed=0, p_pending=0.0)
    cfg = {k: v for k, v in BASE.items() if k != "show_budget"}
    swm = SWMv2(tmp_path / "toy", SWMConfig(**cfg, smap_brief=True), executor_llm=ScriptedToyExecutor())
    trs = [trace_of(swm.step(dev, r)) for r in dev.task_refs()]
    b = [t["smap"]["briefing"] for t in trs]
    assert not any(x["served"] for x in b) and all(x["tokens"] == 0 for x in b)
    assert any(x["why"].startswith("nothing_to_navigate") for x in b)      # the route exists; it is not what is missing
    assert sum(1 for t in trs if t["feedback"]["score"] == 1.0) >= 2
    swm.close()


def test_small_environment_passes_on_only_a_known_failure_with_its_fix():
    m = SMap()
    tools = ["get_item", "set_price", "archive"]
    ok = lambda i: [("get_item", {"item": f"I-{i}"}, True, json.dumps({"item_id": f"I-{i}", "price": 5})),  # noqa: E731
                    ("set_price", {"item": f"I-{i}", "price": 7}, False, "Error: currency is required"),
                    ("set_price", {"item": f"I-{i}", "price": 7, "currency": "EUR"}, True,
                     json.dumps({"item_id": f"I-{i}", "price": 7}))]
    rec = B.new_record()
    rr = B.RouteRecord.__new__(B.RouteRecord)
    rr.d = rec
    for i in range(3):
        log: list = []
        replay(m, f"e{i}", ok(i), log=log)
        rr.add(f"e{i}", instruction=f"Set the price of item I-{i} to 7 euros.", success=True, score=1.0, decision=None,
               steps=[{"op": x["op"], "ok": x["ok"], "kind": "tool", "skip": False} for x in log])
    d = B.decide(m, rec, "Set the price of item I-9 to 7 euros.", env_tools=tools)
    assert d["served"] and d["mode"] == "pitfalls" and d["unlisted_ops"] == 0 and d["tokens"] <= 250
    assert "currency is required" in d["text"] and "add currency" in d["text"] and "1. " not in d["text"]
    # without the fix there is nothing to pass on
    m2 = SMap()
    for i in range(3):
        replay(m2, f"e{i}", [s for s in ok(i) if s[2]])
    d2 = B.decide(m2, rec, "Set the price of item I-9 to 7 euros.", env_tools=tools)
    assert not d2["served"] and d2["why"].startswith("nothing_to_navigate")
    # the same route in an environment that does NOT list these operations is something to navigate
    d3 = B.decide(m2, rec, "Set the price of item I-9 to 7 euros.", env_tools=["run"])
    assert d3["served"] and d3["mode"] == "route"


# ------------------------------------------------------------------------------------------------ 3. utility
def test_a_route_that_does_not_help_is_switched_off_by_the_utility_record(tmp_path):
    dev = TrackrDev()
    swm = system(tmp_path / "u", Explorer(follow=False), smap_brief=True)   # the agent ignores the briefing
    refs = [f"close:{i}" for i in range(9)]
    trs = [trace_of(swm.step(dev, r)) for r in refs]
    b = [t["smap"]["briefing"] for t in trs]
    assert [x["served"] for x in b] == [False, False, True, True, True, False, False, False, False]
    assert all(discovery(t) == 3 for t in trs)                               # serving it saved nothing
    off = trs[4]["smap"]["route_record"]["switched_off"]
    assert len(off) == 1 and off[0]["why"] == "same score, no less wasted effort"
    assert off[0]["utility"]["n_served"] == B.TRIAL_N and off[0]["utility"]["effort_served"] == 3.0
    assert all(x["why"].startswith("utility_off") for x in b[5:])            # sticky, and the reason is in the trace
    rec = B.RouteRecord(tmp_path / "u").d
    assert rec["routes"][b[2]["route"]]["status"] == "off"
    swm.close()
    # the same stream with an agent that follows it: it keeps being served (the 5th eligible request is a holdout)
    swm2 = system(tmp_path / "h", Explorer(follow=True), smap_brief=True)
    trs2 = [trace_of(swm2.step(dev, r)) for r in refs]
    b2 = [t["smap"]["briefing"] for t in trs2]
    assert [x["served"] for x in b2] == [False, False, True, True, True, True, False, True, True]
    assert b2[6]["why"].startswith("holdout") and discovery(trs2[6]) == 3 and discovery(trs2[7]) == 0
    assert b2[8]["utility"]["helps"] is True and b2[8]["utility"]["control"] == "all unserved"
    assert b2[8]["utility"]["effort_served"] == 0.0 and b2[8]["utility"]["effort_unserved"] == 3.0
    swm2.close()


def test_utility_judges_score_first_then_effort():
    ep = lambda n, served, score, eff: {"id": f"e{n}", "n": n, "sig": ["a", "b"], "ops": ["x"], "ok": score >= 1,  # noqa: E731
                                        "score": score, "disc": eff, "fails": 0, "actions": 3, "apps": [],
                                        "route": "R" if served else None, "served": served, "mode": "route"}
    base = [ep(1, False, 1.0, 2), ep(2, False, 1.0, 2)]
    assert B.utility("R", base + [ep(3, True, 1.0, 0), ep(4, True, 1.0, 0)])["helps"] is None        # on trial
    assert B.utility("R", base + [ep(i, True, 1.0, 0) for i in (3, 4, 5)])["helps"] is True          # cheaper
    worse = B.utility("R", base + [ep(3, True, 1.0, 0), ep(4, True, 0.0, 0), ep(5, True, 1.0, 0)])
    assert worse["helps"] is False and worse["verdict"] == "lower score"                              # cheaper but worse
    better = B.utility("R", [ep(1, False, 0.0, 2), ep(2, False, 1.0, 2)] + [ep(i, True, 1.0, 2) for i in (3, 4, 5)])
    assert better["helps"] is True and better["verdict"] == "higher score"
    # holdouts made since serving began are the control group once there are two of them
    u = B.utility("R", [ep(1, False, 0.0, 5), ep(2, False, 0.0, 5)] + [ep(i, True, 1.0, 0) for i in (3, 4, 5)]
                  + [ep(6, False, 1.0, 0), ep(7, False, 1.0, 0)])
    assert u["control"] == "holdouts" and u["helps"] is False


def test_a_broken_route_is_not_served():
    m, rec = _trackr_map_and_record(3)
    assert B.decide(m, rec, "Close the task 'Ship it Apollo' in project Apollo.")["served"]
    e = TrackrAPI(7, retired_close=True)                                     # the close endpoint is retired
    steps = [(a, g, *e.execute(a, g)) for a, g in [e.send("POST", f"/v1/tasks/{e.tid('Apollo')}/close")]]
    replay(m, "late", steps)
    d = B.decide(m, rec, "Close the task 'Ship it Apollo' in project Apollo.")
    assert not d["served"] and d["why"].startswith("route_broken: post_trackr/v1/tasks/{id}/close regressed")


def test_service_scope_is_off_by_default_and_serves_only_the_named_services_common_calls():
    m, rec = _trackr_map_and_record(3)
    e = TrackrAPI(9)                                             # one full-score request of another kind used /users
    log: list = []
    replay(m, "u1", [(a, g, *e.execute(a, g)) for a, g in [e.get("/v1/users")]], log=log)
    rr = B.RouteRecord.__new__(B.RouteRecord)
    rr.d = rec
    rr.add("u1", instruction="Report the role of every user.", success=True, score=1.0, decision=None,
           steps=[{"op": x["op"], "ok": x["ok"], "kind": "call", "skip": False} for x in log])
    req = "Archive the stale boards in Trackr."                  # like no recorded request; names the service
    d = B.decide(m, rec, req)
    assert not d["served"] and d["why"].startswith("no_similar_success") and d["scope"] == "kind"
    s = B.decide(m, rec, req, scope="kind+service")
    assert s["served"] and s["scope"] == "service" and s["services"] == ["trackr"] and s["tokens"] <= 250
    assert s["support"] == 4 and len(s["ops"]) == 3 and "get_trackr/v1/users" not in s["ops"]   # 1 of 4: not common
    assert s["text"].startswith("[map] Calls of trackr") and "/v1/users" not in s["text"]
    # a request that names no service gets nothing in either scope
    assert not B.decide(m, rec, "Archive the stale boards.", scope="kind+service")["served"]
    # a like success route wins over the directory
    k = B.decide(m, rec, "Close the task 'Ship it Apollo' in project Apollo.", scope="kind+service")
    assert k["served"] and k["scope"] == "kind" and k["text"].startswith("[map route]")


# ------------------------------------------------------------------------------------------------ 4. flags off
def test_flags_off_no_plugin_no_record_no_prompt_change(tmp_path):
    cfg = SWMConfig()
    assert (cfg.smap_brief, cfg.smap_brief_tokens, cfg.smap_brief_min_support, cfg.smap_brief_scope,
            cfg.skills_map_compile) == (False, 250, 2, "kind", False)
    dev, ex = TrackrDev(), Explorer()
    swm = system(tmp_path / "off", ex)
    env, task = dev.make("close:0")
    assert "smap_brief" not in [getattr(p, "name", "") for p in swm.plugins(task, dev=dev, env=env)]
    trs = [trace_of(swm.step(dev, r)) for r in ("close:0", "close:3", "close:1")]
    assert not (tmp_path / "off" / "smap_brief").exists()
    assert all("briefing" not in t["smap"] and "route_record" not in t["smap"] for t in trs)
    assert [discovery(t) for t in trs] == [3, 3, 3] and len(set(ex.prompts)) == 1
    swm.close()


def test_existing_slb_arm_plan_configs_are_unchanged_by_the_new_fields():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "swm3" / "slb"))
    import run as slb_run  # noqa: PLC0415
    from swm2.control import presets  # noqa: PLC0415
    new = set(slb_run.MAP_DEFAULTS)
    assert new == {f.name for f in dataclasses.fields(SWMConfig) if f.name.startswith(("smap_brief", "skills_map"))}
    for name in ("R0", "R1", "R2"):
        cfg = presets.get(name).config
        d = slb_run._plan_config(cfg)
        assert not new & set(d)
        assert d == {k: v for k, v in presets.flat(cfg).items() if k not in new and k != "l2_block_mode"}
    on = slb_run._plan_config(dataclasses.replace(presets.get("R2").config, smap_brief=True))
    assert on["smap_brief"] is True and "skills_map_compile" not in on
