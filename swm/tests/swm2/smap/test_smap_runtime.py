"""Structural map at run time: online update inside a task, the ``map`` tool, hints, the utilization log, the
navigation benchmark, and the SWMv2 flags (scripted fake executor; no LLM)."""
import json

from smap_toys import HOST, ShopGUI, TrackrAPI, api_explorer, api_training, gui_explorer, gui_training
from swm.agent import Task
from swm2.core.fakes import _result
from swm2.runtime.loop import NOTE_HEADER, run_task
from swm2.smap import AutoAdapter, SMap, SMapStore, replay
from swm2.smap.agent import navigate
from swm2.smap.plugin import SMapPlugin, approx_tokens

GOAL = "set:trackr:tasks.status=done"


class Script:
    """Fake executor: one scripted tool call per turn; a step may be a function of the conversation so far."""

    def __init__(self, steps):
        self.steps = list(steps)

    def chat(self, messages, **kw):
        if not self.steps:
            return _result("done")
        st = self.steps.pop(0)
        call = st(messages) if callable(st) else st
        return _result(calls=[call])


def tool_outputs(ep):
    return [m["content"] for m in ep.messages if m["role"] == "tool"]


def trained_store(path, **kw):
    store = SMapStore(path)
    for ep, steps in api_training(0, **kw):
        store.merge_episode(ep, steps)
    return store


def fetch(method, path, **body):
    a = {"method": method, "url": HOST + path}
    if body:
        a["body"] = json.dumps(body)
    return "api_fetch", a


# ------------------------------------------------------------------------------------------------ online
def run_online(tmp_path, online):
    plug = SMapPlugin(tmp_path / f"smap_{online}", online=online, util_log=tmp_path / f"util_{online}.jsonl")
    script = [fetch("GET", "/v1/projects"),
              ("map", {"query": "what_happens", "args": {"op": "get_trackr/v1/projects"}}),
              ("map", {"query": "how_to_reach", "args": {"target": "trackr/v1/projects"}}),
              ("map", {"query": "where_am_i"})]
    ep, _ = run_task(Script(script), TrackrAPI(2), Task(id="ep1", instruction="look at the projects"), [plug])
    return [json.loads(o) for o in tool_outputs(ep)[1:]], plug


def test_entry_learned_at_action_k_is_served_at_k_plus_1_only_with_online_update(tmp_path):
    (what, how, where), plug = run_online(tmp_path, True)
    assert what["status"] == "known" and what["transitions"][0]["outcomes"][0]["n"] == 1
    assert how["status"] == "known" and [s["op"] for s in how["steps"]] == ["get_trackr/v1/projects"]
    assert where["recognized"] is True and where["resource"] == "trackr/v1/projects"
    (what0, how0, where0), plug0 = run_online(tmp_path, False)       # same task, same queries, overlay frozen
    assert what0["status"] == "unknown" and how0["status"] == "unknown" and where0["recognized"] is False
    # both merged the episode at task end: the only difference was the in-task update
    for p in (plug, plug0):
        assert p.store.load()["operations"]["get_trackr/v1/projects"]["ev"]["n_for"] == 1
        assert p.trace["merge"]["merged"] is True
    assert plug.trace["counts_at_start"]["operations"] == 0


# ------------------------------------------------------------------------------------------------ hints + log
def follow_or_ignore(follow, pid):
    def step(messages):
        last = messages[-1]["content"]
        if follow and "add body.title" in last:
            return fetch("POST", "/v1/tasks", project_id=pid, title="Write tests")
        return fetch("GET", "/v1/users")
    return step


def run_create(tmp_path, name, follow):
    store = trained_store(tmp_path / f"smap_{name}")
    env = TrackrAPI(9)
    pid = env.pid("Borealis")
    plug = SMapPlugin(store, util_log=tmp_path / f"util_{name}.jsonl", brief_tokens=200, hint_tokens=40)
    task = Task(id=f"ep_{name}", instruction="Create a task titled 'Write tests' in the Borealis project.")
    script = [fetch("GET", "/v1/projects"), fetch("POST", "/v1/tasks", project_id=pid), follow_or_ignore(follow, pid)]
    ep, _ = run_task(Script(script), env, task, [plug])
    log = [json.loads(x) for x in (tmp_path / f"util_{name}.jsonl").read_text().splitlines()]
    return ep, plug, log, env


def test_hint_on_known_failure_brief_and_utilization_log(tmp_path):
    ep, plug, log, env = run_create(tmp_path, "follow", True)
    system = ep.messages[0]["content"]
    brief = system[system.index("[environment map"):]
    assert approx_tokens(brief) <= 200 and "post_trackr/v1/tasks " in brief and "body.project_id<-trackr:projects.id" in brief
    assert "users" not in brief and "search" not in brief                      # only what the instruction touches
    outs = tool_outputs(ep)
    assert NOTE_HEADER not in outs[0]                                           # silent when nothing to say
    note = outs[1].split(NOTE_HEADER, 1)[1]
    assert "known failure of post_trackr/v1/tasks" in note and "add body.title" in note and len(note) <= 40 * 4 + 1
    assert NOTE_HEADER not in outs[2] and len(env.tasks) == 7                   # the fixed call created the task
    hints = [x for x in log if x["channel"] == "hint"]
    assert len(hints) == 1 and hints[0]["followed"] is True and hints[0]["followed_at_step"] == 2
    assert hints[0]["kind"] == "fix" and hints[0]["op"] == "post_trackr/v1/tasks" and hints[0]["after_step"] == 1
    briefs = [x for x in log if x["channel"] == "brief"]
    assert briefs and [b["position"] for b in briefs] == list(range(len(briefs)))
    assert all(set(x) >= {"episode", "channel", "position", "tokens", "text", "op", "followed"} and x["tokens"] > 0
               for x in log)
    used = {b["op"]: b["followed"] for b in briefs}
    assert used["post_trackr/v1/tasks"] is True and used["get_trackr/v1/projects"] is True
    assert any(b["followed"] is False for b in briefs)                         # shown but never used
    # the same task with an executor that ignores the hint: logged as not followed
    _, _, log2, env2 = run_create(tmp_path, "ignore", False)
    h2 = [x for x in log2 if x["channel"] == "hint"]
    assert len(h2) == 1 and h2[0]["followed"] is False and h2[0]["next_op"] == "get_trackr/v1/users"
    assert len(env2.tasks) == 6
    # an empty map says nothing at all: no brief, no hint, nothing logged
    plug0 = SMapPlugin(tmp_path / "smap_empty", util_log=tmp_path / "util_empty.jsonl")
    ep0, _ = run_task(Script([fetch("POST", "/v1/tasks", project_id="x")]), TrackrAPI(9),
                      Task(id="e0", instruction="Create a task."), [plug0])
    assert "[environment map" not in ep0.messages[0]["content"] and NOTE_HEADER not in tool_outputs(ep0)[0]
    assert not (tmp_path / "util_empty.jsonl").exists()
    # serve=False (smap_learn only): learns, but gives the executor nothing
    plug1 = SMapPlugin(trained_store(tmp_path / "smap_quiet"), serve=False)
    ep1, _ = run_task(Script([fetch("POST", "/v1/tasks", project_id="x")]), TrackrAPI(9),
                      Task(id="e1", instruction="Create a task."), [plug1])
    assert plug1.tools(None) == [] and NOTE_HEADER not in tool_outputs(ep1)[0] and plug1.trace["merge"]["merged"]


def test_route_from_the_tool_then_next_step_hints_are_followed_and_logged(tmp_path):
    store = trained_store(tmp_path / "smap", flaky_search=True)
    env = TrackrAPI(11)
    pid, tid = env.pid("Apollo"), env.tid("Apollo")
    plug = SMapPlugin(store, util_log=tmp_path / "util.jsonl")
    script = [("map", {"query": "how_to_reach", "args": {"target": GOAL}}), fetch("GET", "/v1/projects"),
              fetch("GET", f"/v1/projects/{pid}/tasks"), fetch("POST", f"/v1/tasks/{tid}/close"),
              ("map", {"query": "what_happens", "args": {"action": "api_fetch",
                                                         "args": {"method": "POST", "url": f"{HOST}/v1/tasks/x_1/close"}}})]
    ep, _ = run_task(Script(script), env, Task(id="ep_r", instruction="Close the first open Apollo task."), [plug])
    outs = tool_outputs(ep)
    route = json.loads(outs[0])
    assert [s["op"] for s in route["steps"]][-1] == "post_trackr/v1/tasks/{id}/close" and len(outs[0]) <= 1800
    assert "next on your route" in outs[1] and "get_trackr/v1/projects/{id}/tasks" in outs[1].split(NOTE_HEADER)[1]
    assert "post_trackr/v1/tasks/{id}/close" in outs[2].split(NOTE_HEADER)[1]
    assert env.tasks[tid]["status"] == "done" and json.loads(outs[4])["failure_modes"]
    log = [json.loads(x) for x in (tmp_path / "util.jsonl").read_text().splitlines()]
    nxt = [x for x in log if x["channel"] == "hint" and x["kind"] == "next_step"]
    assert len(nxt) == 2 and all(x["followed"] for x in nxt)
    tool = [x for x in log if x["channel"] == "tool" and x["kind"] == "how_to_reach"]
    assert [x["position"] for x in tool] == [0, 1, 2] and all(x["followed"] for x in tool)
    assert plug.trace["followed"] >= 5 and plug.trace["hints"] == 2


# ------------------------------------------------------------------------------------------------ benchmark
def nav_benchmark(budget: int = 12, seeds=range(1, 6)) -> dict:
    """Scripted navigation, map-following policy vs the same explorer without the map, same action budget."""
    api = SMap()
    for ep, steps in api_training(0, flaky_search=True):
        replay(api, ep, steps)
    gui = SMap()
    for ep, steps in gui_training(0):
        replay(gui, ep, steps, AutoAdapter(app="gui"))
    rows = []
    for seed in seeds:
        for proj, title in (("Borealis", "Ship it Borealis"), ("Apollo", "Draft spec Apollo")):
            tid = next(t["id"] for t in TrackrAPI(seed).tasks.values() if t["title"] == title)
            done = lambda e, tid=tid: e.tasks[tid]["status"] == "done"  # noqa: E731
            wp, wt = (lambda r, p=proj: r.get("name") == p), (lambda r, t=title: r.get("title") == t)
            for cond, m in (("map", api.copy()), ("no_map", None)):
                r = navigate(TrackrAPI(seed), GOAL, done, smap=m, budget=budget,
                             pick={"trackr:projects": wp, "trackr:tasks": wt},
                             fallback=api_explorer({"project": wp, "task": wt}))
                rows.append({"env": "api", "task": f"close/{proj}", "seed": seed, "cond": cond, **r})
        for goal, given, check in (
                ("click:cancel", {}, lambda e, o: e.orders[o]["status"] == "cancelled"),
                ("click:save_note", {"text": "gift wrap"}, lambda e, o: e.orders[o]["note"] == "gift wrap")):
            oid = ShopGUI(seed).oid("open", 1)
            g = {"order_id": oid, **given}
            for cond, m in (("map", gui.copy()), ("no_map", None)):
                r = navigate(ShopGUI(seed), goal, lambda e, c=check, o=oid: c(e, o), smap=m, budget=budget, given=g,
                             adapter=AutoAdapter(app="gui"), fallback=gui_explorer(g))
                rows.append({"env": "gui", "task": goal, "seed": seed, "cond": cond, **r})
    out = {"budget": budget, "rows": rows, "summary": {}}
    for env in ("api", "gui"):
        for cond in ("map", "no_map"):
            rs = [r for r in rows if r["env"] == env and r["cond"] == cond]
            out["summary"][f"{env}/{cond}"] = {
                "tasks": len(rs), "success": sum(r["success"] for r in rs),
                "mean_steps": round(sum(r["steps"] for r in rs) / len(rs), 2),
                "invalid_actions": sum(r["invalid"] for r in rs)}
    return out


def test_navigation_benchmark_map_vs_no_map(tmp_path):
    b = nav_benchmark()
    s = b["summary"]
    (tmp_path / "nav.json").write_text(json.dumps(b))
    for env in ("api", "gui"):
        m, n = s[f"{env}/map"], s[f"{env}/no_map"]
        assert m["tasks"] == n["tasks"] == 10
        assert m["success"] == 10 and m["success"] >= n["success"], s
        assert m["mean_steps"] < n["mean_steps"] and m["invalid_actions"] <= n["invalid_actions"], s
    assert all(r["planned_steps"] == r["steps"] for r in b["rows"] if r["cond"] == "map")
    assert s["api/no_map"]["success"] > 0          # the explorer is a working baseline, it just needs more actions
    tight = nav_benchmark(budget=6)["summary"]     # a budget the routes fit in and exploration does not
    assert tight["api/map"]["success"] == 10 > tight["api/no_map"]["success"]
    assert tight["gui/map"]["success"] == 10 > tight["gui/no_map"]["success"]


# ------------------------------------------------------------------------------------------------ SWMv2 flags
def test_swmv2_flags_default_off_and_on(tmp_path):
    from swm2.core import SWMConfig, SWMv2
    from swm2.core.fakes import ScriptedToyExecutor
    from swm2.envs.toy import ToyShopDev

    cfg = SWMConfig()
    assert (cfg.smap_learn, cfg.smap_plugin) == (False, False)
    dev = ToyShopDev(n_tasks=4, seed=0)
    base = dict(engine="E1", l2=False, l3_every=0)
    off = SWMv2(tmp_path / "off", SWMConfig(**base), executor_llm=ScriptedToyExecutor())
    env, task = dev.make(dev.task_refs()[0])
    assert "smap" not in [getattr(p, "name", "") for p in off.plugins(task, dev=dev, env=env)]
    off.step(dev, dev.task_refs()[0])
    assert not (tmp_path / "off" / "smap").exists() and not (tmp_path / "off" / "smap_utilization.jsonl").exists()
    on = SWMv2(tmp_path / "on", SWMConfig(**base, smap_learn=True, smap_plugin=True), executor_llm=ScriptedToyExecutor())
    recs = [on.step(dev, r) for r in dev.task_refs()[:3]]
    m = SMapStore(tmp_path / "on" / "smap").load()
    assert m.d["episodes"] == ["ep0001", "ep0002", "ep0003"] and "get_order" in m["operations"]
    assert m["operations"]["refund"]["ev"]["n_for"] + m["operations"]["refund"]["ev"]["n_against"] > 0
    assert m["entities"]["toyshop:order"]["fields"] and m["transitions"]
    tr = json.loads(open(recs[-1]["trace_path"]).read())
    assert tr["smap"]["merge"]["merged"] is True and tr["smap"]["map_version"] == 2
    reloaded = SWMv2.load(tmp_path / "on", executor_llm=ScriptedToyExecutor())          # survives a restart
    plugs = reloaded.plugins(task, dev=dev, env=env)
    sm = next(p for p in plugs if getattr(p, "name", "") == "smap")
    sm.brief(task)
    assert sm.view["operations"]["get_order"]["ev"]["n_for"] >= 3 and [t.name for t in sm.tools(task)] == ["map"]
