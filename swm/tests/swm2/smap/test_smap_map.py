"""Structural map: discovery, state abstraction, persistence, planning, change detection, the checker (no LLM)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from smap_toys import ShopGUI, TrackrAPI, api_training, gui_training, run_script
from swm2.smap import AutoAdapter, MapQuery, SMap, SMapStore, confidence, load_map, replay
from swm2.smap.agent import navigate
from swm2.smap.check import check
from swm2.smap.model import Learner, explain_split

SRC = str(Path(__file__).resolve().parents[3] / "src")
GOAL = "set:trackr:tasks.status=done"
CLOSE = "post_trackr/v1/tasks/{id}/close"
PATCH = "patch_trackr/v1/tasks/{id}"
LIST_TASKS = "get_trackr/v1/projects/{id}/tasks"
ORDER = "gui/order-{id}~"


def api_map(**kw) -> SMap:
    m = SMap()
    for ep, steps in api_training(0, **kw):
        replay(m, ep, steps)
        m["episodes"].append(ep)
    return m


def gui_map() -> SMap:
    m = SMap()
    for ep, steps in gui_training(0):
        replay(m, ep, steps, AutoAdapter(app="gui"))
    return m


def cli(mod: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", mod, *args], capture_output=True, text=True,
                          env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})


# ------------------------------------------------------------------------------------------------ discovery
def test_api_discovery_from_scratch():
    m = api_map()
    r = m["resources"]
    assert r["trackr/v1/projects"]["kind"] == "collection" and r["trackr/v1/tasks/{id}"]["kind"] == "item"
    assert r["trackr/v1/projects/{id}/tasks"]["parent"] == "trackr/v1/projects/{id}"      # hierarchy
    assert r["trackr/v1/projects/{id}"]["parent"] == "trackr/v1/projects"
    assert not any("prj_" in k or "tsk_" in k for k in list(r) + list(m["operations"]))  # ids parameterised
    ops = m["operations"]
    assert ops[CLOSE]["resource"] == "trackr/v1/tasks/{id}/close" and ops[CLOSE]["purpose"] == "Close a task."
    create = ops["post_trackr/v1/tasks"]["params"]
    assert create["body.title"]["missing_err"] == 1 and create["body.title"]["types"] == {"str": 1}
    assert "trackr:projects.id" in create["body.project_id"]["sources"]                   # value-flow precondition
    assert set(ops[PATCH]["params"]["body.status"]["allowed"]) == {"open", "done"}        # learned from an error
    assert ops[PATCH]["params"]["body.status"]["bad_values"] == {"closed": 1}
    assert ops["delete_trackr/v1/tasks/{id}"]["ev"]["n_for"] == 0 and ops["delete_trackr/v1/tasks/{id}"]["n_doc"] == 1
    tasks = m["entities"]["trackr:tasks"]
    assert tasks["id_field"] == "id" and {"id", "status", "title", "project_id", "assignee_id"} <= set(tasks["fields"])
    assert set(tasks["fields"]["status"]["values"]) >= {"open", "locked", "done"}
    rel = m["relations"]["trackr:tasks.project_id->trackr:projects"]
    assert rel["basis"]["value_match"] > 0 and rel["ev"]["n_for"] > 0 and rel["ev"]["refs"]
    assert "trackr:tasks.assignee_id->trackr:users" in m["relations"]
    t = m["transitions"]["trackr/v1/tasks/{id}/close|" + CLOSE + "|path.p0"]
    assert t["ev"]["n_for"] == 3 and t["ev"]["n_against"] == 2 and t["ev"]["refs"] and t["ev"]["first"]
    assert t["side_effects"] == {"trackr:tasks.status: open->done": 2}                    # seen in the response
    assert m["transitions"]["trackr/v1/tasks/{id}|" + PATCH + "|body.status,path.p0"]["side_effects"]
    f = ops["post_trackr/v1/tasks"]["failures"]["422 title is required"]
    assert f["n"] == 1 and f["fixes"] == {"add body.title": 1}                            # failure mode + fix
    assert ops["post_trackr/v1/tasks"]["creates"] == {"trackr:tasks": 1}
    assert ops[LIST_TASKS]["yields"]["trackr:tasks.id"] == 2 and "trackr:tasks.id" not in ops["get_trackr/v1/tasks/{id}"]["yields"]
    assert check(m)["ok"]


def test_gui_discovery_from_scratch():
    m = gui_map()
    order = next(k for k in m["resources"] if k.startswith(ORDER))
    orders = next(k for k in m["resources"] if k.startswith("gui/orders~"))
    assert m["resources"][order]["kind"] == "screen" and m["resources"][order]["parent"] == orders
    assert m["resources"][order]["ev"]["n_for"] >= 6                                      # one node for all orders
    ops = m["operations"]
    assert ops[f"click:open_order@{orders}"]["params"]["order_id"]["sources"] == {f"{orders}#rows.order_id": 6}
    assert any(o.startswith("click:open_customer@") and x["ev"]["n_for"] == 0 for o, x in ops.items())  # advertised
    assert {"order_id", "status", "customer_id", "total"} <= set(m["entities"][order]["fields"])
    cust = next(k for k in m["entities"] if k.startswith("gui/customer-{id}~"))
    assert m["relations"][f"{order}.customer_id->{cust}"]["basis"]["value_match"] >= 1
    t = m["transitions"][f"{order}|click:cancel@{order}|"]
    assert t["ev"]["n_for"] == 1 and t["side_effects"] == {f"{order}.status: open->cancelled": 1}
    save = ops[f"click:save_note@{order}"]
    assert save["requires_ops"] == {f"type:note@{order}": 1}                              # precondition from a fix
    assert save["failures"]["note is required"]["fixes"] == {f"first do type:note@{order}": 1}
    q = MapQuery(m, AutoAdapter(app="gui"))
    assert any("shown only when status in ['open']" in a for a in q.availability(f"click:cancel@{order}"))
    assert check(m)["ok"]                                                                 # same abstraction, not API-only


# ------------------------------------------------------------------------------------------------ merge / split
def test_states_merge_on_incidental_values_and_split_on_a_flag():
    m = api_map()
    item = m["resources"]["trackr/v1/tasks/{id}"]
    assert item["ev"]["n_for"] >= 9 and len(m.transitions_of("get_trackr/v1/tasks/{id}")) == 1   # merged
    states = m.states()
    assert "trackr/v1/tasks/{id}" in states                                # incidental priority / title: no split
    assert not any(k.startswith("trackr/v1/tasks/{id}[") for k in states)
    t = m["transitions"]["trackr/v1/tasks/{id}/close|" + CLOSE + "|path.p0"]
    flag, by_value, _ = m.split_of(t)
    assert flag == "status" and by_value["locked"] == "err:409 task is locked" and by_value["open"] == "ok"
    assert "trackr/v1/tasks/{id}/close[status=locked]" in states and "trackr/v1/tasks/{id}/close[status=open]" in states
    assert "trackr/v1/tasks/{id}/close" not in states
    wh = MapQuery(m).what_happens(CLOSE)["transitions"][0]
    assert wh["exceptions"]["depends_on"] == "status" and wh["exceptions"]["by_value"]["locked"].startswith("409")
    # unit: same outcome under different incidental values -> merged; mixed outcome within a value -> not a state
    assert explain_split({"priority=low": {"ok": 3}, "priority=high": {"ok": 2}}, 5) is None
    assert explain_split({"priority=low": {"ok": 2, "err:x": 2}, "priority=high": {"ok": 2, "err:x": 2}}, 8) is None
    assert explain_split({"status=a": {"ok": 2}, "status=b": {"err:x": 2}}, 4)[0] == "status"
    assert explain_split({"status=a": {"ok": 2}, "status=b": {"err:x": 1}}, 3) is None       # one odd failure
    g = gui_map()
    order = next(k for k in g["resources"] if k.startswith(ORDER))
    gs = g.states()
    assert f"{order}[status=open]" in gs and f"{order}[status=shipped]" in gs and order not in gs
    assert sum(1 for k in g["resources"] if k.startswith(ORDER)) == 1


# ------------------------------------------------------------------------------------------------ persistence
def test_persist_restart_recognise_and_plan_new_goal_on_unseen_ids(tmp_path):
    store = SMapStore(tmp_path / "smap")
    for ep, steps in api_training(0, flaky_search=True):
        assert store.merge_episode(ep, steps)["merged"]
    assert store.merge_episode("t1", api_training(0)[0][1])["merged"] is False               # idempotent
    v = json.loads((tmp_path / "smap" / "versions.jsonl").read_text().splitlines()[-1])["version"]
    assert v == 3 and not list((tmp_path / "smap").glob("*.tmp*"))
    assert cli("swm2.smap.check", str(tmp_path / "smap")).returncode == 0                    # a new process reads it
    m = SMapStore(tmp_path / "smap").load()                                                  # new objects from disk
    q = MapQuery(m)
    env = TrackrAPI(5)
    seen0 = json.dumps(m.d)
    assert not any(i in seen0 for i in list(env.tasks) + list(env.projects))                 # ids are unseen
    tid = next(t["id"] for t in env.tasks.values() if t["title"] == "Ship it Borealis")
    action, args = env.get(f"/v1/tasks/{tid}")
    loc = q.where_am_i(action, args, *env.execute(action, args))
    assert loc["recognized"] and loc["resource"] == "trackr/v1/tasks/{id}" and loc["visits"] >= 9
    assert q.where_am_i("api_fetch", {"method": "GET", "url": "https://api.trackr.test/v1/invoices"}, True, "{}") \
        ["recognized"] is False
    # the goal was never executed end to end: no past episode ran list projects -> list tasks -> close
    route = q.how_to_reach(GOAL)
    chain = [s["op"] for s in route["steps"]]
    # (audit round 2: every step was EXECUTED, but close was never observed with an id supplied by "list tasks", so
    # the composition is offered as "unverified" with that binding marked -- "known" is kept for witnessed flows)
    assert chain == ["get_trackr/v1/projects", LIST_TASKS, CLOSE] and all(s["verified"] for s in route["steps"])
    assert route["status"] == "unverified" and route["steps"][-1]["unwitnessed"] == ["path.p0"]
    assert route["steps"][1]["needs_from"] == {"have:trackr:projects.id": "get_trackr/v1/projects"}   # witnessed
    assert q.how_to_reach(LIST_TASKS)["status"] == "known"
    for ep, steps in api_training(0):
        ops = [AutoAdapter().parse(*s).op for s in steps]
        assert not all(c in ops for c in chain)
    res = navigate(TrackrAPI(5), GOAL, lambda e: e.tasks[tid]["status"] == "done", smap=m, budget=6,
                   pick={"trackr:projects": lambda r: r.get("name") == "Borealis",
                         "trackr:tasks": lambda r: r.get("title") == "Ship it Borealis"})
    assert res == {"success": True, "steps": 3, "invalid": 0, "planned_steps": 3}


# ------------------------------------------------------------------------------------------------ planning
def test_planning_respects_preconditions_prefers_reliable_and_says_unknown():
    flaky, solid = MapQuery(api_map(flaky_search=True)), MapQuery(api_map())
    r = flaky.how_to_reach(GOAL)
    ops = [s["op"] for s in r["steps"]]
    assert ops.index(LIST_TASKS) < ops.index(CLOSE)                                         # the id is fetched first
    assert "have:trackr:tasks.id" in r["steps"][-1]["needs"] and "trackr:tasks.id" in r["steps"][-1]["params"]["path.p0"]
    assert "have:trackr:projects.id" in r["steps"][1]["needs"]
    assert flaky.how_to_reach(GOAL, have=["trackr:tasks.id"])["steps"][0]["op"] == CLOSE     # already held: 1 step
    assert "get_trackr/v1/search" not in ops                                                # 1/4: unreliable
    assert any("get_trackr/v1/search" in [s["op"] for s in a["steps"]] for a in r["alternatives"])
    r2 = solid.how_to_reach(GOAL)
    assert [s["op"] for s in r2["steps"]] == ["get_trackr/v1/search", CLOSE] and r2["cost"] < r["cost"]  # cheaper
    assert r2["steps"][-1]["condition"].startswith("only when status in [") and "'open'" in r2["steps"][-1]["condition"]
    for target in ("trackr:invoices", "have:trackr:users.role", "at:trackr/v1/reports", "done:post_trackr/v1/refunds"):
        u = solid.how_to_reach(target)
        assert u["status"] == "unknown" and "steps" not in u, target                         # nothing invented
    d = solid.how_to_reach("delete_trackr/v1/tasks/{id}")                                   # documented, never run
    assert d["status"] == "unverified" and d["steps"][-1]["verified"] is False and "not guaranteed" in d["note"]
    assert solid.what_happens("delete_trackr/v1/tasks/{id}")["status"] == "unverified"
    assert solid.what_happens("post_trackr/v1/nothing")["status"] == "unknown"
    w = solid.which_operation("close a task")
    assert w["candidates"][0]["op"] == CLOSE and w["candidates"][0]["location"] == "trackr/v1/tasks/{id}/close"
    assert solid.which_operation("launch rocket")["status"] == "unknown"
    assert solid.describe("trackr:tasks")["entity"]["relations"] and solid.describe("nope")["status"] == "unknown"


# ------------------------------------------------------------------------------------------------ change
def test_changed_environment_contradiction_history_and_rerouting(tmp_path):
    store = SMapStore(tmp_path / "smap")
    for ep, steps in api_training(0):
        store.merge_episode(ep, steps)
    tkey = "trackr/v1/tasks/{id}/close|" + CLOSE + "|path.p0"
    m0 = store.load()
    before = MapQuery(m0).how_to_reach(GOAL, have=["trackr:tasks.id"])
    assert [s["op"] for s in before["steps"]] == [CLOSE] and not m0["changes"]
    c0, n_ok0 = m0.conf(m0["transitions"][tkey]), m0["transitions"][tkey]["ev"]["n_for"]
    env = TrackrAPI(3, retired_close=True)                                                  # the environment changed
    t_open = env.tid("Apollo")
    steps = run_script(env, [env.get(f"/v1/tasks/{t_open}"), env.send("POST", f"/v1/tasks/{t_open}/close")])
    assert steps[-1][2] is False
    store.merge_episode("drift1", steps)
    m1 = store.load()
    t = m1["transitions"][tkey]
    ch = [c for c in m1["changes"] if c["kind"] == "transition_regressed"]
    assert len(ch) == 1 and ch[0]["transition"] == tkey and ch[0]["ref"] == "drift1:1"
    assert m1.conf(t) < c0 == ch[0]["before"]["confidence"] and t["regressed"] and t["ev"]["version"] == 2
    assert confidence(t) <= 0.5 and ch[0]["after"]["confidence"] == m1.conf(t)
    assert t["history"] == [ch[0]["before"]] and t["history"][0]["n_ok"] == n_ok0             # history retained
    assert t["ev"]["n_for"] == n_ok0 and t["outcomes"]["ok->trackr/v1/tasks/{id}/close"]["n"] == 3  # not overwritten
    assert "transition_regressed" in (tmp_path / "smap" / "changes.jsonl").read_text()
    after = MapQuery(m1).how_to_reach(GOAL, have=["trackr:tasks.id"])
    assert [s["op"] for s in after["steps"]] == [PATCH]                                      # routes around it
    flagged = [s for a in after.get("alternatives", []) for s in a["steps"] if s["op"] == CLOSE]
    assert flagged and "contradiction" in flagged[0]["warning"]
    assert MapQuery(m1).what_happens(CLOSE)["transitions"][0]["changed"]["regressed_now"] is True
    # a known state-dependent failure (locked) is an exception, not a contradiction
    env2 = TrackrAPI(4)
    lock = env2.tid("Apollo", "locked")
    store.merge_episode("lock", run_script(env2, [env2.get(f"/v1/tasks/{lock}"), env2.send("POST", f"/v1/tasks/{lock}/close")]))
    assert len([c for c in store.load()["changes"] if c["kind"] == "transition_regressed"]) == 1
    # replan after the unexpected failure: recognises where it is and offers the other route
    a, g = env.send("POST", f"/v1/tasks/{t_open}/close")
    rp = MapQuery(m1).replan(GOAL, a, g, *env.execute(a, g), have=["trackr:tasks.id"])
    assert rp["failure"]["op"] == CLOSE and rp["route"]["steps"][0]["op"] == PATCH
    # schema change: a field every earlier response carried disappears
    m2, s = SMap(), None
    L = Learner(m2)
    for i in range(8):  # (audit round 2: in >= 5 responses, then missing from 3 consecutive ones in >= 2 episodes)
        ev = AutoAdapter().parse("api_fetch", {"method": "GET", "url": "https://api.trackr.test/v1/users/usr_1"}, True,
                                 json.dumps({"id": "usr_1", "name": "A", **({"role": "x"} if i < 5 else {})}))
        s = replay(m2, "e", [], session=s) if (s is None or i == 6) else s
        s.episode = "e" if i < 6 else "e2"
        L.observe(ev, f"e:{i}", s)
    assert [c["missing"] for c in m2["changes"] if c["kind"] == "schema_changed"] == [["role"]]
    assert m2["entities"]["trackr:users"]["fields"]["role"]["against"] == 1


# ------------------------------------------------------------------------------------------------ checker / CLIs
def test_checker_rejects_empty_predictor_only_and_incomplete_maps(tmp_path):
    bare = tmp_path / "bare"                                     # saved without recorded steps: nothing to re-derive
    SMapStore(bare).save(api_map())
    un = cli("swm2.smap.check", str(bare))
    assert un.returncode == 3 and json.loads(un.stdout)["ok"] is True and json.loads(un.stdout)["verified"] is False
    assert "content UNVERIFIED" in json.loads(un.stdout)["content"]
    good = tmp_path / "good"                                     # merged episode by episode: the store keeps a journal
    for ep, steps in api_training(0):
        SMapStore(good).merge_episode(ep, steps)
    ok = cli("swm2.smap.check", str(good))
    assert ok.returncode == 0 and json.loads(ok.stdout)["ok"] is True and json.loads(ok.stdout)["verified"] is True
    assert all(json.loads(ok.stdout)["queries"].values()) and len(json.loads(ok.stdout)["queries"]) == 6
    empty = tmp_path / "empty"
    SMapStore(empty).save(SMap())
    r = cli("swm2.smap.check", str(empty))
    assert r.returncode == 1 and "resources_visited" in json.loads(r.stdout)["missing_kinds"]
    pred = tmp_path / "wm"                                       # a predictor-only store: hypotheses over actions
    pred.mkdir()
    (pred / "hypotheses.json").write_text(json.dumps([{"when": {"action": "refund"}, "then": {"status": "error"}}]))
    (pred / "map.json").write_text(json.dumps({"hypotheses": [], "stats": {}, "transitions": []}))
    assert cli("swm2.smap.check", str(pred)).returncode == 2
    (pred / "map.json").unlink()
    assert cli("swm2.smap.check", str(pred)).returncode == 2
    for kind, field in (("relations", "relationships"), ("entities", "entity_schemas")):   # each kind is required
        m = api_map()
        m.d[kind] = {}
        assert check(m)["ok"] is False and field in check(m)["missing_kinds"]
    m = api_map()
    for o in m["operations"].values():
        o["failures"] = {}
    assert check(m)["missing_kinds"] == ["failure_modes"]
    m = api_map()                                                # a digest without transitions cannot plan
    m.d["transitions"] = {}
    assert check(m)["ok"] is False
    real = Path("/Users/beckettzahedi/Projects/agentrs/swm/results/p2_dev/acceptance/round2/A/ab_live/system/ckpt/wm")
    if real.exists():
        assert cli("swm2.smap.check", str(real)).returncode == 2


def test_build_and_inspect_cli(tmp_path):
    root = tmp_path / "system"
    (root / "episodes").mkdir(parents=True)
    for ep, steps in api_training(0):
        trace = {"episode": ep, "transitions": [{"action": a, "args": g, "ok": ok, "observation": obs}
                                                 for a, g, ok, obs in steps]}
        (root / "episodes" / f"{ep}.json").write_text(json.dumps(trace))
    b = cli("swm2.smap.build", str(root), "--out", str(tmp_path / "out"))
    assert b.returncode == 0, b.stderr
    rep = json.loads(b.stdout)
    assert rep["episodes"] == 3 and rep["transitions"] == 31 and rep["counts"] == api_map().counts()
    assert load_map(tmp_path / "out").d["episodes"] == ["t1", "t2", "t3"]
    b2 = cli("swm2.smap.build", str(root), "--out", str(tmp_path / "out"))                # rebuild: same map
    assert json.loads(b2.stdout)["counts"] == rep["counts"]
    out = cli("swm2.smap.inspect", str(tmp_path / "out"))
    assert out.returncode == 0 and "op " + CLOSE in out.stdout and "split on status" in out.stdout
    assert "relation project_id -> trackr:projects" in out.stdout and "tsk_" not in out.stdout
    assert cli("swm2.smap.build", str(tmp_path / "nothing")).returncode == 2
    assert cli("swm2.smap.inspect", str(tmp_path / "nothing")).returncode == 2
