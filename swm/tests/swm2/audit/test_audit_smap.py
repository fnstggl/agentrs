"""Independent audit of the structural map (src/swm2/smap), round 1. No LLM, no network.

Convention: a test that PASSES documents a claim verified / an attack correctly stopped; a test that FAILS today is
a real defect -- its assertion states the expected behaviour (marked ``DEFECT`` in the docstring, with severity).
Environment: ``audit_smap_env.Bunker`` (the auditor's own; topology differs from tests/swm2/smap/smap_toys.py).
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "src"
for _p in (str(SRC), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_smap_env import APP, Bunker, P, run_script, training  # noqa: E402
from swm2.smap import AutoAdapter, MapQuery, Session, SMap, SMapStore, replay  # noqa: E402
from swm2.smap.agent import navigate  # noqa: E402
from swm2.smap.check import check  # noqa: E402
from swm2.smap.model import SCHEMA, Learner  # noqa: E402

REAL = ROOT / "results" / "swm3" / "smap" / "round2A"
BACKFILL = ROOT / "results" / "swm3" / "backfill" / "system"
H = "https://api.depot.test"


def ad():
    return AutoAdapter(app=APP)


def bunker_map(key="control") -> SMap:
    m = SMap()
    for ep, steps in training(0, key):
        replay(m, ep, steps, ad())
        m["episodes"].append(ep)
    return m


def R(m, stem):
    return next(r for r in m["resources"] if r.startswith(f"{APP}/{stem}"))


def cli(*args, mod=True):
    cmd = [sys.executable, "-m", *args] if mod else [sys.executable, *args]
    return subprocess.run(cmd, capture_output=True, text=True, env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"})


def api(method, path, obs, ok=True, **kw):
    a = {"method": method, "url": H + path}
    for k in ("params", "body"):
        if k in kw:
            a[k] = json.dumps(kw[k])
    return ("api_fetch", a, ok, json.dumps(obs))


def pick_on(m):
    return {R(m, "hall-a") + "#rows": lambda r: r.get("power") == "on"}


# ================================================================================================ verified (pass)
def test_bunker_discovery_branch_cycle_dead_end_flag_split():
    m = bunker_map()
    lobby, hall_a, hall_b, gallery, archive, door, vault = (R(m, s) for s in (
        "lobby", "hall-a", "hall-b", "gallery", "archive", "door", "vault"))
    succ = {}
    for t in m["transitions"].values():
        for oc in t["outcomes"].values():
            if oc["ok"]:
                succ.setdefault(t["src"], set()).add(oc["dst"])
    assert succ[lobby] == {hall_a, hall_b}                                   # the branch
    assert gallery in succ[hall_a] and succ[gallery] == {lobby}              # the cycle lobby->hall_a->gallery->lobby
    assert archive in succ[hall_b] and archive not in succ and not m.ops_of(archive)   # the dead end
    assert "{id}" in door and not any(re.search(r"d_\d+", r) for r in m["resources"])   # no record ids in node ids
    unlock = f"press:unlock@{door}"
    t = m["transitions"][f"{door}|{unlock}|"]
    assert m.split_of(t)[:2] == ("power", {"on": "ok", "off": "err:door has no power"})
    assert f"{door}[power=on]" in m.states() and f"{door}[power=off]" in m.states()
    assert not any("weight" in s for s in m.states())                        # incidental field: no split
    q = MapQuery(m, ad())
    wh = q.what_happens(unlock)
    assert wh["transitions"][0]["exceptions"] == {"depends_on": "power", "by_value": {"off": "door has no power", "on": "ok"}}
    assert any("works when power in ['on']" in a for a in q.availability(unlock))
    assert m["operations"][f"press:ledger@{vault}"]["ev"]["n_for"] == 0      # advertised, never executed
    assert all(t["ev"]["refs"] and re.match(r"b[123]:\d+$", t["ev"]["refs"][0]) for t in m["transitions"].values())


def test_bunker_routes_cycle_dead_end_and_unknown_are_honest():
    m = bunker_map()
    q = MapQuery(m, ad())
    lobby, hall_a, gallery, archive, door, vault = (R(m, s) for s in ("lobby", "hall-a", "gallery", "archive", "door", "vault"))
    r = q.how_to_reach(vault, at=lobby)
    assert r["status"] == "known" and [s["op"].split("@")[0] for s in r["steps"]] == [
        "press:hall_a", "press:open_door", "press:unlock"]
    assert r["steps"][-1]["condition"] == "only when power in ['on']" and r["confidence"] < 0.5
    assert [s["op"].split("@")[0] for s in q.how_to_reach(lobby, at=hall_a)["steps"]] == ["press:gallery", "press:lobby"]
    out = q.how_to_reach(vault, at=archive)                                  # from the dead end nothing leads on
    assert out["status"] == "unknown" and "cannot be met" in out["reason"]
    assert q.how_to_reach("crypt", at=lobby)["status"] == "unknown"


def test_bunker_unseen_goal_is_unverified_until_executed_on_unseen_ids():
    m = bunker_map()
    lobby = R(m, "lobby")
    r = MapQuery(m, ad()).how_to_reach("press:ledger", at=lobby)
    assert r["status"] == "unverified" and "not guaranteed" in r["note"]
    assert [s["verified"] for s in r["steps"]] == [True, True, True, False] and r["steps"][-1]["p"] == 0.4
    for seed in (11, 12, 13):                                                # ids never seen in training
        env = Bunker(seed)
        assert not set(env.doors) & set(Bunker(0).doors)
        mm = m.copy()
        res = navigate(env, "press:ledger", lambda e: e.ledger_read, smap=mm, budget=6, adapter=ad(), pick=pick_on(mm))
        assert res == {"success": True, "steps": 5, "invalid": 0, "planned_steps": 5}
        assert MapQuery(mm, ad()).how_to_reach("press:ledger", at=lobby)["status"] == "known"   # learned online


def test_bunker_persistence_across_real_process_restart(tmp_path):
    store = tmp_path / "smap"
    a = cli(str(HERE / "audit_smap_env.py"), "train", str(store), mod=False)
    assert a.returncode == 0, a.stderr
    b = cli(str(HERE / "audit_smap_env.py"), "plan", str(store), "21", mod=False)
    assert b.returncode == 0, b.stderr
    ra, rb = json.loads(a.stdout), json.loads(b.stdout)
    assert ra["pid"] != rb["pid"] and rb["episodes"] == ["b1", "b2", "b3"]
    assert rb["loc"]["recognized"] is True and rb["loc"]["resource"].startswith(f"{APP}/lobby")
    assert rb["route"]["status"] == "known" and len(rb["route"]["steps"]) == 3
    assert rb["nav"] == {"success": True, "steps": 4, "invalid": 0, "planned_steps": 4}
    assert [json.loads(x)["version"] for x in (store / "versions.jsonl").read_text().splitlines()] == [1, 2, 3]
    again = SMapStore(store).merge_episode("b2", training(0)[1][1], ad())    # same episode twice: no-op
    assert again["merged"] is False and SMapStore(store).load().d["version"] == 3
    c = cli("swm2.smap.check", str(store))
    assert c.returncode == 0 and json.loads(c.stdout)["ok"] is True


def test_bunker_version_change_detected_replan_not_invented_then_relearned():
    m = bunker_map()
    door, vault, lobby = R(m, "door"), R(m, "vault"), R(m, "lobby")
    unlock, release = f"press:unlock@{door}", f"press:release@{door}"
    env = Bunker(31, version=2)                                              # unlock was renamed release
    s, L = Session(episode="v2"), Learner(m)
    script = [("look", {}), P("hall_a"), P("open_door", door_id=env.door("on")), P("unlock")]
    for i, (a, g) in enumerate(script):
        ok, obs = env.execute(a, g)
        rep = L.observe(ad().parse(a, g, ok, obs), f"v2:{i}", s)
    assert ok is False and rep.get("contradiction") is True
    ch = [c for c in m["changes"] if c["kind"] == "transition_regressed"]
    assert len(ch) == 1 and ch[0]["ref"] == "v2:3" and ch[0]["transition"] == f"{door}|{unlock}|"
    t = m["transitions"][f"{door}|{unlock}|"]
    assert t["regressed"] and t["history"] and t["outcomes"][f"ok->{vault}"]["n"] == 3      # history kept
    assert release in m["operations"] and m["operations"][release]["ev"]["n_for"] == 0       # advertised only
    q = MapQuery(m, ad())
    rp = q.replan(vault, a, g, ok, obs, session=s)
    assert rp["at"]["recognized"] and rp["failure"]["op"] == unlock
    assert rp["route"]["status"] != "known"                                  # nothing is presented as guaranteed
    assert not any(st["op"] == unlock for st in rp["route"].get("steps", []))
    ok, obs = env.execute(*P("release"))                                     # the agent tries the new control
    L.observe(ad().parse("press", {"control": "release"}, ok, obs), "v2:4", s)
    r = MapQuery(m, ad()).how_to_reach(vault, at=lobby)
    assert r["status"] == "known" and r["steps"][-1]["op"] == release
    flagged = [st for alt in r.get("alternatives", []) for st in alt["steps"] if st["op"] == unlock]
    assert all("warning" in st for st in flagged)
    env2 = Bunker(32, version=2)
    res = navigate(env2, vault, lambda e: e.screen[0] == "vault", smap=m, budget=6, adapter=ad(), pick=pick_on(m))
    assert res["success"] and res["invalid"] == 0
    # an expected state-dependent failure is NOT a change
    m2 = bunker_map()
    e3 = Bunker(33)
    replay(m2, "x", run_script(e3, [("look", {}), P("hall_a"), P("open_door", door_id=e3.door("off")), P("unlock")]), ad())
    assert not m2["changes"]


def test_checker_rejects_keys_only_and_plain_predictor_stores(tmp_path):
    def rc(name, d):
        p = tmp_path / name
        p.mkdir()
        (p / "map.json").write_text(json.dumps(d))
        return cli("swm2.smap.check", str(p)).returncode
    empty = {"schema": SCHEMA, "version": 9, "clock": 99, "episodes": ["e1"], "changes": [],
             **{k: {} for k in SMap.KINDS}}
    assert rc("keys_only", empty) == 1
    assert rc("no_schema", {k: {} for k in SMap.KINDS}) == 2
    assert rc("wm", {"schema": "swm2.wm/1", "hypotheses": [], "stats": {}, "transitions": {}, "operations": {},
                     "resources": {}, "entities": {}, "relations": {}, "apps": {}}) == 2
    assert rc("list", [1, 2]) != 0 and rc("str", "x") != 0
    p = tmp_path / "trunc"
    p.mkdir()
    (p / "map.json").write_text('{"schema": "swm2.smap/1", "resources": {')
    assert cli("swm2.smap.check", str(p)).returncode == 2
    m = bunker_map()                                                         # each representation kind is required
    for kind in ("relations", "entities", "transitions"):
        d = json.loads(m.to_json())
        d[kind] = {}
        assert check(SMap(d))["ok"] is False


def test_online_availability_k_to_k_plus_1_through_real_swmv2_step(tmp_path):
    from swm2.core import SWMConfig, SWMv2
    from swm2.core.fakes import _result
    from swm2.envs.toy import ToyShopDev

    class Exec:
        def chat(self, messages, **kw):
            user = next(m["content"] for m in messages if m["role"] == "user")
            oid = re.search(r"order (\S+?):", user).group(1)
            n = sum(1 for m in messages if m["role"] == "tool")
            script = [("map", {"query": "what_happens", "args": {"op": "get_order"}}),      # before action k
                      ("get_order", {"order_id": oid}),                                       # action k
                      ("map", {"query": "what_happens", "args": {"op": "get_order"}}),      # k+1
                      ("map", {"query": "how_to_reach", "args": {"target": "get_order"}}),
                      ("map", {"query": "describe", "args": {"name": "get_order"}})]
            return _result(calls=[script[n]]) if n < len(script) else _result("done")

    status = {}
    for online in (True, False):
        dev = ToyShopDev(n_tasks=2, seed=0)
        root = tmp_path / f"sys_{online}"
        s = SWMv2(root, SWMConfig(engine="E1", l2=False, l3_every=0, smap_learn=True, smap_plugin=True,
                                  smap_online=online), executor_llm=Exec())
        rec = s.step(dev, dev.task_refs()[0])
        tr = json.loads(Path(rec["trace_path"]).read_text())["smap"]
        assert tr["counts_at_start"]["operations"] == 0 and tr["merge"]["merged"] is True
        status[online] = [(x["query"], x["after_step"], x["status"]) for x in tr["queries"]]
        assert SMapStore(root / "smap").load()["operations"]["get_order"]["ev"]["n_for"] == 1
    assert status[True] == [("what_happens", -1, "unknown"), ("what_happens", 0, "known"),
                            ("how_to_reach", 0, "known"), ("describe", 0, "known")]
    assert status[False][1:] == [("what_happens", 0, "unknown"), ("how_to_reach", 0, "unknown"),
                                 ("describe", 0, "unknown")]


def test_data_flow_uses_only_calls_and_observations(tmp_path):
    allowed = {"swm2.envs.ab": {"normalise_route", "split_url"}, "swm2.map.l0": {"is_error", "mask_error", "id_shape", "type_name"},
               "swm2.runtime.loop": {"BasePlugin", "ToolResult", "ToolSpec"}}
    for f in sorted((SRC / "swm2" / "smap").glob("*.py")):
        tree = ast.parse(f.read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").startswith(("swm2", "swm")):
                assert n.module in allowed and {a.name for a in n.names} <= allowed[n.module], (f.name, n.module)
            if isinstance(n, ast.Import):
                assert not any(a.name.startswith(("swm", "automationbench")) for a in n.names), f.name
            if isinstance(n, ast.Attribute) and n.attr in ("world", "evaluate", "expected", "hidden", "db", "state_dict"):
                raise AssertionError(f"{f.name}:{n.lineno} touches .{n.attr}")
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "ctx" \
                    and f.name == "plugin.py":
                assert n.attr in ("transitions", "turn"), f"{f.name}:{n.lineno} ctx.{n.attr}"   # never ctx.env
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "tr" \
                    and f.name == "plugin.py":
                assert n.attr in ("action", "args", "ok", "observation", "step"), f"{f.name}:{n.lineno} tr.{n.attr}"
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr" and getattr(n.args[0], "id", "") == "task":
                assert n.args[1].value in ("id", "instruction"), f"{f.name}:{n.lineno}"
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("eval", "exec", "__import__"):
                raise AssertionError(f"{f.name}:{n.lineno}")
    # the offline builder reads nothing but transitions[].{action,args,ok,observation}
    from swm2.smap.build import build
    for name, extra in (("plain", {}), ("extra", {"feedback": {"score": 1.0}, "final": "x", "hidden_state": {"k": 1},
                                                  "instruction": "SECRET_TASK_TEXT"})):
        root = tmp_path / name
        (root / "episodes").mkdir(parents=True)
        for ep, steps in training(0):
            (root / "episodes" / f"{ep}.json").write_text(json.dumps({"episode": ep, **extra, "transitions": [
                {"action": a, "args": g, "ok": ok, "observation": obs, **({"reward": 1, "state": {"x": 1}} if extra else {})}
                for a, g, ok, obs in steps]}))
        build(root, tmp_path / f"out_{name}", env=APP)
    a, b = (json.loads((tmp_path / f"out_{n}" / "map.json").read_text()) for n in ("plain", "extra"))
    assert a == b and "SECRET_TASK_TEXT" not in json.dumps(b)


@pytest.mark.skipif(not (REAL / "map.json").exists() or not (BACKFILL / "episodes").exists(), reason="real map absent")
def test_real_map_is_reproducible_from_saved_traces_and_never_marks_unexecuted_steps_verified(tmp_path):
    from swm2.smap.build import build
    build(BACKFILL, tmp_path / "rebuild")
    real = json.loads((REAL / "map.json").read_text())
    assert json.loads((tmp_path / "rebuild" / "map.json").read_text()) == real
    m = SMap(real)
    q = MapQuery(m)
    n_unverified = 0
    for op, o in m["operations"].items():
        r = q.how_to_reach(f"done:{op}")
        executed = o["ev"]["n_for"] > 0
        for st in r.get("steps", []):
            assert st["verified"] == (m["operations"][st["op"]]["ev"]["n_for"] > 0)
        if not executed:
            assert r["status"] in ("unverified", "unknown"), op
            n_unverified += r["status"] == "unverified"
        if r["status"] == "known":
            assert all(st["verified"] for st in r["steps"])
    assert n_unverified > 100


# ================================================================================================ DEFECTS (fail today)
def test_defect_distinct_collections_are_not_merged_into_one_polymorphic_operation():
    """DEFECT (high). A collection whose NAME contains '_' or a digit is treated as a record id by the route
    normaliser, so different collections collapse into one operation / entity (``get_<app>/{id}``). Seen in the real
    map: 6 of 7 calendly operations (``get_calendly/{id}`` = scheduled_events + event_types, entity calendly:root)."""
    m = SMap()
    replay(m, "e", [api("GET", "/work_orders", {"work_orders": [{"id": "wo_1", "state": "open"}]}),
                    api("GET", "/price_lists", {"price_lists": [{"id": "pl_1", "currency": "EUR"}]})])
    executed = [o for o, x in m["operations"].items() if x["ev"]["n_for"]]
    assert len(executed) == 2, executed
    assert len(m["entities"]) == 2, sorted(m["entities"])


def test_defect_argument_dependent_failure_is_not_recorded_as_an_environment_regression():
    """DEFECT (medium). A call that fails because of the CONTENT of an argument (a query naming an unknown object)
    is logged as ``transition_regressed`` although the environment did not change and the previously working
    argument still works. Real map: 12/12 regression events are of this kind or a per-task '401 no account'; the
    final ``regressed`` flag sits on the 198-ok salesforce query edge and adds +2 cost / a warning to it."""
    good = api("GET", "/query", {"records": [{"Id": "a_1"}]}, params={"q": "select Account"})
    bad = api("GET", "/query", {"error": {"code": 400, "message": "INVALID_TYPE: Unknown object type: Foo"}}, ok=False,
              params={"q": "select Foo"})
    m = SMap()
    replay(m, "e", [good, good, good, bad, good, bad])
    assert [c["kind"] for c in m["changes"]] == []
    assert not next(iter(m["transitions"].values()))["regressed"]


def test_defect_create_is_learned_when_the_id_key_differs_in_case_between_read_and_create():
    """DEFECT (medium). ``id_field`` is fixed by the first record seen ("Id" from a GET); a later create answering
    ``{"id": ...}`` is then neither a yield nor a create. Real map: POST sobjects/Lead, /Opportunity, /Account have
    empty ``creates``/``yields`` while POST sobjects/Task, /Event (never read first) have them."""
    m = SMap()
    replay(m, "e", [api("GET", "/sobjects/Lead/L_001", {"Id": "L_001", "Status": "Open"}),
                    api("POST", "/sobjects/Lead", {"id": "L_002", "success": True}, body={"Company": "x"})])
    o = m["operations"]["post_depot/sobjects/Lead"]
    assert o["creates"] == {"depot:Lead": 1} and o["yields"]


def test_defect_child_record_is_not_labelled_as_its_parent_entity():
    """DEFECT (medium). ``POST /owners/{id}/widgets`` answering with the new widget (which carries ``owner_id`` ==
    the path id) is typed as entity ``owners``: any scalar equal to the path id triggers the "action on an item"
    rule. Real map: post_zoom/v2/users/{id}/meetings yields zoom:users.id, relation zoom:meetings.id<->zoom:users
    (same_id), and the 'known' route to a zoom user id is 'list meetings'."""
    m = SMap()
    replay(m, "e", [api("POST", "/owners/own_77/widgets", {"id": "wdg_1", "owner_id": "own_77", "name": "x"},
                        body={"name": "x"})])
    o = m["operations"]["post_depot/owners/{id}/widgets"]
    assert "depot:owners" not in o["creates"] and "depot:owners.id" not in o["yields"]
    assert "depot:widgets" in m["entities"]


def test_defect_nested_envelope_id_is_learned_as_a_yield():
    """DEFECT (medium). A response that wraps the record (``{"ok": true, "channel": {"id": ...}}``) gets no id
    field, so the operation yields / creates nothing and no route can use its result. Real map: 13 of 43 entities
    have ``id_field`` None (slack conversations.create / open / invite / setTopic, chat.postMessage, calendly)."""
    m = SMap()
    replay(m, "e", [api("POST", "/channels.create", {"ok": True, "channel": {"id": "C_123", "name": "x"}}, body={"name": "x"})])
    o = m["operations"]["post_depot/channels.create"]
    assert o["yields"] or o["creates"]


def test_defect_unknown_resource_or_operation_target_is_answered_unknown():
    """DEFECT (medium). A target that names a resource / operation which is NOT in the map falls through to
    bag-of-words matching: any shared token (here the app name) resolves it to some other operation and the answer
    is status 'known' with a route to that other thing (only ``resolved_as`` hints at the substitution)."""
    m = bunker_map()
    q = MapQuery(m, ad())
    lobby = R(m, "lobby")
    for target in (f"{APP}/crypt~0000", "press:teleport", f"press:teleport@{lobby}"):
        r = q.how_to_reach(target, at=lobby)
        assert r["status"] == "unknown", (target, r.get("goal"), r["status"])


def _ev(n=1):
    return {"n_for": n, "n_against": 0, "first": None, "last": None, "refs": ["x"], "version": 1}


def _op(app, rid, **kw):
    p = {"types": {}, "n_ok": 0, "n_err": 0, "values": {}, "bad_values": {}, "sources": {"z.z": 1}, "given": 0,
         "missing_err": 0, "allowed": [], "entity": None}
    return {"app": app, "resource": rid, "kind": "get", "label": "", "read": True, "located": False, "purpose": "",
            "doc_params": {}, "params": {"p": p}, "failures": {"e": {"n": 1, "refs": [], "fixes": {}, "mentions": []}},
            "yields": {"z.z": 1}, "creates": {}, "requires_ops": {}, "avail": {}, "resp_keys": {}, "n_doc": 0,
            "ev": _ev(), **kw}


def _tr(rid, op, n=1):
    return {"src": rid, "op": op, "pattern": "", "outcomes": {f"ok->{rid}": {"n": n, "ok": True, "dst": rid, "error": "",
            "refs": []}}, "ctx": {}, "recent": "1", "side_effects": {}, "history": [], "regressed": False,
            "ctx_drop": [], "ev": _ev(n)}


def test_defect_checker_rejects_a_hand_written_store_with_no_observation_behind_it(tmp_path):
    """DEFECT (high, checker). A 1-resource hand-written JSON (no episodes, clock 0, evidence refs pointing at
    nothing, an entity whose only field has an empty schema, a relation with an empty basis) passes
    ``python -m swm2.smap.check`` with exit 0: the checker counts keys, it never validates evidence."""
    junk = {"schema": SCHEMA, "version": 1, "clock": 0, "episodes": [], "changes": [],
            "apps": {"a": {"ev": _ev()}},
            "resources": {"a/x": {"app": "a", "kind": "collection", "label": "", "parent": None, "entity": None, "ev": _ev()}},
            "operations": {"o": _op("a", "a/x")},
            "entities": {"z": {"app": "a", "fields": {"z": {}}, "id_field": "z", "id_shapes": {}, "ev": _ev()}},
            "relations": {"r": {"src": "q", "field": "f", "dst": "w", "basis": {}, "ev": _ev(0)}},
            "transitions": {"t": _tr("a/x", "o")}}
    (tmp_path / "map.json").write_text(json.dumps(junk))
    r = cli("swm2.smap.check", str(tmp_path))
    assert r.returncode != 0, r.stdout


def test_defect_checker_rejects_a_predictor_store_dressed_with_map_keys(tmp_path):
    """DEFECT (high, checker). Per-action outcome statistics (action -> ok / error counts: a predictor, with no
    topology at all -- every 'transition' is a self-loop on a per-action pseudo resource, one per (action, arg
    pattern), no hierarchy, no episodes)
    serialised under the map's key names pass the checker with exit 0."""
    pred = {"refund": {"ok": 3, "err": 2, "error": "amount too large"}, "get_order": {"ok": 9, "err": 0}}
    d = {"schema": SCHEMA, "version": 1, "clock": 0, "episodes": [], "changes": [], "apps": {"wm": {"ev": _ev()}},
         "resources": {}, "operations": {}, "transitions": {},
         "entities": {"wm:obs": {"app": "wm", "fields": {"status": {}}, "id_field": "status", "id_shapes": {}, "ev": _ev()}},
         "relations": {"r": {"src": "wm:obs", "field": "status", "dst": "wm:obs", "basis": {}, "ev": _ev(0)}}}
    for a, st in pred.items():
        rid = f"wm/{a}"
        d["resources"][rid] = {"app": "wm", "kind": "collection", "label": a, "parent": None, "entity": None, "ev": _ev(st["ok"])}
        o = _op("wm", rid, kind="tool", label=a)
        o["params"] = {"arg.x": dict(o["params"]["p"], sources={"wm:obs.status": 1})}
        o["yields"] = {"wm:obs.status": 1}
        o["failures"] = {st["error"]: {"n": st["err"], "refs": [], "fixes": {}, "mentions": []}} if st["err"] else {}
        d["operations"][a] = o
        d["transitions"][f"{rid}|{a}|"] = _tr(rid, a, st["ok"])
        d["transitions"][f"{rid}|{a}|arg.x"] = dict(_tr(rid, a, st["ok"]), pattern="arg.x")   # stats per arg pattern
    assert all(t["src"] == oc["dst"] for t in d["transitions"].values() for oc in t["outcomes"].values())
    (tmp_path / "map.json").write_text(json.dumps(d))
    r = cli("swm2.smap.check", str(tmp_path))
    assert r.returncode != 0, r.stdout


def test_defect_route_from_a_state_known_to_fail_does_not_start_with_the_failing_step():
    """DEFECT (medium). At a door whose observed flag is power=off the map KNOWS unlock fails there (p=0.02), yet
    how_to_reach answers status 'known' with the single step 'unlock'. The planner applies the current flags to the
    whole plan, so the working route (back to hall_a, open another door, unlock) is never proposed."""
    m = bunker_map()
    door, vault = R(m, "door"), R(m, "vault")
    r = MapQuery(m, ad()).how_to_reach(vault, at=door, flags={"power": "off"})
    assert r["status"] != "known" or r["steps"][0]["op"] != f"press:unlock@{door}", r["steps"]
    assert r["status"] != "known" or r["confidence"] >= 0.1


def test_defect_route_follower_uses_the_known_flag_condition_to_choose_the_record():
    """DEFECT (medium). The map knows 'unlock works only when power=on' and the hall's rows show each door's power,
    but without a caller-supplied ``pick`` predicate the route follower opens the first listed door; when unlock
    then fails it bans the edge and stops instead of trying another door."""
    m = bunker_map()
    vault = R(m, "vault")
    seeds = [s for s in range(40, 60) if next(iter(Bunker(s).doors.values()))["power"] == "off"][:3]
    assert len(seeds) == 3
    for seed in seeds:
        env = Bunker(seed)
        res = navigate(env, vault, lambda e: e.screen[0] == "vault", smap=m.copy(), budget=10, adapter=ad())
        assert res["success"], (seed, res)


def test_defect_operation_is_reissued_with_the_argument_name_the_agent_used():
    """DEFECT (low). The screen adapter reads the control from ``control`` / ``target`` / ``id`` but stores the
    re-issuable call with the key ``control`` always, so a learned route cannot be executed in an environment whose
    tool names the argument ``target``."""
    m = bunker_map(key="target")
    assert len(m["transitions"]) == len(bunker_map()["transitions"])         # learning itself is unaffected
    vault = R(m, "vault")
    env = Bunker(5, key="target")
    res = navigate(env, vault, lambda e: e.screen[0] == "vault", smap=m, budget=8, adapter=ad(), pick=pick_on(m))
    assert res["success"] and res["invalid"] == 0, res


def test_defect_concurrent_merges_do_not_lose_an_episode(tmp_path, monkeypatch):
    """DEFECT (medium). ``merge_episode`` is load -> replay -> save with no lock; a second process merging between
    the load and the save is silently overwritten (its episode disappears from map.json although the merge
    reported merged=True). Simulated deterministically by merging episode B inside A's replay."""
    import swm2.smap.store as st
    store = SMapStore(tmp_path / "smap")
    eps = training(0)
    real_replay, fired = st.replay, []

    def racing_replay(smap, episode, steps, adapter=None, **kw):
        if not fired:
            fired.append(1)
            assert SMapStore(tmp_path / "smap").merge_episode(eps[1][0], eps[1][1], ad())["merged"] is True
        return real_replay(smap, episode, steps, adapter, **kw)
    monkeypatch.setattr(st, "replay", racing_replay)
    assert store.merge_episode(eps[0][0], eps[0][1], ad())["merged"] is True
    assert sorted(store.load()["episodes"]) == ["b1", "b2"]


@pytest.mark.skipif(not (REAL / "map.json").exists(), reason="real map absent")
def test_defect_real_map_free_text_goal_resolves_inside_the_named_service():
    """DEFECT (medium). Free-text targets are resolved by bag-of-words over operation ids with no notion of the
    service: 'delete a slack message' -> delete_gmail/.../messages/{id}; 'send an email' -> a slack lookup, although
    post_slack/api/chat.delete and post_gmail/.../messages/send are both in the map."""
    q = MapQuery(SMap(json.loads((REAL / "map.json").read_text())))
    assert "post_slack/api/chat.delete" in q.m["operations"]
    assert q.how_to_reach("delete a slack message")["goal"].startswith(("done:post_slack/", "done:delete_slack/"))
    assert "gmail" in q.how_to_reach("send an email")["goal"]


@pytest.mark.skipif(not (REAL / "map.json").exists(), reason="real map absent")
def test_defect_real_map_planner_prefers_the_198x_verified_query_over_a_once_seen_search():
    """DEFECT (medium, consequence of the false 'regressed' flag). For a salesforce record id the first route is
    get .../search (executed once) and the SOQL query edge (198 ok / 211) is demoted to an alternative."""
    q = MapQuery(SMap(json.loads((REAL / "map.json").read_text())))
    r = q.how_to_reach("have:salesforce:query.Id")
    assert r["steps"][0]["op"] == "get_salesforce/services/data/v61.0/query", [s["op"] for s in r["steps"]]
    assert "warning" not in r["steps"][0]
