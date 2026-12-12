"""Regression tests for the repairs after audit round 2 (results/swm3/audit2/part_smap.json, SM2-*).

1. routes: format alone never makes an id; evidence (documentation, returned values, variation); provisional
   operations and their online re-keying; a property test over generated URL families;
2. the canonical operation key (``routes.operation_key``): one function for the builder, the plugin and the controller;
3. the checker RE-DERIVES the map from the recorded steps; exit 3 without them; substance thresholds; route audit;
4. availability change point; schema change vs argument failure vs optional field;
5. query typing by the outermost FROM;
6. producer-specific value-flow bindings in the planner.
"""
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from smap_toys import api_training
from swm2.smap import MapQuery, SMap, SMapStore, replay
from swm2.smap.build import assemble, build, episode_steps, sequential
from swm2.smap.check import check, route_audit, route_valid, step_table
from swm2.smap.model import AVAIL_N, query_object
from swm2.smap.plugin import SMapPlugin
from swm2.smap.routes import (key_matches, new_routing, operation_key, operation_matches, reresolve, resolve)

SRC = str(Path(__file__).resolve().parents[3] / "src")
H = "https://api.depot.test"
REAL_SYSTEMS = {
    "round2A": Path("/Users/beckettzahedi/Projects/agentrs/swm/results/p2_dev/acceptance/round2/A/ab_live/system/episodes"),
    "R1": Path("/Users/beckettzahedi/Projects/agentrs/swm/results/p2_dev/acceptance/A/ab_live/system/episodes")}


def api(method, path, obs, ok=True, host=H, **kw):
    a = {"method": method, "url": host + path}
    for k in ("params", "body"):
        if k in kw:
            a[k] = json.dumps(kw[k])
    return ("api_fetch", a, ok, json.dumps(obs))


def docs(*routes, host=H):
    return ("api_search", {"query": "x"}, True, json.dumps({"results": [
        {"method": m, "url": host + p, "description": d} for m, p, d in routes]}))


def err(code, msg):
    return {"error": {"code": code, "message": msg}}


def fresh(*steps, ep="e"):
    m = SMap()
    replay(m, ep, list(steps))
    return m


def run(eps):
    m = SMap()
    for i, steps in enumerate(eps):
        replay(m, f"ep{i}", steps)
        m["episodes"].append(f"ep{i}")
    return m


def executed(m):
    return sorted(o for o, x in m["operations"].items() if x["ev"]["n_for"] + x["ev"]["n_against"])


def cli(*args):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True,
                          env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})


def store_with_episodes(tmp_path, name="sys", eps=None, journal_only=False):
    root = tmp_path / name
    store = SMapStore(root / "smap")
    if not journal_only:
        (root / "episodes").mkdir(parents=True)
    for ep, steps in (eps or api_training(0)):
        store.merge_episode(ep, steps)
        if not journal_only:
            (root / "episodes" / f"{ep}.json").write_text(json.dumps({"episode": ep, "transitions": [
                {"action": a, "args": g, "ok": ok, "observation": obs} for a, g, ok, obs in steps]}))
    return root


# ================================================================================================ 1. routes
@pytest.mark.parametrize("path,lit", [
    ("/v1beta1/projects", "v1beta1"), ("/v2alpha/things", "v2alpha"), ("/rest/api/3/issue", "3"),
    ("/admin/api/2024-01/orders.json", "2024-01"), ("/2010-04-01/Accounts", "2010-04-01"), ("/v1/2fa/verify", "2fa"),
    ("/v1/k8s/clusters", "k8s"), ("/v1/911", "911"), ("/v1/e2e_tests", "e2e_tests"), ("/v1/3d_models", "3d_models"),
    ("/v1/items:batchGet", "items:batchGet"), ("/orders/12345", "12345"),
    ("/files/8f14e45f-ceea-467f-a0e6-1b2c3d4e5f60", "8f14e45f-ceea-467f-a0e6-1b2c3d4e5f60"),
    ("/users/jsmith", "jsmith"), ("/deals/dl_77/notes", "dl_77")])
def test_format_alone_never_makes_a_segment_an_id(path, lit):
    r = resolve(H + path, new_routing())
    assert lit in r.route.split("/") and r.ids == [] and r.basis == []
    m = fresh(api("GET", path, {"things": []}))                       # ... nor in a map that has seen nothing else
    assert executed(m) == ["get_depot" + path]


def test_evidence_classes_documentation_returned_value_shape_next_to_evidence_and_custom_verbs():
    m = fresh(docs(("GET", "/accounts/{accountId}/envelopes", "List."), ("GET", "/accounts/search", "Search.")),
              api("GET", "/accounts/default/envelopes", {"envelopes": []}),        # (1) a documented slot
              api("GET", "/accounts/search", {"accounts": []}),                    # a documented literal stays literal
              api("GET", "/deals", {"deals": [{"id": "opp_acme"}, {"id": "17"}]}),
              api("GET", "/deals/opp_acme", {"id": "opp_acme", "stage": "won"}),   # (2) returned earlier
              api("GET", "/deals/opp_zeta", err(404, "deal not found"), ok=False),  # (3) same first token as evidence
              api("GET", "/deals/export", {"rows": []}),                           # a word next to opp_... ids: literal
              api("GET", "/deals/17", {"id": "17"}), api("GET", "/deals/99", err(404, "deal not found"), ok=False))
    assert executed(m) == ["get_depot/accounts/search", "get_depot/accounts/{id}/envelopes", "get_depot/deals",
                           "get_depot/deals/export", "get_depot/deals/{id}"]
    rt = m.routing
    assert [resolve(H + p, rt).basis for p in ("/accounts/x/envelopes", "/deals/opp_acme", "/deals/opp_new", "/deals/5")] \
        == [["doc"], ["seen"], ["prefix"], ["varies"]]
    assert m["operations"]["get_depot/deals/export"]["provisional"] is True      # may still be an id: no evidence
    assert m["operations"]["get_depot/deals/{id}"]["provisional"] is False
    assert "opp_acme" not in json.dumps(rt)                                       # hashes of returned values only
    # custom methods: ``collection/<x>:verb`` is an item verb; ``collection:verb`` under a version is a literal
    n = new_routing()
    assert resolve(H + "/v1/items/abc123:Search", n).route == "depot/v1/items/{id}:Search"
    assert resolve(H + "/v4/spreadsheets/1AbCdEf/values/Totals:append", n).route.endswith("values/{id}:append")
    assert resolve(H + "/v1/items:batchGet", n).route == "depot/v1/items:batchGet"
    # a version marker or a path prefix never opens an id position below it (no cascade)
    m2 = fresh(api("GET", "/rest/api/3/issue/PROJ-12", {"id": "10012", "key": "PROJ-12"}),
               api("GET", "/rest/api/user-search", {"users": []}), api("GET", "/rest/api/issue-types", {"types": []}))
    assert len(executed(m2)) == 3 and "get_depot/rest/api/3/issue/{id}" in executed(m2)   # PROJ-12: returned as key


def test_provisional_operations_are_rekeyed_online_with_their_evidence():
    # (a) variation: three word-like ids under a collection with the same remainder (no documentation, never returned)
    steps = [api("GET", f"/users/{u}/tasks", {"tasks": [{"id": f"t_{i}"}]}, params={"state": "open"})
             for i, u in enumerate(("jsmith", "adoe", "mkhan"))]
    m = SMap()
    replay(m, "e", steps[:2])
    assert executed(m) == ["get_depot/users/adoe/tasks", "get_depot/users/jsmith/tasks"]          # provisional
    assert all(m["operations"][o]["provisional"] for o in executed(m))
    replay(m, "e", steps[2:], start=2)
    assert executed(m) == ["get_depot/users/{id}/tasks"]
    o = m["operations"]["get_depot/users/{id}/tasks"]
    assert o["ev"]["n_for"] == 3 and sorted(o["ev"]["refs"]) == ["e:0", "e:1", "e:2"] and o["provisional"] is False
    assert o["params"]["path.p0"]["n_ok"] == 3 and set(o["params"]["path.p0"]["values"]) == {"jsmith", "adoe", "mkhan"}
    assert o["params"]["query.state"]["n_ok"] == 3 and o["yields"] == {"depot:tasks.id": 3}
    assert o["call"]["url"] == H + "/users/{p0}/tasks"
    (t,) = [t for t in m["transitions"].values() if t["op"] == "get_depot/users/{id}/tasks"]
    assert t["pattern"] == "path.p0,query.state" and t["ev"]["n_for"] == 3 and t["recent"] == "111"
    assert t["outcomes"]["ok->depot/users/{id}/tasks"]["n"] == 3
    assert sorted(m["resources"]) == ["depot/users", "depot/users/{id}", "depot/users/{id}/tasks"]   # no leftovers
    assert [x["from"] for x in m.d["rekeyed"]] == ["get_depot/users/adoe/tasks", "get_depot/users/jsmith/tasks"]
    assert check(m)["dangling_references"] == 0
    # (b) two values are not enough, and a varying LAST segment of plain words is never merged (sibling collections)
    m = fresh(*steps[:2], api("GET", "/reports/daily", {"rows": []}), api("GET", "/reports/weekly", {"rows": []}),
              api("GET", "/reports/monthly", {"rows": []}))
    assert len(executed(m)) == 5 and not any("{id}" in o for o in executed(m))
    # (c) documentation arrives later: the provisional operation moves into the documented template, failures too
    m = fresh(api("GET", "/users/me/messages", {"messages": [{"id": "m_1"}]}),
              api("GET", "/users/me/messages", err(400, "pageSize must be <= 50"), ok=False, params={"pageSize": 500}),
              api("POST", "/users/me/messages/send", {"id": "m_9"}, body={"raw": "x"}))
    assert "get_depot/users/me/messages" in executed(m)
    replay(m, "e", [docs(("GET", "/users/{userId}/messages", "List."), ("POST", "/users/{userId}/messages/send", "Send."))],
           start=3)
    assert executed(m) == ["get_depot/users/{id}/messages", "post_depot/users/{id}/messages/send"]
    g = m["operations"]["get_depot/users/{id}/messages"]
    assert (g["ev"]["n_for"], g["ev"]["n_against"], g["n_doc"]) == (1, 1, 1) and len(g["failures"]) == 1
    assert sorted(t["pattern"] for t in m["transitions"].values() if t["op"] == "get_depot/users/{id}/messages") == \
        ["path.p0", "path.p0,query.pageSize"]
    assert m.d["rekeyed"][0]["basis"] == ["doc"]
    # (d) the value is returned later (value flow): the earlier provisional call is merged, and a route to it exists
    m = fresh(api("GET", "/boards/roadmap/cards", {"cards": [{"id": "c_1"}]}),
              api("GET", "/boards", {"boards": [{"id": "roadmap"}, {"id": "ops"}]}),
              api("GET", "/boards/ops/cards", {"cards": [{"id": "c_2"}]}))
    assert executed(m) == ["get_depot/boards", "get_depot/boards/{id}/cards"]
    assert m["operations"]["get_depot/boards/{id}/cards"]["ev"]["n_for"] == 2
    assert MapQuery(m).how_to_reach("get_depot/boards/{id}/cards")["status"] == "known"
    # re-resolution is idempotent and keeps resolved slots
    assert reresolve(m.routing, "depot/boards/{id}/cards").route == "depot/boards/{id}/cards"


# ---- property test: realistic URL families
PREFIXES = ["", "/v1", "/v2beta1", "/api/v3", "/rest/api/3", "/admin/api/2024-01", "/services/data/v61.0"]
COLLECTIONS = ["users", "work_orders", "e2e_tests", "3d_models", "k8s", "2fa", "oauth2", "Accounts", "price-lists",
               "items", "365", "abc123", "a1b2c3", "line_items", "S3Buckets", "x509", "deals", "events"]
SUBS = ["tasks", "notes", "line_items", "365", "members", "e2e_runs"]


def make_id(rng, style):
    n = rng.randrange(10 ** 6)
    return {"prefixed": f"rec_{n}", "digits": str(100000 + n), "word": rng.choice("abcdefghjkmnp") + "".join(
        rng.choice("aeioulmnrst") for _ in range(6)), "mixed": f"Ab{n}Xy", "slug": f"northwind-{n}-traders",
        "uuid": f"{n:08x}-ceea-467f-a0e6-1b2c3d4e5f60", "hex": f"{n:012x}9a", "email": f"u{n}@example.com"}[style]


@pytest.mark.parametrize("seed", range(12))
def test_property_distinct_collections_never_merge_and_one_collection_never_splits_once_evidence_exists(seed):
    rng = random.Random(seed)
    prefix = rng.choice(PREFIXES)
    colls = rng.sample(COLLECTIONS, 6)
    sub = {c: rng.choice(SUBS) for c in colls}
    style = {c: rng.choice(["prefixed", "digits", "word", "mixed", "slug", "uuid", "hex", "email"]) for c in colls}
    documented = set(rng.sample(colls, 2))
    ids = {c: [make_id(rng, style[c]) for _ in range(5)] for c in colls}
    steps, label = [], []        # label: which (collection, shape) each call belongs to
    if documented:
        steps.append(docs(*[r for c in sorted(documented) for r in (
            ("GET", f"{prefix}/{c}", "List."), ("GET", f"{prefix}/{c}/{{id}}", "Read."),
            ("GET", f"{prefix}/{c}/{{id}}/{sub[c]}", "Children."), ("POST", f"{prefix}/{c}/{{id}}:archive", "Archive."))]))
        label.append(None)
    for c in colls:                                              # every collection is listed: returns 3 of its 5 ids
        steps.append(api("GET", f"{prefix}/{c}", {"records": [{"id": i} for i in ids[c][:3]]}))
        label.append((c, "list"))
    if len(colls) > 3:                                           # a custom method on a COLLECTION
        steps.append(api("POST", f"{prefix}/{colls[0]}:batchGet", {"records": []}, body={"ids": []}))
        label.append((colls[0], "batch"))
    calls = []
    for c in colls:
        for j, i in enumerate(ids[c]):                           # ids 3, 4 were never returned (given by the task)
            if j < 3 or c in documented or style[c] != "slug":
                calls.append((api("GET", f"{prefix}/{c}/{i}", {"id": i, "name": "x"}), (c, "item")))
            if j < 3 or c in documented:
                calls.append((api("GET", f"{prefix}/{c}/{i}/{sub[c]}", {"records": []}), (c, "children")))
        if c in documented:
            calls.append((api("POST", f"{prefix}/{c}/{ids[c][0]}:archive", {"id": ids[c][0]}), (c, "archive")))
    rng.shuffle(calls)
    steps += [s for s, _ in calls]
    label += [x for _, x in calls]
    for build_fn in (sequential, lambda eps, log: assemble(eps, log=log)):
        log = []
        m = build_fn([("e", steps)], log=log) if build_fn is sequential else build_fn([("e", steps)], log)
        by_label, by_op = {}, {}
        for x, lab in zip(log, label):
            if lab is not None:
                by_label.setdefault(lab, set()).add(x["op"])
                by_op.setdefault(x["op"], set()).add(lab)
        assert all(len(labs) == 1 for labs in by_op.values()), {o: sorted(x) for o, x in by_op.items() if len(x) > 1}
        assert all(len(ops) == 1 for ops in by_label.values()), {k: sorted(o) for k, o in by_label.items() if len(o) > 1}
        for (c, kind), ops in by_label.items():
            (op,) = ops
            want = {"list": f"{prefix}/{c}", "batch": f"{prefix}/{c}:batchGet", "item": f"{prefix}/{c}/{{id}}",
                    "children": f"{prefix}/{c}/{{id}}/{sub[c]}", "archive": f"{prefix}/{c}/{{id}}:archive"}[kind]
            assert op.split("_", 1)[1] == "depot" + want, (op, want)
        # the exported key is the map's id for every step (stateless, after all evidence)
        assert all(operation_key(s[0], s[1], m.routing) == x["op"] for s, x in zip(steps, log))


# ================================================================================================ 2. canonical key
def test_operation_key_is_the_single_id_function_of_builder_plugin_and_controller(tmp_path):
    d = docs(("GET", "/restapi/v2.1/accounts/{accountId}/envelopes", "list"), host="https://demo.docusign.net")
    call = api("GET", "/restapi/v2.1/accounts/default/envelopes", {"envelopes": [{"envelopeId": "env_1"}]},
               host="https://demo.docusign.net")
    m = fresh(d, call)
    op = "get_docusign/restapi/v2.1/accounts/{id}/envelopes"
    assert executed(m) == [op] and operation_key(call[0], call[1], m.routing) == op
    assert operation_matches(op, call[0], call[1], m.routing)
    assert operation_key("press", {"control": "x"}) == "press"                    # a tool step: its name
    # a consumer without the map (an adapter key, format-based) still recognises the map's operation as executed
    plain = operation_key(call[0], call[1])
    assert plain == "get_docusign/restapi/v2.1/accounts/default/envelopes" and key_matches(op, plain)
    assert operation_matches(op, call[0], call[1]) and not key_matches(op, plain.replace("get_", "post_"))
    assert not key_matches(op, "get_docusign/restapi/v2.1/accounts/default/documents")
    assert not key_matches("get_depot/v1/items", "get_depot/v2/items")           # a version marker is never a slot value
    # the plugin's overlay uses the same function with its live routing
    plug = SMapPlugin(SMapStore(tmp_path / "smap"))
    plug.view = m.copy()
    assert plug.operation_key(call[0], call[1]) == op


@pytest.mark.parametrize("name", sorted(REAL_SYSTEMS))
def test_exported_key_equals_the_map_id_for_every_recorded_step_of_the_real_systems(name):
    """SM2-K1: replay EVERY recorded step of the two real systems; ``routes.operation_key(action, args,
    map.routing)`` must give the id the builder filed the step under, offline build and online merges alike."""
    if not REAL_SYSTEMS[name].is_dir():
        pytest.skip("real system episodes absent")
    eps = [episode_steps(f) for f in sorted(REAL_SYSTEMS[name].glob("*.json"))]
    steps = {f"{ep}:{i}": st for ep, ss in eps for i, st in enumerate(ss)}
    for fn in (assemble, sequential):
        log = []
        m = fn(eps, log=log)
        assert len(log) == len(steps) > 1000
        bad = [x["ref"] for x in log if operation_key(steps[x["ref"]][0], steps[x["ref"]][1], m.routing) != x["op"]]
        assert bad == [], (fn.__name__, len(bad))
        ex = {o for o, x in m["operations"].items() if x["ev"]["n_for"] + x["ev"]["n_against"] > 0}
        assert {x["op"] for x in log if "url" in steps[x["ref"]][1]} == ex and len(ex) > 60
        assert m.counts()["operations_provisional"] == 0 and not m.d.get("rekeyed")


# ================================================================================================ 3. checker
def test_checker_rederives_content_and_rejects_scrambles_fabrications_and_forged_logs(tmp_path):
    root = store_with_episodes(tmp_path)
    ok = cli("swm2.smap.check", str(root / "smap"))
    rep = json.loads(ok.stdout)
    assert ok.returncode == 0 and rep["verified"] and rep["evidence"]["rederived"] == {
        "builder": 2, "mode": "online merges", "equal": True, "differences": 0, "by_kind": {}}
    assert rep["content"].startswith("verified: equal to the map re-derived") and rep["substance"]["episodes"] == 3

    def attack(name, fn, forge_log=True):
        r2 = store_with_episodes(tmp_path, name)
        p = r2 / "smap" / "map.json"
        d = json.loads(p.read_text())
        fn(d)
        p.write_text(json.dumps(d))
        if forge_log:                                            # the versions log is not authenticated: forge it too
            last = json.loads((r2 / "smap" / "versions.jsonl").read_text().splitlines()[-1])
            last["counts"] = SMap(d).counts()
            with open(r2 / "smap" / "versions.jsonl", "a") as f:
                f.write(json.dumps(last) + "\n")
        out = cli("swm2.smap.check", str(r2 / "smap"))
        rep = json.loads(out.stdout)
        assert out.returncode == 1 and rep["verified"] is False, (name, out.stdout[-400:])
        assert any("NOT what the builder derives" in e for e in rep["errors"]), (name, rep["errors"])
        return rep

    def rotate_destinations(d):
        res = sorted(d["resources"])
        for t in d["transitions"].values():
            for oc in t["outcomes"].values():
                if oc["ok"]:
                    oc["dst"] = res[(res.index(oc["dst"]) + 1) % len(res)]

    def fabricate(d):                                            # a delete that "ran", citing a GET's real steps
        donor = next(k for k, o in sorted(d["operations"].items()) if o["kind"] == "get" and o["ev"]["n_for"] >= 3)
        fake = "delete_" + donor.split("_", 1)[1]
        d["operations"][fake] = {**copy.deepcopy(d["operations"][donor]), "kind": "delete", "read": False}
        tk = next(k for k, t in d["transitions"].items() if t["op"] == donor)
        d["transitions"][tk.replace(donor, fake)] = {**copy.deepcopy(d["transitions"][tk]), "op": fake}

    def value_sources(d):
        for o in d["operations"].values():
            for p in o["params"].values():
                p["sources"] = {"trackr:projects.id": 9} if p["sources"] else {}
    attack("dst", rotate_destinations)
    attack("flags", lambda d: [o.update(read=not o["read"]) for o in d["operations"].values()])
    attack("sources", value_sources)
    attack("id_field", lambda d: d["entities"]["trackr:tasks"].update(id_field="status"))
    attack("counts", lambda d: [t["ev"].update(n_for=t["ev"]["n_for"] + 5) for t in d["transitions"].values()])
    attack("failures", lambda d: [o["failures"].update({"500 x": {"n": 9, "refs": [], "fixes": {"add body.z": 9},
                                                                "mentions": [], "class": "arg"}})
                                  for o in d["operations"].values()])
    attack("change", lambda d: d["changes"].append({"kind": "transition_regressed", "clock": 3, "ref": "t1:1",
                                                     "transition": next(iter(d["transitions"]))}))
    attack("avail", lambda d: next(iter(d["apps"].values())).setdefault("avail", {}).update(
        {"trackr": {"connected": 1, "unavailable": 4, "intermittent": 0, "errors": {}, "refs": []}}))
    rep = attack("fabricated", fabricate)
    assert rep["evidence"]["rederived"]["by_kind"].get("operations") and rep["evidence"]["rederived"]["by_kind"].get("transitions")
    # a documented-only operation without a documented basis
    rep = attack("doc_op", lambda d: d["operations"].update({"get_trackr/v1/ghosts": {
        **copy.deepcopy(next(o for o in d["operations"].values() if o["ev"]["n_for"] == 0)), "resource": "trackr/v1"}}))
    assert any("no documented basis" in e for e in rep["errors"])


def test_checker_without_recorded_steps_is_unverified_exit_3_and_the_journal_is_named_as_such(tmp_path):
    root = store_with_episodes(tmp_path, journal_only=True)       # no episodes directory: the store's own journal
    out = cli("swm2.smap.check", str(root / "smap"))
    rep = json.loads(out.stdout)
    assert out.returncode == 0 and rep["evidence"]["source"] == "map + versions log + store journal"
    assert "NOT an independent record" in rep["content"]
    strict = cli("swm2.smap.check", str(root / "smap"), "--require-independent")
    assert strict.returncode == 3 and "content UNVERIFIED" in json.loads(strict.stdout)["content"]
    for f in (root / "smap" / "journal").glob("*.json"):
        f.unlink()
    (root / "smap" / "journal").rmdir()
    out = cli("swm2.smap.check", str(root / "smap"))
    rep = json.loads(out.stdout)
    assert out.returncode == 3 and rep["ok"] is True and rep["verified"] is False       # plausible, never "passed"
    assert rep["content"].startswith("structure plausible, content UNVERIFIED") and "rederived" not in rep["evidence"]
    assert check(SMapStore(root / "smap").load())["verified"] is False
    # an edited journal is caught like an edited episodes directory
    r2 = store_with_episodes(tmp_path, "j2", journal_only=True)
    f = sorted((r2 / "smap" / "journal").glob("*.json"))[0]
    d = json.loads(f.read_text())
    d["transitions"] = d["transitions"][:-1]
    f.write_text(json.dumps(d))
    assert cli("swm2.smap.check", str(r2 / "smap")).returncode == 1


def test_checker_substance_thresholds_fail_a_map_padded_with_never_executed_operations(tmp_path):
    pad = docs(*[("GET", f"/v1/thing_{i}/{{id}}", f"Read thing {i}.") for i in range(300)], host="https://api.trackr.test")
    ep, steps = api_training(0)[0]
    root = store_with_episodes(tmp_path, eps=[(ep, [pad] + list(steps))])       # 1 episode, a real documentation step
    out = cli("swm2.smap.check", str(root / "smap"))
    rep = json.loads(out.stdout)
    sub = rep["substance"]
    assert out.returncode == 1 and rep["verified"] is True       # it IS the map of that episode -- and not enough of one
    assert sub["operations"] > 300 and sub["executed_share"] < 0.1 and sub["episodes"] == 1
    assert sub["thresholds"] == {"executed_share_min": 0.1, "applies_from_operations": 20,
                                 "operations_per_step_max": 10, "episodes_min": 4}
    assert sum(("were ever executed" in e) or ("per step" in e) or ("episode(s) observed" in e) for e in rep["errors"]) == 3
    good = json.loads(cli("swm2.smap.check", str(store_with_episodes(tmp_path, "good") / "smap")).stdout)
    assert good["ok"] and good["substance"]["executed_share"] >= 0.5


def test_route_audit_is_the_ordered_success_plus_value_flow_test(tmp_path):
    root = store_with_episodes(tmp_path)
    out = cli("swm2.smap.check", str(root / "smap"), "--route-audit", "40", "--seed", "7")
    ra = json.loads(out.stdout)["route_audit"]
    assert out.returncode == 0 and ra["sampled"] == ra["known_multi_step"] > 0 and ra["seed"] == 7
    assert ra["valid"] == ra["sampled"] and ra["precision"] == 1.0 and ra["invalid"] == []
    # the test itself: a composition whose edges were all executed in order, but whose value never flowed that way
    lst = lambda ids: api("GET", "/channels", {"channels": [{"id": i} for i in ids]})  # noqa: E731
    new = lambda i: api("POST", "/channels", {"id": i, "name": "n"}, body={"name": "n"})  # noqa: E731
    topic = lambda i: api("POST", f"/channels/{i}/topic", {"id": i, "topic": "t"}, body={"topic": "t"})  # noqa: E731
    log = []
    m = sequential([("a", [lst(["C_1"]), new("C_7"), topic("C_7")]), ("b", [lst(["C_2"]), new("C_8"), topic("C_8")])],
                   log=log)
    q = MapQuery(m)
    edges = {e["id"]: e for e in q.edges()}
    t_op = "post_depot/channels/{id}/topic"
    good = q.how_to_reach(t_op)
    bad = q.how_to_reach(t_op, banned=[e for e in edges if edges[e]["op"] == "post_depot/channels"])
    assert [s["op"] for s in bad["steps"]] == ["get_depot/channels", t_op] and bad["status"] == "unverified"
    table = step_table(m, log)
    assert route_valid(m, good, edges, table) == (True, True, "")
    valid, ordered, why = route_valid(m, bad, edges, table)
    assert (valid, ordered) == (False, True) and "never carried a value" in why
    never = dict(good, steps=list(reversed(good["steps"])))
    assert route_valid(m, never, edges, table)[:2] == (False, False)
    assert route_audit(m, log, 40, 7)["precision"] == 1.0        # the planner calls only the witnessed one "known"
    need = cli("swm2.smap.check", str(root / "smap"), "--route-audit", "5", "--route-audit-min", "1.01")
    assert need.returncode == 1 and "route audit" in need.stdout


# ================================================================================================ 4. failure classes
OK_T = api("GET", "/tickets", {"tickets": [{"id": "t_1", "status": "open"}]})
BAD_T = api("GET", "/tickets", err(401, "Unauthorized: token revoked"), ok=False)


def test_availability_is_a_condition_while_it_varies_and_a_change_after_a_sustained_change_point():
    n = AVAIL_N
    assert n == 3
    # interleaved: a per-episode condition of the workspace, no event however long it goes on
    m = run([[OK_T], [BAD_T], [OK_T], [BAD_T, BAD_T], [OK_T], [BAD_T], [BAD_T], [OK_T], [BAD_T]])
    assert m["changes"] == [] and m["apps"]["depot"]["avail"]["depot"]["seq"] == "cucucuucu"
    assert m.counts()["availability_conditions"] == 1
    # fewer than N available episodes before, or fewer than N unavailable after: no event
    assert run([[OK_T]] * 2 + [[BAD_T]] * 5)["changes"] == [] and run([[OK_T]] * 5 + [[BAD_T]] * 2)["changes"] == []
    # available in N episodes, then unavailable in N consecutive later ones, no return: an environment change
    m = run([[OK_T, OK_T]] * 6 + [[BAD_T, BAD_T]] * 6)
    (ch,) = m["changes"]
    assert ch["kind"] == "availability_changed" and ch["scope"] == "depot" and ch["ref"] == "ep8:0"
    assert ch["unavailable_run"] == 3 and ch["available_before"] == 6 and "consecutive" in ch["criterion"]
    r = MapQuery(m).how_to_reach("get_depot/tickets")
    assert "stopped being available" in r["steps"][0]["warning"] and r["steps"][0]["p"] <= 0.2
    assert any("STOPPED being available" in a for a in MapQuery(m).availability("get_depot/tickets"))
    # it returns: the change is closed by a second event, and the planner stops warning
    replay(m, "back", [OK_T])
    assert [c["kind"] for c in m["changes"]] == ["availability_changed", "availability_restored"]
    assert "warning" not in MapQuery(m).how_to_reach("get_depot/tickets")["steps"][0]
    # a failing first call followed by a success in the SAME episode is intermittent, never part of a run
    m = run([[OK_T]] * 3 + [[BAD_T, OK_T]] * 4)
    assert m["changes"] == [] and m["apps"]["depot"]["avail"]["depot"]["seq"] == "ccciiii"


def test_schema_change_is_distinguished_from_an_argument_failure_both_ways():
    good = lambda v="x": api("POST", "/tasks", {"id": "t_9"}, body={"name": v, "due": "2026-01-01"})  # noqa: E731
    unknown = lambda v="x": api("POST", "/tasks", err(400, "Unknown field 'name'"), ok=False,  # noqa: E731
                                body={"name": v, "due": "2026-01-01"})
    # the same argument NAMES were accepted, and are now rejected as unknown in >= 2 episodes: schema change
    m = run([[good(), good()]] * 5 + [[unknown(), unknown()]] * 5)
    (ch,) = m["changes"]
    assert ch["kind"] == "schema_changed" and ch["basis"] == "arguments" and ch["arguments"] == ["name"]
    assert ch["ref"] == "ep6:0" and ch["identical_call"] is True
    (t,) = m["transitions"].values()
    assert t["regressed"] and t["n_arg"] == 10
    assert "warning" in MapQuery(m).how_to_reach("done:post_depot/tasks")["steps"][0]
    replay(m, "fixed", [good("y")])                              # accepted again: withdrawn
    assert [c["kind"] for c in m["changes"]][1:] == ["transition_recovered", "schema_restored"] and not t["regressed"]
    # different values in the two episodes count as well; ONE episode never does
    assert [c["kind"] for c in run([[good("a")], [good("b")], [unknown("c")], [unknown("d")]])["changes"]] == ["schema_changed"]
    assert run([[good("a")], [good("b")], [unknown("c"), unknown("d"), unknown("e")]])["changes"] == []
    # NOT a schema change: the error is about the CONTENT of an argument (a query naming an unknown column) ...
    q_ok = lambda i: api("GET", "/query", {"records": [{"Id": f"a_{i}"}]}, params={"q": f"select Id from T{i}"})  # noqa: E731
    q_bad = lambda i: api("GET", "/query", err(400, f"No such column 'Foo{i}' on entity"), ok=False,  # noqa: E731
                          params={"q": f"select Foo{i} from T"})
    m = run([[q_ok(1), q_ok(2)], [q_ok(3), q_bad(1)], [q_bad(2), q_ok(4)], [q_bad(3)], [q_bad(4)]])
    assert m["changes"] == [] and not next(iter(m["transitions"].values()))["regressed"]
    # ... a validation error with other values, or an argument name that never succeeded
    v_bad = lambda v: api("POST", "/tasks", err(422, "due must be a date"), ok=False, body={"name": "x", "due": v})  # noqa: E731
    assert run([[good()], [good()], [v_bad("soon")], [v_bad("later")]])["changes"] == []
    extra = api("POST", "/tasks", err(400, "Unknown field 'colour'"), ok=False, body={"name": "x", "due": "d", "colour": "red"})
    assert run([[good()], [good()], [extra], [extra]])["changes"] == []
    # a READ identical to one that succeeded, now failing validation in two episodes: the environment changed
    same = api("GET", "/query", err(400, "Malformed request"), ok=False, params={"q": "select Id from T1"})
    assert [c["kind"] for c in run([[q_ok(1), q_ok(1)], [same], [same]])["changes"]] == ["schema_changed"]


def test_response_fields_optional_versus_consistently_lost_or_gained():
    rec = lambda i, **kw: api("GET", f"/users/usr_{i}", {"id": f"usr_{i}", "name": "A", **kw})  # noqa: E731
    lst = api("GET", "/users", {"users": [{"id": f"usr_{i}"} for i in range(30)]})
    # optional (seen sometimes): never raises, however it comes and goes
    m = run([[lst] + [rec(i, role="x") for i in range(5)], [rec(5), rec(6, role="x")], [rec(7), rec(8), rec(9, role="y")],
             [rec(10), rec(11)]])
    assert m["changes"] == []
    # consistently lost: in every one of 5 responses, then missing from 3 consecutive ones in 2 episodes
    m = run([[lst] + [rec(i, role="x") for i in range(5)], [rec(5), rec(6)], [rec(7)]])
    (ch,) = m["changes"]
    assert (ch["kind"], ch["basis"], ch["missing"], ch["added"], ch["ref"]) == ("schema_changed", "response", ["role"], [], "ep2:0")
    assert m["entities"]["depot:users"]["fields"]["role"]["against"] == 1
    replay(m, "ep3", [rec(8, role="x")])                         # it comes back: withdrawn
    assert m["changes"][-1]["kind"] == "schema_change_withdrawn" and m["changes"][-1]["fields"] == ["role"]
    # consistently gained
    m = run([[lst] + [rec(i) for i in range(5)], [rec(5, tier="a"), rec(6, tier="b")], [rec(7, tier="a")]])
    assert [(c["kind"], c["added"]) for c in m["changes"]] == [("schema_changed", ["tier"])]
    # within ONE episode, or when the records of the shape are sparse anyway: no event
    assert run([[lst] + [rec(i, role="x") for i in range(5)] + [rec(5), rec(6), rec(7)]])["changes"] == []
    sparse = [rec(i, role="x", **{f"f{j}": 1 for j in range(4) if (i + j) % 2}) for i in range(6)]
    assert run([[lst] + sparse, [rec(6), rec(7)], [rec(8)]])["changes"] == []


# ================================================================================================ 5. query typing
def test_query_object_is_the_outermost_from_with_quotes_and_parentheses_respected():
    assert query_object("SELECT Id, Name, (SELECT Id FROM Contacts) FROM Account") == "Account"
    assert query_object('SELECT Id, "from date" FROM Account WHERE Name = \'x from Lead\'') == "Account"
    assert query_object("select a from T where id in (select t_id from U)") == "T"
    assert query_object("SELECT Id FROM Account a, a.Contacts c") == "Account"
    assert query_object("select a, 'it''s from b', `from` from schema.Orders o") == "Orders"
    assert query_object("select x from (select y from Z)") is None           # a derived table names no object
    assert query_object("FIND {acme} RETURNING Account, Lead") is None and query_object("select 1") is None
    assert query_object("mail from Lead", select=False) == "Lead" and query_object("'from Lead'", select=False) is None

    def typed(q, rec):
        return fresh(api("GET", "/sobjects/Contact/C_001", {"Id": "C_001", "LastName": "x", "AccountId": "A_1"}),
                     api("GET", "/sobjects/Account/A_001", {"Id": "A_001", "Name": "x", "Industry": "y"}),
                     api("GET", "/query", {"records": [rec]}, params={"q": q}))
    m = typed("SELECT Id, Name, Industry, (SELECT Id FROM Contacts) FROM Account",
              {"Id": "A_001", "Name": "x", "Industry": "y", "Contacts": {"records": [{"Id": "C_001"}]}})
    y = m["operations"]["get_depot/query"]["yields"]
    assert "depot:Account.Id" in y and "depot:Contact.Id" not in y
    assert m["operations"]["get_depot/query"]["yields_when"]["depot:Account.Id"]["basis"] == "query:query.q"
    m = typed('SELECT Id, Name, "from date" FROM Account', {"Id": "A_001", "Name": "x", "Industry": "y"})
    assert "depot:date" not in m["entities"] and m["entities"]["depot:Account"]["via_poly"] == 1


# ================================================================================================ 6. planner bindings
def test_known_means_every_value_flow_binding_was_observed_from_that_producer():
    lst = lambda ids: api("GET", "/channels", {"channels": [{"id": i} for i in ids]})  # noqa: E731
    new = lambda i: api("POST", "/channels", {"id": i, "name": "n"}, body={"name": "n"})  # noqa: E731
    topic = lambda i: api("POST", f"/channels/{i}/topic", {"id": i, "topic": "t"}, body={"topic": "t"})  # noqa: E731
    arch = lambda i: api("POST", f"/channels/{i}/archive", {"id": i, "archived": True})  # noqa: E731
    # topic is only ever set on a channel that was just CREATED; archive on one that was LISTED
    m = run([[lst(["C_1", "C_2"]), arch("C_1"), new("C_7"), topic("C_7")],
             [lst(["C_3"]), arch("C_3"), new("C_8"), topic("C_8")]])
    q = MapQuery(m)
    t_op, a_op = "post_depot/channels/{id}/topic", "post_depot/channels/{id}/archive"
    assert m["operations"][t_op]["params"]["path.p0"]["flows"] == {"depot:channels.id": {"post_depot/channels": 2}}
    r = q.how_to_reach(t_op)
    assert r["status"] == "known" and [s["op"] for s in r["steps"]] == ["post_depot/channels", t_op]
    assert r["steps"][1]["needs"] == ["have:depot:channels.id"]
    assert r["steps"][1]["needs_from"] == {"have:depot:channels.id": "post_depot/channels"}
    r = q.how_to_reach(a_op)
    assert r["status"] == "known" and [s["op"] for s in r["steps"]] == ["get_depot/channels", a_op]
    # the cheaper producer (a read) was never observed to feed "topic": usable, but not "known"
    alt = q.how_to_reach(t_op, banned=[e["id"] for e in q.edges() if e["op"] == "post_depot/channels"])
    assert alt["status"] == "unverified" and [s["op"] for s in alt["steps"]] == ["get_depot/channels", t_op]
    assert alt["steps"][1]["verified"] is True and alt["steps"][1]["witnessed"] is False
    assert alt["steps"][1]["unwitnessed"] == ["path.p0"] and "witnessed=false" in alt["note"]
    # a value the agent already holds serves any binding
    assert q.how_to_reach(t_op, have=["depot:channels.id"])["status"] == "known"
    # one call per entity type when a polymorphic query feeds two parameters
    qy = lambda obj, i: api("GET", "/query", {"records": [{"Id": i, "Name": "n"}]}, params={"q": f"SELECT Id FROM {obj}"})  # noqa: E731
    link = lambda c, k: api("POST", "/sobjects/CampaignMember", {"id": "cm_1"}, body={"CampaignId": c, "ContactId": k})  # noqa: E731
    m = run([[api("GET", "/sobjects/Campaign/701_a", {"Id": "701_a", "Name": "n"}),
              api("GET", "/sobjects/Contact/003_a", {"Id": "003_a", "Name": "n"}),
              qy("Campaign", "701_b"), qy("Contact", "003_b"), link("701_b", "003_b")],
             [qy("Campaign", "701_c"), qy("Contact", "003_c"), link("701_c", "003_c")]])
    r = MapQuery(m).how_to_reach("post_depot/sobjects/CampaignMember")
    assert [s["op"] for s in r["steps"]] == ["get_depot/query", "get_depot/query", "post_depot/sobjects/CampaignMember"]
    assert [list(s["entity_constraint"]) for s in r["steps"][:2]] == [["depot:Campaign"], ["depot:Contact"]]
    assert r["status"] == "known"


def test_build_cli_reports_the_builder_and_legacy_stores_are_rederived_with_their_builder(tmp_path):
    root = store_with_episodes(tmp_path)
    b = cli("swm2.smap.build", str(root), "--out", str(tmp_path / "out"))
    assert b.returncode == 0 and json.loads(b.stdout)["builder"] == 2
    assert json.loads(cli("swm2.smap.check", str(tmp_path / "out"), "--episodes", str(root / "episodes")).stdout)[
        "evidence"]["rederived"]["mode"] == "offline build"
    assert build(root, tmp_path / "out2")["counts"] == json.loads(b.stdout)["counts"]              # deterministic
    # a store written by builder 1 (no "builder" key): same episodes, format-based routes, checked with ITS rules
    legacy = sequential([(ep, st) for ep, st in api_training(0)], legacy=True)
    assert legacy.legacy and "v" not in legacy.routing
    SMapStore(tmp_path / "old").save(legacy)
    out = cli("swm2.smap.check", str(tmp_path / "old"), "--episodes", str(root / "episodes"))
    rep = json.loads(out.stdout)
    assert out.returncode == 0 and rep["builder"] == 1 and rep["evidence"]["rederived"]["equal"]
    assert any("legacy map" in w for w in rep["warnings"])
    one = fresh(api("GET", "/orders/12345", {"id": "12345"}))
    old = SMap.legacy_map()
    replay(old, "e", [api("GET", "/orders/98765", err(404, "no such order"), ok=False)])
    assert "get_depot/orders/{id}" in old["operations"]          # builder 1: an id by format (SM2-R1), unchanged
    assert "get_depot/orders/{id}" in one["operations"]          # builder 2: only because the answer returned it
