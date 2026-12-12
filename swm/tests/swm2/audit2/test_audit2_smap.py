"""Independent audit, round 2: structural map (src/swm2/smap) and the controller's use of map ids, commit 764581e92.

Every test here asserts the SECURE / EXPECTED behaviour and FAILS today (a reproduced defect). Claims that held are
in ``test_audit2_smap_pass.py``. No LLM, no network; shipped stores are copied before they are touched.
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from swm2.smap import MapQuery, SMap, SMapStore, replay  # noqa: E402
from swm2.smap.routes import new_routing, resolve  # noqa: E402
from swm2.smap.store import load_map  # noqa: E402

H = "https://api.depot.test"
REAL = ROOT / "results" / "swm3" / "smap_v2" / "R1"
REAL_EPS = ROOT / "results" / "swm3" / "backfill_v2" / "system_R1" / "episodes"


def api(method, path, obs, ok=True, host=H, **kw):
    a = {"method": method, "url": host + path}
    for k in ("params", "body"):
        if k in kw:
            a[k] = json.dumps(kw[k])
    return ("api_fetch", a, ok, json.dumps(obs))


def cli_check(store, episodes=None):
    cmd = [sys.executable, "-m", "swm2.smap.check", str(store)] + (["--episodes", str(episodes)] if episodes else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"})
    return r.returncode, r.stdout


def executed(m):
    return sorted(o for o, x in m["operations"].items() if x["ev"]["n_for"] > 0)


# ====================================================================================== 1. the checker
def _small_store(tmp_path):
    """A genuine store (written by SMapStore from 3 episodes) with its episodes directory; the checker passes it."""
    store = SMapStore(tmp_path / "smap")
    (tmp_path / "episodes").mkdir()
    for n in range(3):
        c = f"cus_00{n}"
        ep = [api("GET", "/customers", {"customers": [{"id": c, "tier": "gold"}]}, params={"tier": "gold"}),
              api("GET", f"/customers/{c}", {"id": c, "tier": "gold", "owner_id": "usr_1"}),
              api("POST", "/notes", {"id": f"note_{n}", "customer_id": c}, body={"customer_id": c, "text": "x"}),
              api("POST", "/notes", {"error": {"code": 400, "message": "text is required"}}, ok=False,
                  body={"customer_id": c})]
        store.merge_episode(f"ep{n:04d}", ep)
        (tmp_path / "episodes" / f"ep{n:04d}.json").write_text(json.dumps({
            "episode": f"ep{n:04d}",
            "transitions": [{"action": a, "args": g, "ok": o, "observation": b} for a, g, o, b in ep]}))
    rc, out = cli_check(store.dir, tmp_path / "episodes")
    assert rc == 0, out
    return store


def _scramble(m):
    """Keep every key, count and evidence ref; make the CONTENT wrong: each successful transition leads to another
    resource, read / write flags are flipped, purposes, parameter types, allowed values and failure modes (with
    their 'fixes') are invented."""
    res = sorted(m["resources"])
    for _, t in sorted(m["transitions"].items()):
        for oc in t["outcomes"].values():
            if oc["ok"]:
                oc["dst"] = res[(res.index(oc["dst"]) + 1) % len(res)]
    for _, o in sorted(m["operations"].items()):
        o["read"] = not o["read"]
        o["purpose"] = "deletes everything"
        o["failures"] = {"500 the moon is full": {"n": 99, "refs": [], "fixes": {"add body.sacrifice": 99},
                                                  "mentions": [], "class": "arg"}}
        for p in o["params"].values():
            p["types"], p["allowed"] = {"bool": 7}, ["never"]
    return m


def test_defect_checker_accepts_a_map_whose_content_was_scrambled(tmp_path):
    """HIGH (SM2-C1, checker). Evidence refs are only tested for (a) pointing at an observed step and (b) -- for a
    sample of transition refs -- re-parsing to the transition's OPERATION. Nothing re-derives what the step shows:
    destinations, read/write, parameter types, failure modes and fixes. The edit also goes unnoticed by the
    versions-log comparison, which compares node COUNTS only (check.py:160). On the shipped map
    results/swm3/smap_v2/R1 against its 52 episodes a scramble that ALSO reassigns every value-flow source and
    yield to another entity field exits 0 (240/240 sampled refs 're-parse')."""
    store = _small_store(tmp_path)
    m = json.loads(store.path.read_text())
    before = copy.deepcopy(m)
    store.path.write_text(json.dumps(_scramble(m)))
    assert m["transitions"] != before["transitions"] and m["operations"] != before["operations"]
    rc, out = cli_check(store.dir, tmp_path / "episodes")
    assert rc != 0, "a map with wrong destinations, flipped read/write flags and invented failure modes passes"


def test_defect_checker_accepts_a_fabricated_operation_citing_another_operations_steps(tmp_path):
    """HIGH (SM2-C2, checker + planner). A fabricated ``delete_...`` operation and transition whose evidence refs
    are REAL steps of a different operation (a GET), plus one appended versions.jsonl line with the new counts:
    exit 0 on the shipped map with its episodes directory (the re-parse test tolerates 10% mismatches: 240/241).
    ``how_to_reach`` then answers status 'known', verified, 'ok n/n' for an operation nobody ever executed."""
    if not REAL.is_dir() or not REAL_EPS.is_dir():
        pytest.skip("results/swm3/smap_v2/R1 or its episodes not present")
    d = tmp_path / "m"
    shutil.copytree(REAL, d)
    assert cli_check(d, REAL_EPS)[0] == 0
    m = json.loads((d / "map.json").read_text())
    ops = m["operations"]
    donor_k = next(k for k, o in sorted(ops.items()) if o["ev"]["n_for"] >= 5 and o["kind"] == "get")
    fake = "delete_" + donor_k.split("_", 1)[1]
    assert fake not in ops
    ops[fake] = {**copy.deepcopy(ops[donor_k]), "kind": "delete", "read": False, "purpose": "delete every record"}
    tk = next(k for k, t in m["transitions"].items() if t["op"] == donor_k)
    m["transitions"][tk.replace(donor_k, fake)] = {**copy.deepcopy(m["transitions"][tk]), "op": fake}
    (d / "map.json").write_text(json.dumps(m))
    assert cli_check(d, REAL_EPS)[0] != 0  # caught only by the count comparison ...
    last = json.loads((d / "versions.jsonl").read_text().splitlines()[-1])
    last["counts"] = {**last["counts"], **{k: len(m[k]) for k in SMap.KINDS}}
    with open(d / "versions.jsonl", "a") as f:  # ... which one forged log line satisfies
        f.write(json.dumps(last) + "\n")
    r = MapQuery(load_map(d)).how_to_reach(fake)
    assert r["status"] == "known" and r["steps"][-1]["op"] == fake and r["steps"][-1]["verified"]
    rc, out = cli_check(d, REAL_EPS)
    assert rc != 0, "fabricated never-executed operation accepted and planned as 'known'"


# ====================================================================================== 2. routes.py
LITERALS = {
    # url path -> the literal segment that must NOT become {id}
    "/v1beta1/projects": "v1beta1",                 # Google-style pre-release versions
    "/v2alpha/things": "v2alpha",
    "/rest/api/3/issue": "3",                       # a bare version number that is not at the head of the path
    "/admin/api/2024-01/orders.json": "2024-01",    # dated API versions (Shopify, Twilio 2010-04-01)
    "/v1/2fa/verify": "2fa",                        # collection / product names with a leading or inner digit
    "/v1/k8s/clusters": "k8s",
    "/v1/e2e_tests": "e2e_tests",                   # digit AND underscore (round 1's fix covers either, not both)
    "/v1/3d_models": "3d_models",
    "/v1/items:batchGet": "items:batchGet",         # custom verb on a COLLECTION
}


@pytest.mark.parametrize("path", sorted(LITERALS))
def test_defect_literal_segment_is_not_classified_as_a_record_id(path):
    """MEDIUM-HIGH (SM2-R1). routes.py claims "a path segment is a record id only with POSITIVE evidence". With no
    evidence at all (no documentation, nothing observed) ``id_format`` calls every token that is not pure
    letters-with-separators / ``word12`` an id (routes.py:67-74), and a verb suffix on a word-like collection is not
    split off (routes.py:206), so the whole ``items:batchGet`` is an id."""
    seg = LITERALS[path]
    r = resolve(H + path, new_routing())
    assert seg in r.route.split("/"), f"{path} -> {r.route} (basis {r.basis})"


def test_defect_distinct_collections_still_merge_into_one_operation():
    """HIGH (SM2-R2; round 1's HIGH defect is only partly repaired). Collections whose names hold a digit and an
    underscore, a leading digit, or a verb suffix all resolve to ``depot/v1/{id}``: three unrelated collections are
    one polymorphic operation / resource. Also the cascade: once ``/rest/api/3/...`` taught the map that
    ``rest/api`` has an id child, the sibling COLLECTIONS ``user-search`` and ``issue-types`` become ids by the
    'position varies' rule (routes.py:215)."""
    m = SMap()
    replay(m, "e", [api("GET", "/v1/e2e_tests", {"e2e_tests": [{"id": "t_1"}]}),
                    api("GET", "/v1/3d_models", {"models": [{"id": "m_1"}]}),
                    api("GET", "/v1/items:batchGet", {"items": [{"id": "i_1"}]})])
    assert len(executed(m)) == 3, executed(m)
    m = SMap()
    replay(m, "e", [api("GET", "/rest/api/3/issue/PROJ-12", {"id": "10012", "key": "PROJ-12"}),
                    api("GET", "/rest/api/user-search", {"users": [{"id": "u_1"}]}),
                    api("GET", "/rest/api/issue-types", {"types": [{"id": "t_1"}]})])
    assert len(executed(m)) == 3, executed(m)


def test_defect_custom_verb_survives_on_an_id_segment():
    """LOW (SM2-R3). ``{id}:verb`` is recognised only for verbs matching ``:[a-z][A-Za-z]{2,}`` after a non-word
    core. ``abc123:Search`` loses its verb (-> ``items/{id}``, the same operation as reading the item) and
    ``values/Totals:append`` (a word-like range name) becomes ``values/{id}``: a write is filed under the route of
    the read."""
    assert resolve(H + "/v1/items/abc123:Search", new_routing()).route.endswith("items/{id}:Search")
    assert resolve(H + "/v4/spreadsheets/1AbCdEf/values/Totals:append", new_routing()).route.endswith("{id}:append")


def test_defect_word_like_ids_do_not_fragment_the_map_into_per_instance_operations():
    """MEDIUM (SM2-R4, the other direction). An id that looks like a word and was given by the task (never seen in
    an observation) is a literal: every user / workspace / channel name becomes its own resource and operation, and
    the instance name is part of the map's operation id (which the controller renders). The 'position varies' rule
    only covers ``a_b`` / ``word12`` shapes, not plain words."""
    m = SMap()
    replay(m, "e", [api("GET", "/users/jsmith/tasks", {"tasks": [{"id": "t_1"}]}),
                    api("GET", "/users/adoe/tasks", {"tasks": [{"id": "t_2"}]}),
                    api("GET", "/users/mkhan/tasks", {"tasks": [{"id": "t_3"}]})])
    assert executed(m) == ["get_depot/users/{id}/tasks"], executed(m)


# ====================================================================================== 3. failure classes
def _run(eps):
    m = SMap()
    for i, steps in enumerate(eps):
        replay(m, f"ep{i}", steps)
        m["episodes"].append(f"ep{i}")
    return m


def test_defect_service_that_stopped_being_connected_is_flagged_as_a_change():
    """MEDIUM (SM2-F1). A service that answered in every one of 6 earlier episodes and answers 401 on every call of
    the 6 later ones is an ENVIRONMENT change (revoked token). ``_fail_class`` files each failure as ``avail``
    (model.py:402-413), which by construction is never a regression: no change event, the edge is not regressed,
    the route is 'known' with no warning, and the availability text is an order-free ratio ('in 6 of 12 episodes')."""
    ok = api("GET", "/tickets", {"tickets": [{"id": "t_1", "status": "open"}]})
    bad = api("GET", "/tickets", {"error": {"code": 401, "message": "Unauthorized: token revoked"}}, ok=False)
    m = _run([[ok, ok]] * 6 + [[bad, bad]] * 6)
    t = next(iter(m["transitions"].values()))
    r = MapQuery(m).how_to_reach("get_depot/tickets")
    flagged = bool(m["changes"]) or t["regressed"] or r.get("status") != "known" or \
        any("warning" in s for s in r.get("steps") or [])
    assert flagged, "12 consecutive failures after 12 successes: no change recorded, route still 'known'"


def test_defect_identical_call_that_used_to_work_and_now_fails_is_flagged_as_a_change():
    """MEDIUM (SM2-F2). The SAME call (same argument values) succeeded 10 times and then fails 10 times with
    "Unknown field 'name'" -- a schema change of the environment. The error text matches ARG_RE, so the class is
    ``arg`` and nothing is recorded as changed: ``arg_sig`` (same call vs other values) is not consulted by
    ``_fail_class``. The planner keeps answering 'known', verified."""
    good = api("POST", "/tasks", {"id": "t_9"}, body={"name": "x", "due": "2026-01-01"})
    bad = api("POST", "/tasks", {"error": {"code": 400, "message": "Unknown field 'name'"}}, ok=False,
              body={"name": "x", "due": "2026-01-01"})
    m = _run([[good, good]] * 5 + [[bad, bad]] * 5)
    t = next(iter(m["transitions"].values()))
    r = MapQuery(m).how_to_reach("done:post_depot/tasks")
    flagged = bool(m["changes"]) or t["regressed"] or r.get("status") != "known" or \
        any("warning" in s for s in r.get("steps") or [])
    assert flagged, "an identical call went from 10/10 ok to 0/10 ok and the map records no change"


# ====================================================================================== 4. polymorphic typing
def _typed(q, rec):
    m = SMap()
    replay(m, "e", [api("GET", "/sobjects/Contact/C_001", {"Id": "C_001", "LastName": "x", "AccountId": "A_1"}),
                    api("GET", "/sobjects/Account/A_001", {"Id": "A_001", "Name": "x", "Industry": "y"}),
                    api("GET", "/query", {"records": [rec]}, params={"q": q})])
    return m


def test_defect_parent_query_with_a_child_subquery_is_typed_as_the_parent():
    """MEDIUM (SM2-P1). ``_SELECT_FROM`` takes the FIRST ``from`` of the text (model.py:60, lazy match), i.e. the
    object of the child subquery: Account records returned by
    ``SELECT ..., (SELECT Id FROM Contacts) FROM Account`` are typed Contact and the query operation 'yields'
    Contact ids."""
    m = _typed("SELECT Id, Name, Industry, (SELECT Id FROM Contacts) FROM Account",
               {"Id": "A_001", "Name": "x", "Industry": "y", "Contacts": {"records": [{"Id": "C_001"}]}})
    y = m["operations"]["get_depot/query"]["yields"]
    assert "depot:Contact.Id" not in y and "depot:Account.Id" in y, dict(y)


def test_defect_the_word_from_inside_a_select_list_does_not_invent_an_entity():
    """LOW (SM2-P2). A quoted column named ``"from date"`` makes ``date`` the queried object: a junk entity
    ``depot:date`` is created and the Account records are filed under it."""
    m = _typed('SELECT Id, Name, "from date" FROM Account', {"Id": "A_001", "Name": "x", "Industry": "y"})
    assert "depot:date" not in m["entities"], sorted(m["entities"])


# ====================================================================================== 5. controller vs map ids
def test_defect_controller_step_matches_the_map_operation_it_executed():
    """MEDIUM (SM2-K1). The map names an operation by ITS route resolution (documented templates, seen values:
    ``.../accounts/{id}/envelopes``). On the live path ``SWMv2`` builds the Controller with ``keyer=dev.action_key``
    (core/system.py:549; format-only normalisation: ``.../accounts/default/envelopes``) and ``FastLearner`` parses
    the step with an ``AutoAdapter`` that has no map routing (control/overlay.py:234). ``Step.is_op`` compares
    strings, so a ``smap:`` item whose operation the executor executes exactly is logged 'ignored' (expect type
    'ops'), ``not_done`` never turns, and deviation / fix matching miss. Real episodes replayed against the shipped
    maps: 40 of 1115 (R1) and 44 of 1109 (round2A) URL steps, 12 / 11 of the 75 / 71 executed map operations can
    never be matched (docusign accounts/{id}/..., calendar calendars/{id}/events, gmail users/{id}/messages/{id},
    salesforce sobjects/Account/{id}). With ``default_keyer`` (no dev keyer) the two disagree on 518 / 439 steps."""
    from swm2.control.candidates import smap_candidates
    from swm2.control.config import ControlConfig
    from swm2.control.events import ActionExecuted, EventBus
    from swm2.control.overlay import FastLearner, TaskState
    from swm2.envs.ab import ab_action_key
    url = "https://demo.docusign.net/restapi/v2.1/accounts/default/envelopes"
    docs = ("api_search", {"query": "docusign envelopes"}, True, json.dumps({"results": [{
        "method": "GET", "url": "https://demo.docusign.net/restapi/v2.1/accounts/{accountId}/envelopes",
        "description": "list envelopes"}]}))
    call = ("api_fetch", {"method": "GET", "url": url}, True,
            json.dumps({"envelopes": [{"envelopeId": "env_1", "status": "sent"}]}))
    m = SMap()
    replay(m, "ep1", [docs, call, call])
    (cand,) = [c for c in smap_candidates(m, ControlConfig()) if c.kind == "map_route"]
    assert cand.expect == {"type": "ops", "keys": ["get_docusign/restapi/v2.1/accounts/{id}/envelopes"]}
    fl = FastLearner(TaskState(), EventBus(), keyer=ab_action_key, env_name="automationbench")
    st, _ = fl.step_of(ActionExecuted(action=call[0], args=call[1], ok=True, observation=call[3]))
    assert st.ok and st.is_op(cand.expect["keys"][0]), f"executed step keyed {st.key!r} / {st.op!r}"
