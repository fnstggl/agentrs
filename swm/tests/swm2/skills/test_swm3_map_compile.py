"""Map-informed gather compilation (``swm2.skills.compile.mine_gather(smap=...)``, ``SWMConfig.skills_map_compile``).
Scripted traces and the casework toy only -- MECHANICS.

* the flow source of an argument is the read the MAP has seen supplying it (relation / value-flow edges over every
  episode), not the earliest read that happens to hold the same value in the mined traces;
* a leaf lookup with no edge out of it in the map, which >= DROP_MIN_WITHOUT instances went without at no cost in
  score, is left out; with fewer such instances, a worse outcome without it, or an edge out of it, it stays;
* without a map the miner's output is what it was (no ``map`` key, same specs);
* end to end on the casework toy with the flag on: the gather skill is admitted through the UNCHANGED ladder (L2 on
  >= record.L2_MIN_INSTANCES other real instances, replay path, compiled provenance), and everything it returns is
  an observation it made in that run.

    PYTHONPATH=src python -m pytest tests/swm2/skills/test_swm3_map_compile.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thick_toy as T  # noqa: E402
from swm3_backends import needs_executor  # noqa: E402

from swm2.skills import compile as C  # noqa: E402
from swm2.skills import record as R  # noqa: E402
from swm2.skills.capture import Trace, TraceStep  # noqa: E402
from swm2.smap import SMap, replay  # noqa: E402

READS = ("get_ticket", "get_order", "get_customer", "get_shipping")


class Adapter:
    def catalogue(self):
        return SimpleNamespace(entries=[SimpleNamespace(id=f"tool:{n}", is_read=True) for n in READS]
                               + [SimpleNamespace(id="tool:resolve", is_read=False)])

    def is_write(self, name, args):
        return name == "resolve"


def episode(i: int, *, watcher_is_customer: bool = True, shipping: bool = False, ok: bool = True):
    """One request: ticket -> order -> customer (-> shipping) -> resolve. The ticket ALSO holds a watcher id, which
    in some requests happens to be the customer."""
    cus, wat = f"cus_{40 + i}", (f"cus_{40 + i}" if watcher_is_customer else f"cus_{90 + i}")
    steps = [("get_ticket", {"ticket_id": f"tkt_{100 + i}"},
              {"ticket_id": f"tkt_{100 + i}", "watcher_id": wat, "order_id": f"ord_{500 + i}"}),
             ("get_order", {"order_id": f"ord_{500 + i}"}, {"id": f"ord_{500 + i}", "customer_id": cus, "total": 10 + i}),
             ("get_customer", {"customer_id": cus}, {"id": cus, "tier": "gold" if i % 2 else "basic"})]
    if shipping:
        steps.append(("get_shipping", {"order_id": f"ord_{500 + i}"}, {"carrier": "ups", "eta_days": 2 + i}))
    steps.append(("resolve", {"ticket_id": f"tkt_{100 + i}", "outcome": "refund"}, {"ok": True}))
    return f"Handle ticket tkt_{100 + i}.", steps, ok


def trace(i: int, **kw) -> Trace:
    instr, steps, ok = episode(i, **kw)
    return Trace(f"tr{i}", "env", f"inst{i}", instr,
                 [TraceStep(n, a, dict(g), True, json.dumps(o)) for n, (a, g, o) in enumerate(steps)],
                 outcome={"success": ok, "score": 1.0 if ok else 0.0})


def build_map(eps) -> SMap:
    m = SMap()
    for n, (instr, steps, ok) in enumerate(eps):
        replay(m, f"m{n}", [(a, dict(g), True, json.dumps(o)) for a, g, o in steps])
    return m


def spec_of(traces, smap=None):
    out = C.mine_gather(traces, Adapter(), **({"smap": smap} if smap is not None else {}))
    assert len(out) == 1
    return out[0]


def src_of(g, op):
    r = next(r for r in g["spec"]["reads"] if r["op"] == op)
    a = next(iter(r["args"].values()))
    return next(x["op"] for x in [{"id": "r0", "op": g["spec"]["root"]["op"]}] + g["spec"]["reads"]
                if x["id"] == a["from"]), a["field"]


# ---------------------------------------------------------------------------------------------- flow sources
def test_flow_source_comes_from_the_map_not_from_the_order_of_one_trace():
    traces = [trace(i) for i in range(4)]                      # in the mined traces the watcher IS the customer
    plain = spec_of(traces)
    assert "map" not in plain and src_of(plain, "get_customer") == ("get_ticket", "watcher_id")   # earliest holder
    # the map has seen more: requests where the watcher is someone else, and the customer looked up is the order's
    m = build_map([episode(i) for i in range(4)] + [episode(10 + i, watcher_is_customer=False) for i in range(4)])
    assert C.map_flow_support(m, "get_order", "customer_id", "get_customer", "customer_id") == 8
    assert C.map_flow_support(m, "get_ticket", "watcher_id", "get_customer", "customer_id") == 4
    informed = spec_of(traces, m)
    assert src_of(informed, "get_customer") == ("get_order", "customer_id")
    fl = [x for x in informed["map"]["flows"] if x["op"] == "get_customer"]
    assert fl and all(x["rebound"] and x["from"] == "get_order" and x["map_support"] == 8 for x in fl)
    assert C.check_spec(informed["spec"]) == [] and "get_customer" in C.render(C.GATHER, informed["spec"])
    # an empty map decides nothing: the earliest holder, as without one
    assert src_of(spec_of(traces, SMap()), "get_customer") == ("get_ticket", "watcher_id")


# ---------------------------------------------------------------------------------------------- dropped lookups
def test_a_leaf_lookup_the_unit_does_not_need_is_left_out_only_with_the_evidence():
    with_s = [trace(i, shipping=True) for i in range(3)]
    without = [trace(10 + i) for i in range(3)]
    m = build_map([episode(i, shipping=True) for i in range(3)] + [episode(10 + i) for i in range(3)])
    assert C.map_feeds(m, "get_shipping") == 0 and C.map_feeds(m, "get_order") > 0
    plain = spec_of(with_s + without)
    assert "get_shipping" in {r["op"] for r in plain["spec"]["reads"]} and len(plain["exact"]) == 3
    g = spec_of(with_s + without, m)
    assert "get_shipping" not in {r["op"] for r in g["spec"]["reads"]} and len(g["exact"]) == 6
    d = g["map"]["dropped"]
    assert [x["op"] for x in d] == ["get_shipping"] and d[0]["n_with"] == 3 and d[0]["n_without"] == 3
    assert d[0]["ok_without"] >= d[0]["ok_with"] and d[0]["map_edges_out"] == 0
    code = C.render(C.GATHER, g["spec"])
    assert "get_shipping" not in code and "shipping" not in C.doc_of(g["spec"])     # it reports nothing about it
    # too few instances went without it: it stays
    few = spec_of(with_s + without[:2], m)
    assert "get_shipping" in {r["op"] for r in few["spec"]["reads"]} and few["map"]["dropped"] == []
    # the instances without it scored worse: it stays
    worse = spec_of(with_s + [trace(10 + i, ok=(i == 0)) for i in range(3)], m)
    assert "get_shipping" in {r["op"] for r in worse["spec"]["reads"]}
    # a lookup something reads from, or that the map shows feeding another operation, is never a candidate
    assert {"get_order", "get_customer"} <= {r["op"] for r in g["spec"]["reads"]}


def test_a_lookup_of_one_sub_kind_is_not_dropped_because_other_sub_kinds_lack_its_field():
    """Regression (found on the casework toy): requests WITHOUT the source field never could make the lookup."""
    def sub(i, merchant):
        root = {"case_id": f"cas_{100 + i}", "amount": 5 + i, **({"merchant_id": f"mer_{300 + i}"} if merchant else {})}
        steps = [TraceStep(0, "get_ticket", {"ticket_id": f"tkt_{100 + i}"}, True,
                           json.dumps({"ticket_id": f"tkt_{100 + i}", **root}))]
        if merchant:
            steps.append(TraceStep(1, "get_shipping", {"order_id": f"mer_{300 + i}"}, True,
                                   json.dumps({"carrier": "ups", "eta_days": i})))
        steps.append(TraceStep(len(steps), "resolve", {"ticket_id": f"tkt_{100 + i}"}, True, "{}"))
        return Trace(f"s{i}", "env", f"sub{i}", f"Handle ticket tkt_{100 + i}.", steps, outcome={"success": True})
    traces = [sub(i, True) for i in range(3)] + [sub(10 + i, False) for i in range(4)]
    m = SMap()
    for t in traces:
        replay(m, t.trace_id, [(x.action, x.args, x.ok, x.obs) for x in t.steps])
    assert C.map_feeds(m, "get_shipping") == 0
    g = spec_of(traces, m)
    assert [r["op"] for r in g["spec"]["reads"]] == ["get_shipping"] and g["map"]["dropped"] == []
    assert g["spec"] == spec_of(traces)["spec"]


def test_without_a_map_the_miner_is_unchanged():
    traces = [trace(i, shipping=(i < 3)) for i in range(6)]
    a = C.mine_gather(traces, Adapter())
    b = C.mine_gather(traces, Adapter(), smap=None)
    assert a == b and all("map" not in g for g in a)
    assert R.L2_MIN_INSTANCES == 2 and C.DROP_MIN_WITHOUT == 3


# ---------------------------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("mapc") / "sys"
    dev = T.CaseDev(T.refs(14))
    swm = T.case_system(root, dev, smap_learn=True, skills_map_compile=True)
    recs = swm.run_stream(dev, dev.task_refs(), stream="cw")
    yield {"swm": swm, "dev": dev, "recs": recs, "root": root}
    swm.close()


@needs_executor
def test_map_compiled_gather_passes_the_unchanged_ladder_and_reports_only_what_it_read(run):
    swm = run["swm"]
    lib = swm.skills.library
    rec = lib.get("gather_case")
    assert swm.skills.kit.map_compile is not None and (run["root"] / "smap" / "map.json").exists()
    assert rec.meta["map_informed"] is not None and set(rec.meta["map_informed"]) == {"dropped", "flows"}
    # the lookups of the sub-kinds (merchant for card cases, payee for transfers) are still made by the skill
    spec = rec.meta["compiled"]["spec"]
    assert {r["op"] for r in spec["reads"]} >= {"get_account_details", "get_merchant_details", "get_payee_details"}
    assert rec.meta["map_informed"]["dropped"] == []
    # admission, unchanged: compiled provenance (code = render(spec)), the whole ladder, L2 on >= 2 OTHER instances
    assert rec.status in ("admitted_L2", "trusted") and not lib.status_errors(rec)
    assert rec.provenance.kind == "compiled" and rec.provenance.transform == C.GATHER
    assert C.render(C.GATHER, rec.meta["compiled"]["spec"]).strip() == rec.code.strip()
    by_id = {c.case_id: c for c in rec.regression_cases}
    l2 = [e for e in rec.evidence if e.level == "L2" and e.verdict == "pass" and e.case in by_id]
    src = {c.instance_ref for c in rec.regression_cases if c.level == "L1"}
    assert len({by_id[e.case].instance_ref for e in l2} - src) >= R.L2_MIN_INSTANCES
    assert any(e.level == "C" and e.verdict == "pass" for e in rec.evidence)
    assert rec.meta["read_only"] and not rec.writes()
    # no fabricated observation: on every L2 instance, each value it returns is the answer of a read it made in
    # THAT run, and each read it made is one the instance's own trace shows with the same answer
    val = swm.skills.validator
    for case in [c for c in rec.regression_cases if c.level == "L2"]:
        run_, log = val.run_raw(rec, case.instance_ref, case.args, {rec.name: rec.code})
        assert run_.ok and all(not e.get("write") for e in log)
        made = {C.request_id(e["action"], e["args"]): C.obs_digest(e["obs"]) for e in log}
        want = {C.request_id(e["op"], e["args"]): e["sha"] for e in case.expected_reads}
        assert made and all(want.get(k) == v for k, v in made.items())
        assert sorted(C.obs_digest(v) for v in run_.result.values()) == sorted(made.values())
    # the skill is used afterwards as before
    assert any(r["skills"].get("skill_calls", 0) > 0 or r["skills"]["own_actions"] <= 3 for r in run["recs"][-3:])
