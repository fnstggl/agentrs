"""E7/v3 (post-result change D6-32): C7 injections are drawn among the APPLICABLE events recorded during the run,
k per kind; a fault that E7/v2's rule would have scheduled into a dead window (agents dead, nothing applicable) is
still injected at an applicable event and detected; a kind with too few applicable events fails coverage. Pilot
seeds only."""
import json

import numpy as np
import pytest

from crucible6.evalx import proc_e7 as V2
from crucible6.evalx import proc_e7v3 as V3
from crucible6.evalx.common import Context

from test_evalx_e7_runner import fakes                         # noqa: E402  (stub jaxb; real ref + env.observe v3)


def test_choose_events_deterministic_without_replacement():
    a = V3.choose_events(100, 3, 4)
    assert a == V3.choose_events(100, 3, 4) and len(set(a)) == 3 and all(0 <= x < 100 for x in a)
    assert V3.choose_events(2, 3, 0) in ([0, 1], [1, 0])          # fewer events than k: all of them
    assert V3.choose_events(0, 3, 0) == []
    hits = np.zeros(10)
    for j in range(2000):
        for x in V3.choose_events(10, 1, j):
            hits[x] += 1
    assert hits.min() > 120                                         # roughly uniform over the events


def test_dead_window_fault_is_still_injected_at_an_applicable_event(tmp_path):
    """E7-A world (pilot seed), random controller: agents die before the end of the run, so the utterance-cost
    kinds have no applicable event late in the run. E7/v2's rule (first applicable tick >= a hash-chosen tick) can land
    in that dead window; E7/v3 draws among the recorded applicable events and injects there."""
    B = fakes()
    T = 300
    task = dict(config="E7-A", seed=V3.PILOT_SEED_BASE["E7-A"], ticks=T, raw_dir=str(tmp_path), backends=B,
                record_applicable=True)
    u = V2.unit_task(task)
    app = u["applicable"]
    kind = "utterance_charged_twice"
    ticks = [t for t, _ in app[kind]]
    assert ticks and max(ticks) < T - 1                              # a dead window exists at the end of the run
    dead = [j for j, k_ in enumerate(V2.FAULT_KINDS) if k_ in ("utterance_charged_twice", "utterance_heat_on_neighbour",
                                                               "non_energy_change_outside_cone")]
    # E7/v2's schedule for the cost kinds over a 300-tick run: 3 + hash % 150, the first applicable tick at or after it
    v2_ticks = {V2.FAULT_KINDS[j]: V2._fault_tick(u["seed_used"] + 7, j, T) for j in dead}
    in_dead = {k_: t0 for k_, t0 in v2_ticks.items() if t0 > max(t for t, _ in app[k_])}
    # E7/v3 on this unit: k injections per kind among the applicable events, each detected at its tick
    ctx = Context(raw_dir=tmp_path, procs=1, pilot=True, scale="pilot")
    rows = V3.power_controls_v3(ctx, B, V3.PLANS["pilot"], [u], [])
    required = ("utterance_charged_twice", "utterance_heat_on_neighbour", "non_energy_change_outside_cone")
    for k_ in V2.FAULT_KINDS:
        if k_ == "mark_erased_after_restore" or (k_ not in required and len(app[k_]) < 3):
            continue                                                # this one E7-A unit offers too few events
        rk = [r for r in rows if r.get("kind") == k_]
        assert len(rk) == 3 and all(r["detected"] for r in rk), (k_, rk)
        assert all(r["tick"] in {t for t, _ in app[k_]} for r in rk)
    for k_, t0 in in_dead.items():                                  # E7/v2 would have scheduled into the dead window
        assert all(r["tick"] < t0 for r in rows if r.get("kind") == k_)


def test_kind_without_enough_applicable_events_fails_coverage():
    ctx = Context(raw_dir=".", procs=1, pilot=True, scale="pilot")
    power = [{"kind": k_, "detected": True, "tick": 1} for k_ in V2.FAULT_KINDS for _ in range(3)
             if k_ != "los_blocked_delivered"]
    counts = {k_: 50 for k_ in V2.FAULT_KINDS}
    counts["los_blocked_delivered"] = 0
    power.append({"kind": "_applicable_counts", "counts": counts, "k": 3})
    c = V3.c7_criterion(ctx, power)
    assert not c["pass"] and c["per_kind"]["los_blocked_delivered"]["coverage_fail"]
    assert c["per_kind"]["symbol_altered"]["pass"]
    counts["los_blocked_delivered"] = 50
    power2 = power[:-1] + [{"kind": "los_blocked_delivered", "detected": True, "tick": 1}] * 3 + \
        [{"kind": "_applicable_counts", "counts": counts, "k": 3}]
    assert V3.c7_criterion(ctx, power2)["pass"]
    power3 = [dict(r, detected=False) if r.get("kind") == "symbol_altered" and r is power2[0] else r for r in power2]
    assert not V3.c7_criterion(ctx, power3)["pass"]                 # one undetected injection fails the kind


def test_quick_v3_run_with_stub_jaxb(tmp_path):
    ctx = Context(raw_dir=tmp_path, procs=1, pilot=True, quick=True, scale="quick")
    res = V3.run(ctx, backends=fakes())
    assert res["version"] == "E7/v3" and all(c["id"].startswith("E7v3.") for c in res["criteria"])
    bad = [(c["id"], c["value"]) for c in res["criteria"] if not c["pass"]]
    assert not bad, bad
    c7 = next(c for c in res["criteria"] if c["id"] == "E7v3.C7")
    assert all(v["injected"] >= 1 for v in c7["per_kind"].values())
    assert res["seeds"]["bases"] == V3.PILOT_SEED_BASE
    assert min(V3.SEED_BASE.values()) > max(V2.SEED_BASE.values()) + 1000          # fresh evaluation seeds
