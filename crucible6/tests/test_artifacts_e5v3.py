"""D6-21 primary functionality verdict (placebo-distribution test over outcome totals) and the E5/v3 procedure
machinery. Fixtures and the PROTOTYPE backend only: no E5/v3 outcome is computed on a registered designed variant
before registration."""
import copy

import numpy as np
import pytest

from crucible6.artifacts import probe as pr
from crucible6.artifacts import ref_backend
from crucible6.artifacts.trackd import evaluate as ev
from crucible6.artifacts.trackd.design import MachineLayout
from crucible6.gen.handmade import set_bond

pytest.importorskip("crucible6.ref.step2")


def _field_state(lay, s=2, H=24, W=32):
    st = {"cell_bond": np.zeros((H, W, 2), np.int32), "cell_matter": np.ones((H, W, 6), np.int32),
          "cell_heat": np.zeros((H, W), np.int32), "cell_mark": np.zeros((H, W), np.int32)}
    comp = lay.wire + lay.chamber
    for a, b in zip(comp, comp[1:]):
        set_bond(st, a, b, s)
    for row in lay.inert_region_rows:
        for a, b in zip(row, row[1:]):
            set_bond(st, a, b, s)
    return st


def _mask(cells, H=24, W=32):
    M = np.zeros((H, W), bool)
    for c in cells:
        M[tuple(c)] = True
    return M


def test_matched_windows_give_exactly_ten_translates_for_the_composite_and_the_chamber():
    lay = MachineLayout()
    st = _field_state(lay)
    region = _mask(lay.inert_region)
    Fc = _mask(lay.wire + lay.chamber)
    win = pr.matched_placebo_windows(st, Fc, region, 20, d_max=2)
    assert len(win) == 10
    for P in win:
        assert P.sum() == 9 and not (P & Fc).any() and pr._internal_bonds(st, P) == [2] * 8
    Fch = _mask(lay.chamber)
    set_bond(st, lay.wire[-1], lay.chamber[0], 0)               # the chamber alone (E3 checkpoint)
    for a, b in zip(lay.wire, lay.wire[1:]):
        set_bond(st, a, b, 0)
    win2 = pr.matched_placebo_windows(st, Fch, region, 20, d_max=2)
    assert len(win2) == 10 and all(P.sum() == 2 and pr._internal_bonds(st, P) == [2] for P in win2)
    st3 = copy.deepcopy(st)
    st3["cell_bond"][lay.inert_region_rows[0][9][0], lay.inert_region_rows[0][9][1], 0] = 1   # weaker bond under C1
    assert len(pr.matched_placebo_windows(st3, Fch, region, 20, d_max=2)) < 10


@pytest.fixture(scope="module")
def machine_with_field():
    """Probe fixture (12x16, not a registered variant): wire + chamber + a bonded inert G field below, by edits."""
    from crucible6.artifacts.trackd.worlds import E, G, X, Y, designed_world
    cfg, params, state, _ = designed_world("base", H=12, W=16)
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    s["cell_matter"][:] = 0
    wire, chamber = [(5, x) for x in range(3, 8)], [(5, 8), (5, 9)]
    for c in wire:
        s["cell_matter"][c][E] = 1
    for c in chamber:
        s["cell_matter"][c][[E, X, Y]] = (1, 6, 6)
    for a, b in zip(wire + chamber, (wire + chamber)[1:]):
        set_bond(s, a, b, 2)
    rows = [[(r, x) for x in range(1, 12)] for r in (6, 7)]
    for row in rows:
        for c in row:
            s["cell_matter"][c][G] = 1
        for a, b in zip(row, row[1:]):
            set_bond(s, a, b, 2)
    s["agent_pos"][:] = [(5, 2), (4, 9)]
    s["agent_dir"][:] = [1, 2]
    be = ref_backend(cfg, params)
    seq = np.zeros((40, 2), np.int32)
    seq[0:40:4, 0] = be.spec.a_activate
    return be, s, seq, wire, chamber, [c for r in rows for c in r]


def test_placebo_distribution_verdict_and_positive_control(machine_with_field):
    be, s, seq, wire, chamber, region_cells = machine_with_field
    H, W = 12, 16
    F = _mask(wire + chamber, H, W)
    plc = pr.matched_placebo_windows(s, F, _mask(region_cells, H, W), 10, d_max=2)
    assert len(plc) >= 8
    rep = pr.placebo_distribution_test(be, s, F, plc, seq, 40, mode="excise", reaction=0, margin=2,
                                       positive_controls=[_mask(wire, H, W)])
    assert rep["definition"] == "D6-21" and rep["K"] == len(plc)
    assert rep["test"]["delta"] > rep["bound"] == rep["placebo_max"] + 2 and rep["functional"]
    assert rep["positive_controls"][0]["exceeds_placebo_bound"]
    assert all(p["cells"] == 7 and p["probe_sink_energy"] > 0 for p in rep["placebos"])
    assert set(rep["test"]["secondary"]) == {"agent_energy", "agent_carry"}
    # sanity: if a functional removal were among the "placebos", the bound rises and the test is not functional
    bad = pr.placebo_distribution_test(be, s, F, plc[:7] + [_mask(chamber, H, W)], seq, 40, reaction=0, margin=2)
    assert not bad["functional"]


def _t(n, bonds, pcells, pc, delta=12, pmax=0, pc_delta=12, modes=("excise",)):
    def br(c, d):
        return {"cells": c, "totals": [12, 12 - d], "delta": d, "secondary": {}, "first_divergence": {},
                "probe_sink_energy": 8, "internal_bonds": bonds, "invariants": {"factual": True, "counterfactual": True}}
    t = {"cells": pcells["test"], "n": n, "internal_bonds": bonds, "placebo_cells": pcells["placebos"],
         "positive_control_cells": [pc], "diagnostics": {}}
    for m in modes:
        t[m] = {"definition": "D6-21", "mode": m, "outcome": "target_reactions", "reaction": 0, "margin": 2,
                "horizon": 64, "K": 10, "test": br(n, delta), "placebos": [br(n, pmax) for _ in range(10)],
                "placebo_max": pmax, "bound": pmax + 2, "functional": delta > pmax + 2,
                "positive_controls": [dict(br(len(pc), pc_delta), exceeds_placebo_bound=pc_delta > pmax + 2)]
                if m == "excise" else []}
    return t


def _fake_v3():
    lay = MachineLayout()
    comp = [list(c) for c in lay.wire + lay.chamber]
    rows = lay.inert_region_rows
    pl = [[[r[0][0], c[1] + dx] for c in lay.wire + lay.chamber] for r in rows for dx in range(-2, 3)]
    chp = [[[r[0][0], lay.chamber[0][1] + dx], [r[0][0], lay.chamber[1][1] + dx]] for r in rows for dx in range(-2, 3)]
    e = {"procedure": "E5/v3", "K": 10, "margin": 2, "outcome": "target_reactions", "target_reaction": 0,
         "region": {"rows": [[list(c) for c in r] for r in rows], "artifact_ids": [1, 2], "live": [True, True],
                    "builders": [{0: 24}, {0: 24}]},
         "composite": _t(9, [2] * 8, {"test": comp, "placebos": pl}, comp[:7], modes=("excise", "unbond")),
         "chamber_alone": _t(2, [2], {"test": comp[-2:], "placebos": chp}, comp[-1:], pc_delta=6),
         "idle_control": {"target_reactions": 0, "invariant_failures": 0}, "factual_invariant_failures": 0,
         "reported": {}}
    return {"E5v3": e, "construction": {"n_invariant_failures": 0}}


def test_v3_evaluator_pass_fail_and_invalid():
    r = _fake_v3()
    assert all(ev.assertions_v3(r).values()), [k for k, v in ev.assertions_v3(r).items() if not v]
    assert all(ev.criteria_v3(r).values())
    assert ev.verdict_v3({f"v{i}": copy.deepcopy(r) for i in range(7)})["verdict"] == "PASS"
    weak = _fake_v3()
    weak["E5v3"]["chamber_alone"] = _t(2, [2], {"test": r["E5v3"]["chamber_alone"]["cells"],
                                                "placebos": r["E5v3"]["chamber_alone"]["placebo_cells"]},
                                       r["E5v3"]["chamber_alone"]["cells"][-1:], pmax=5, pc_delta=6)
    c = ev.criteria_v3(weak)
    assert c["E5v3.4"] and not c["E5v3.5"]                       # 6 <= 5 + 2: positive control below the bound
    for breakage in ("k9", "size", "bonds", "far", "trivial", "margin"):
        b = _fake_v3()
        t = b["E5v3"]["composite"]
        if breakage == "k9":
            t["placebo_cells"] = t["placebo_cells"][:9]
        elif breakage == "size":
            t["excise"]["placebos"][3]["cells"] = 8
        elif breakage == "bonds":
            t["unbond"]["placebos"][0]["internal_bonds"] = [1] * 8
        elif breakage == "far":
            t["placebo_cells"][0] = [[20, x] for x in range(3, 12)]
        elif breakage == "trivial":
            t["excise"]["placebos"][1]["probe_sink_energy"] = 0
        elif breakage == "margin":
            t["excise"]["margin"] = 1
        assert not all(ev.assertions_v3(b).values()), breakage
        assert ev.verdict_v3({"a": b, **{f"v{i}": _fake_v3() for i in range(6)}})["verdict"] == "INVALID"


def test_e5v3_procedure_runs_end_to_end_on_the_prototype_backend():
    """Smoke test on the DEVELOPMENT backend (DRAFT semantics): structural assertions only, never criteria."""
    pytest.importorskip("jax")
    from crucible6.artifacts import prototype_backend
    from crucible6.artifacts.trackd import find_design, run_machine_scenario
    from crucible6.artifacts.trackd.worlds import prototype_world
    cfg, P, st, info = prototype_world()
    be = prototype_backend(cfg, P)
    lay = MachineLayout()
    d = find_design(be, st, lay)
    res = run_machine_scenario(be, st, d, lay, supply=info["supply"], procedure="E5/v3")
    a = ev.assertions_v3(res)
    assert all(a.values()), [k for k, v in a.items() if not v]
    assert set(ev.criteria_v3(res)) == {f"E5v3.{k}" for k in range(1, 8)}
    assert res["construction"]["state_edits_after_setup"] == 0
