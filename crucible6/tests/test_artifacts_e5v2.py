"""E5/v2 procedure machinery (docs/status/F.json section "E5/v2"): matched placebos of exact size, the evaluator's
run-invalidating assertions, and an end-to-end smoke run on the PROTOTYPE backend (development semantics, never
evidence). No E5/v2 outcome on the registered designed variants is computed here (registration comes first)."""
import copy

import numpy as np
import pytest

from crucible6.artifacts import probe as pr
from crucible6.artifacts import ref_backend
from crucible6.artifacts.trackd import evaluate as ev
from crucible6.artifacts.trackd.design import MachineLayout

pytest.importorskip("crucible6.ref.step2")


def test_placebo_strip_matches_the_composite_size_and_touches_every_cell():
    lay = MachineLayout()
    comp = lay.wire + lay.chamber
    strip = lay.placebo_strip
    assert len(strip) == len(comp) == 9 and not set(strip) & set(comp)
    assert all((c[0] - 1, c[1]) in comp for c in strip)
    assert not set(strip) & {lay.pad_stand, lay.chamber_stand, lay.harvest_stand}
    assert not set(strip) & set(lay.pile)


def _fixture():
    from crucible6.artifacts.trackd.worlds import X, Y, designed_world
    cfg, params, state, _ = designed_world("base", H=12, W=16)
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    s["cell_matter"][:] = 0
    s["cell_matter"][1, 14][X] = 3                    # X alone and Y alone cannot react (X + Y -> Z)
    s["cell_matter"][2, 14][Y] = 3
    s["cell_matter"][3, 14][[X, Y]] = (1, 1)          # can react: never an inert placebo
    return ref_backend(cfg, params), s


def test_inert_loose_placebo_is_exact_size_or_raises():
    be, s = _fixture()
    F = np.zeros((12, 16), bool)
    F[5, 5] = True
    P = pr.inert_loose_placebo(be, s, F, 2)
    assert P.sum() == 2 and P[1, 14] and P[2, 14] and not P[3, 14]
    with pytest.raises(pr.PlaceboUnavailable):
        pr.inert_loose_placebo(be, s, F, 3)


def _rep(n, div=False, o2=None, rx=(0, 0), sink=8):
    fd = {"O1": None, "O2": o2 if div else None, "O3": None, "O4": None, "O5": None}
    if div and o2 is None:
        fd["O1"] = 5
    return {"functional": div, "footprint_cells": n, "first_divergence": fd, "reactions": list(rx),
            "reactions_per_rx": [[rx[0]], [rx[1]]], "probe_sink_energy": sink,
            "invariants": {"factual": True, "counterfactual": True}}


def _fake_res():
    comp = [[5, x] for x in range(3, 12)]
    strip = [[6, x] for x in range(3, 12)]
    ch, chp = comp[-2:], strip[-2:]
    e = {"procedure": "E5/v2", "target_reaction": 0,
         "composite": {"cells": comp, "n": 9, "bond_units": 16},
         "placebo": {"kind": "inert_bonded_strip", "cells": strip, "n": 9,
                     "strip": {"artifact_id": 5, "artifact_cells": strip, "live": True}},
         "positive_control": {"cells": comp[:7], "n": 7, "what": "wire part"},
         "excise": _rep(9, True, 8, (12, 0)), "unbond": _rep(9, True, 8, (12, 0)),
         "placebo_excise": _rep(9), "placebo_unbond": _rep(9), "positive_control_excise": _rep(7, True, 8, (12, 0)),
         "reported": {"null_excise": _rep(0, sink=0)},
         "chamber_alone": {"cells": ch, "n": 2, "placebo_kind": "inert_bonded_strip", "placebo_cells": chp,
                           "placebo_n": 2, "positive_control_cells": [ch[1]],
                           "excise": _rep(2, True, 2, (12, 0)), "placebo_excise": _rep(2),
                           "positive_control_excise": _rep(1, True, 2, (12, 6)), "reported": {}},
         "idle_control": {"target_reactions": 0, "invariant_failures": 0}, "factual_invariant_failures": 0}
    return {"E5v2": e, "design": {"reaction": 0}, "construction": {"n_invariant_failures": 0}}


def test_evaluator_passes_a_consistent_run_and_every_criterion_is_falsifiable():
    res = _fake_res()
    assert all(ev.assertions(res).values()) and all(ev.criteria(res).values())
    v = ev.verdict({f"v{i}": copy.deepcopy(res) for i in range(7)})
    assert v["verdict"] == "PASS" and v["criteria_counts"]["E5v2.1"] == "7/7"
    flips = {"E5v2.3": ("placebo_excise", _rep(9, True, 3, (12, 11))),
             "E5v2.4": ("placebo_unbond", _rep(9, True, 3)),
             "E5v2.5": ("positive_control_excise", _rep(7)),
             "E5v2.1": ("excise", _rep(9, True, None, (12, 10)))}
    for crit, (key, rep) in flips.items():
        r = _fake_res()
        r["E5v2"][key] = rep
        assert not ev.criteria(r)[crit], crit
    r = _fake_res()
    r["E5v2"]["chamber_alone"]["positive_control_excise"] = _rep(1)
    assert not ev.criteria(r)["E5v2.7"]
    r = _fake_res()
    r["E5v2"]["idle_control"]["target_reactions"] = 1
    assert not ev.criteria(r)["E5v2.8"]


@pytest.mark.parametrize("breakage", ["small_placebo", "far_placebo", "trivial_placebo", "loose_kind",
                                      "chamber_size", "control_outside"])
def test_any_assertion_failure_invalidates_the_whole_run(breakage):
    bad = _fake_res()
    e = bad["E5v2"]
    if breakage == "small_placebo":                    # the E5/v1 deviation: 6 vs 9 cells
        e["placebo"]["cells"] = e["placebo"]["cells"][:6]
        e["placebo"]["n"] = 6
        e["placebo_excise"]["footprint_cells"] = 6
    elif breakage == "far_placebo":
        e["placebo"]["cells"] = [[11, x] for x in range(3, 12)]
        e["placebo"]["strip"]["artifact_cells"] = e["placebo"]["cells"]
    elif breakage == "trivial_placebo":
        e["placebo_unbond"]["probe_sink_energy"] = 0
    elif breakage == "loose_kind":
        e["placebo"]["kind"] = "inert_loose_matter"
    elif breakage == "chamber_size":
        e["chamber_alone"]["placebo_n"] = 1
    elif breakage == "control_outside":
        e["positive_control"]["cells"] = [[9, 9]]
        e["positive_control"]["n"] = 1
    assert not all(ev.assertions(bad).values())
    runs = {f"v{i}": _fake_res() for i in range(6)}
    runs["bad"] = bad
    assert ev.verdict(runs)["verdict"] == "INVALID"


def test_e5v2_procedure_runs_end_to_end_on_the_prototype_backend():
    """Smoke test of the code path on the DEVELOPMENT backend (DRAFT semantics). Checks the procedure's structural
    assertions only, never criteria outcomes."""
    pytest.importorskip("jax")
    from crucible6.artifacts import prototype_backend
    from crucible6.artifacts.trackd import find_design, run_machine_scenario
    from crucible6.artifacts.trackd.worlds import prototype_world
    cfg, P, st, info = prototype_world()
    be = prototype_backend(cfg, P)
    lay = MachineLayout()
    d = find_design(be, st, lay)
    res = run_machine_scenario(be, st, d, lay, supply=info["supply"], procedure="E5/v2")
    a = ev.assertions(res)
    assert all(a.values()), a
    assert set(ev.criteria(res)) == {f"E5v2.{k}" for k in range(1, 10)}
    assert res["construction"]["state_edits_after_setup"] == 0 and res["procedure"] == "E5/v2"
    assert res["E5v2"]["placebo"]["strip"]["builders"]                      # built by Track D actions
