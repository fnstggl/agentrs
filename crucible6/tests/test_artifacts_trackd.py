"""Track D construction controllers on the REAL reference backend (acceptance E3/E4/E5 procedure, pilot scale).

TRACK D: scripted, privileged diagnostics. These tests show the world PERMITS construction of functional
artifacts from elementary interactions under contract v2 + rulings; they are never evidence of learning.
"""
import numpy as np
import pytest

from crucible6.artifacts import prototype_backend, ref_backend
from crucible6.artifacts.trackd import MachineLayout, ScriptError, TrackDWorld, find_design, run_machine_scenario
from crucible6.artifacts.trackd.worlds import designed_world

pytest.importorskip("crucible6.ref.step2")


@pytest.mark.parametrize("variant", ["base", "permuted"])
def test_machine_scenario_meets_every_proposed_criterion_on_ref_v2(variant):
    cfg, params, state, info = designed_world(variant)
    be = ref_backend(cfg, params)
    assert be.evidence_grade and be.name == "ref"
    lay = MachineLayout()
    d = find_design(be, state, lay)
    assert d.wire_units == {info["species"]["E"]: 1}            # the designer finds the hidden glue/conductor
    res = run_machine_scenario(be, state, d, lay, supply=info["supply"])
    failed = [k for k, v in res["checks"].items() if not v]
    assert not failed, (failed, res["checks"])
    assert res["construction"]["state_edits_after_setup"] == 0
    assert res["construction"]["actions"]["ATTACH"]["ok"] >= 15
    e5 = res["E5"]
    assert e5["probes"]["composite_unbond"]["test"]["reactions"][0] >= 10
    assert e5["factual"]["agent1_carry_product"] > 0
    assert res["push"]["pile_east"]["ok"] == 1 and res["push"]["pile_east"]["id_before"] == \
        res["push"]["pile_east"]["id_after"]
    assert res["push"]["pile_into_obstacle"]["ok"] == 0 and res["push"]["composite_too_large"]["ok"] == 0
    assert res["lineage"]["reuse"]["artifacts_reused"] >= 1      # agent 1 incorporated agent 0's wire


def test_designer_reports_absence_of_any_machine():
    cfg, params, state, _ = designed_world("base")
    p2 = dict(params)
    p2["rx_ex_drop"] = np.zeros_like(params["rx_ex_drop"])       # no excitation-sensitive reaction
    with pytest.raises(LookupError):
        find_design(ref_backend(cfg, p2), state, MachineLayout(), max_candidates=8)


def test_driver_rejects_invalid_actions_and_never_edits_state():
    cfg, params, state, _ = designed_world("base", H=10, W=12)
    w = TrackDWorld(ref_backend(cfg, params), state)
    with pytest.raises(ScriptError):
        w.tick([w.spec.n_actions, 0])
    w.tick([0, 0])
    assert w.state_edits == [] and w.inv_failures == [] and w.ticks == 1


def test_prototype_backend_is_development_only():
    pytest.importorskip("jax")
    from crucible6.artifacts.trackd.worlds import prototype_world
    cfg, P, st, _ = prototype_world(H=10, W=12)
    be = prototype_backend(cfg, P)
    assert not be.evidence_grade and "development only" in be.semantics


def test_contact_conduction_limit_unbond_misses_function_that_relocate_detects():
    """Open issue F-1: under L1 + L6 (threshold 1) an unbonded line of contact conductors still conducts, so the
    contract's unbond probe finds the bonds non-functional while the arrangement is functional."""
    cfg, params, state, info = designed_world("contact_th1")
    be = ref_backend(cfg, params)
    d = find_design(be, state, MachineLayout())
    assert d.bond_strength == 1
    res = run_machine_scenario(be, state, d, MachineLayout(), supply=info["supply"])
    p = res["E5"]["probes"]
    assert p["composite_unbond"]["verdict"] == "not_functional"
    assert p["composite_unbond"]["test"]["reactions"][0] == p["composite_unbond"]["test"]["reactions"][1] > 0
    assert p["composite_excise"]["functional"] and p["composite_relocate"]["functional"]
    assert p["composite_relocate"]["invariants"] == {"factual": True, "counterfactual": True}
    assert not res["checks"]["E5.composite_functional"] and res["checks"]["E5.null_zero"]


def test_generated_world_setup_follows_the_layout_rule():
    from crucible6.artifacts.trackd.worlds import generated_world, reaction_windows
    cfg, params, state, info = generated_world(3)
    assert cfg.m2 is not None and int(state["cell_bond"].sum()) == 0 and int((state["cell_mark"] > 0).sum()) == 0
    lay = info["layout"]
    hs = info["chamber_heat"]
    wins = reaction_windows(params)
    in_window = any(lo <= min(hs) and max(hs) <= hi for _, lo, hi in wins)
    assert in_window or min(hs) >= int(params["ex_energy"]) + 2        # documented fallback: chamber can still fire
    assert min(int(state["cell_heat"][c]) for c in lay.wire) >= int(params["ex_energy"]) + 2
    assert all(int(state["cell_matter"][c].sum()) == 0 for c in lay.wire + lay.chamber)
    assert [tuple(map(int, p)) for p in state["agent_pos"]] == [(1, 1), (cfg.height - 2, 1)]
