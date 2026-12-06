"""E5/v4 machinery: heat-safe placebo field construction zone, precondition assertions, dev variants disjoint from
the registered ones. Fixtures and the prototype backend only (the dev-set validation is run by the procedure CLI
with --variants dev and reported in docs/status/F.json; never evidence)."""
import copy

import pytest

from crucible6.artifacts.trackd import evaluate as ev
from crucible6.artifacts.trackd.design import MachineLayout
from crucible6.artifacts.trackd.machine import heat_zone
from crucible6.artifacts.trackd.worlds import DEV_VARIANTS, LIMIT_VARIANTS, VARIANTS, designed_world

pytest.importorskip("crucible6.ref.step2")


def test_heat_zone_covers_the_machine_row_and_the_chamber_neighbourhood_but_leaves_the_field_buildable():
    lay = MachineLayout()
    z = heat_zone(lay)
    assert set(lay.wire + lay.chamber) <= z and lay.chamber_stand in z and lay.harvest_stand in z
    near, far = lay.inert_region_rows
    for c in near:                       # every near-row cell can be faced from the far row (outside the zone)
        assert (c[0] + 1, c[1]) not in z
    assert not set(far) & z and lay.pad_stand not in z


def test_dev_variants_are_disjoint_from_the_registered_ones_and_differ_in_laws_or_geometry():
    assert not set(DEV_VARIANTS) & (set(VARIANTS) | set(LIMIT_VARIANTS)) and len(DEV_VARIANTS) >= 5
    _, base_p, _, base_i = designed_world("base")
    for v in DEV_VARIANTS:
        cfg, p, s, info = designed_world(v)
        assert info["dev"] and info["layout"] is not None
        assert (info["layout"].row, info["layout"].x0) != (MachineLayout().row, MachineLayout().x0)


def _pre(**kw):
    p = {"min_effect": 4, "gated_activation": 100, "factual_target_E3": 12, "factual_target_S0": 12,
         "chamber_reactants_E3": {"2": {"held": 12, "design": 12}, "3": {"held": 12, "design": 12}},
         "chamber_reactants_S0": {"2": {"held": 12, "design": 12}, "3": {"held": 12, "design": 12}},
         "field_heat_max": 70}
    p.update(kw)
    return {"preconditions": p}


def test_preconditions_fail_on_spent_chamber_low_effect_or_preheating():
    assert all(ev.preconditions_v4(_pre()).values())
    spent = _pre(chamber_reactants_S0={"2": {"held": 0, "design": 12}, "3": {"held": 0, "design": 12}})
    assert not ev.preconditions_v4(spent)["P1.chamber_reactants_intact_at_S0"]      # the E5/v3 accident
    partial = _pre(chamber_reactants_E3={"2": {"held": 6, "design": 12}, "3": {"held": 6, "design": 12}})
    assert not ev.preconditions_v4(partial)["P1.chamber_reactants_intact_at_E3"]
    assert not ev.preconditions_v4(_pre(factual_target_S0=3))["P2.factual_effect_floor_S0"]
    assert not ev.preconditions_v4(_pre(field_heat_max=100))["P3.field_did_not_preheat_chamber"]
    assert not ev.preconditions_v4(_pre(min_effect=3))["P2.factual_effect_floor_E3"]


def test_e5v4_procedure_runs_end_to_end_on_the_prototype_backend():
    """Smoke test on the DEVELOPMENT backend (DRAFT semantics): the code path runs and records every assertion and
    criterion key; outcomes are not asserted."""
    pytest.importorskip("jax")
    from crucible6.artifacts import prototype_backend
    from crucible6.artifacts.trackd import find_design, run_machine_scenario
    from crucible6.artifacts.trackd.worlds import prototype_world
    cfg, P, st, info = prototype_world()
    be = prototype_backend(cfg, P)
    lay = MachineLayout()
    d = find_design(be, st, lay)
    res = run_machine_scenario(be, st, d, lay, supply=info["supply"], procedure="E5/v4")
    a = ev.assertions_v4(res)
    assert {k for k in a if k.startswith("P")} == set(ev.preconditions_v4(res["E5v4"]))
    assert set(ev.criteria_v4(res)) == {f"E5v4.{k}" for k in range(1, 8)}
    assert res["construction"]["state_edits_after_setup"] == 0
    zone = {tuple(c) for c in res["E5v4"]["preconditions"]["zone_cells"]}
    assert zone == heat_zone(lay)
