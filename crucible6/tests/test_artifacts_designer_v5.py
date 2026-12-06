"""Designer v5 (search fixes only) and the E5g measurement helpers; the E5/v4 designer stays frozen."""
import numpy as np
import pytest

from crucible6.artifacts import ref_backend
from crucible6.artifacts.trackd import design as dz
from crucible6.artifacts.trackd.design import MachineLayout, find_design, find_design_v5, inert_test_local
from crucible6.artifacts.trackd.e5g import necessary_conditions, wilson
from crucible6.artifacts.trackd.worlds import designed_world

pytest.importorskip("crucible6.ref.step2")


def test_v5_finds_the_same_design_as_v4_on_a_designed_world_with_fewer_wire_tests():
    cfg, P, s, info = designed_world("base")
    be = ref_backend(cfg, P)
    lay = MachineLayout()
    d4 = find_design(be, s, lay, exclude_mobile=True)
    d5 = find_design_v5(be, s, lay, idle_max=0)
    assert (d5.wire_units, d5.chamber_units, d5.inert_units, d5.bond_strength, d5.reaction) == \
        (d4.wire_units, d4.chamber_units, d4.inert_units, d4.bond_strength, d4.reaction)
    assert d5.scratch["tried"]["wire"] <= d4.scratch["tried"]["wire"]


def test_inert_test_local_ignores_reactions_elsewhere_in_the_world():
    cfg, P, s, info = designed_world("base")
    be = ref_backend(cfg, P)
    lay = MachineLayout()
    s2 = {k: np.array(v, copy=True) for k, v in s.items()}
    X, Y = info["species"]["X"], info["species"]["Y"]
    s2["cell_matter"][2, 25][[X, Y]] = (20, 20)            # ambient chemistry far from the pile
    s2["cell_heat"][2, 25] = 200
    G = info["species"]["G"]
    loc = inert_test_local(be, s2, lay, {G: 1})
    glob = dz.inert_test(be, s2, lay, {G: 1})
    assert loc["fired"] == 0 and loc["reactions_in_pile"] == 0 and glob["reactions"] > 0


def test_v5_rejects_inhibitory_chambers_at_law_level():
    cfg, P, s, info = designed_world("base")
    E, I = info["species"]["E"], info["species"]["I"]
    assert dz.conducts_law(P, {E: 1}, 4) and not dz.conducts_law(P, {E: 1, I: 1}, 4)


def test_necessary_conditions_on_a_designed_world_and_wilson():
    cfg, P, s, info = designed_world("base")
    nc = necessary_conditions(cfg, P, s, cfg.height, cfg.width)
    assert nc["N_I"] and nc["N_C_reactions"] == [0] and nc["N"]
    assert wilson(0, 50)[0] == 0.0 and abs(wilson(25, 50)[0] - 0.366) < 0.01


def test_v6_orders_instead_of_excluding_and_matches_v5_on_a_designed_world():
    from crucible6.artifacts.trackd.design import find_design_v6
    cfg, P, s, info = designed_world("base")
    be = ref_backend(cfg, P)
    lay = MachineLayout()
    d5 = find_design_v5(be, s, lay, idle_max=0)
    d6 = find_design_v6(be, s, lay, idle_max=0)
    assert (d6.wire_units, d6.chamber_units, d6.inert_units, d6.bond_strength) == \
        (d5.wire_units, d5.chamber_units, d5.inert_units, d5.bond_strength)
    assert d6.scratch["tried"]["designer"] == "find_design/v6"
