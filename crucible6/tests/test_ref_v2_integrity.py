"""Sealing and structural integrity (INTERFACE_CONTRACTS_v2 3.8): bonded matter is immobile and walls mobile matter;
bonds dissolve when their cells stop gluing and melt in heat; marks and excitation need matter."""
import numpy as np

from crucible6 import ref, schema
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema2 import M2Config
from crucible6.schema import A_WAIT

COMP = [[1, 0], [0, 1], [1, 1]]
LAWS = {"species_bond_aff": [3, 1, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 3, 0]}


def world(mobility=(0, 0, 0), reactions=(), mu=(10, 10, 20), v2=None, rad_shift=30):
    cfg = tiny_config(H=5, W=6, n_agents=1, m2=M2Config(contact_conduction=False), rad_shift=rad_shift)
    return cfg, tiny_params(cfg, COMP, mu=mu, mobility=mobility, reactions=reactions, v2=dict(LAWS, **(v2 or {})))


def state(cfg, cells, heat=0, agent=None, **kw):
    m = np.zeros((cfg.height, cfg.width, 3), np.int32)
    for (y, x), u in cells.items():
        m[y, x] = u
    ag = [agent] if agent else [{"pos": (0, 0), "alive": 0, "energy": 0}]
    return tiny_state(cfg, matter=m, heat=np.full((cfg.height, cfg.width), heat, np.int32), agents=ag, **kw)


def test_bonded_cells_seal_mobile_matter():
    cfg, p = world(mobility=(0, 0, 2))
    # (2,1)-(2,2) bonded wall; mobile ab piled at (2,3) right of the wall; loose (2,0) left of it
    s0 = state(cfg, {(2, 1): (1, 0, 64), (2, 2): (1, 0, 0), (2, 3): (0, 0, 64)})
    set_bond(s0, (2, 1), (2, 2), 1)
    s = s0
    for _ in range(20):
        s, _ = ref.step(cfg, p, s, [A_WAIT])
        assert ref.invariants(cfg, p, s0, s)["ok"]
    assert s["cell_matter"][2, 1, 2] == 64 and s["cell_matter"][2, 2, 2] == 0   # nothing in, nothing out
    assert s["cell_matter"][2, 3, 2] < 64 and s["cell_matter"][2, 4, 2] > 0      # free cells exchange
    assert s["cell_matter"][2, 0, 2] == 0 and s["cell_matter"][1, 1, 2] == 0


def test_dissolution_when_matter_is_grasped_away():
    cfg, p = world()
    mark = np.zeros((5, 6), np.int32)
    mark[2, 3] = 2
    excite = np.zeros((5, 6), np.int32)
    excite[2, 3] = 1
    s0 = state(cfg, {(2, 2): (1, 0, 0), (2, 3): (1, 0, 0)}, heat=0, agent={"pos": (1, 3), "dir": 2, "energy": 100},
               mark=mark, excite=excite)
    set_bond(s0, (2, 2), (2, 3), 3)
    s1, ev = ref.step(cfg, p, s0, [4 + 0])                  # GRASP(0) the only unit of (2, 3)
    assert ev["ok"][0] == 1 and s1["cell_bond"].sum() == 0 and int(ev["bond_units_broken"]) == 3
    assert s1["cell_mark"][2, 3] == 0 and s1["cell_excite"][2, 3] == 0
    bond_e, ex_e = cfg.m2.bond_energy, int(p["ex_energy"])
    assert s1["cell_heat"][2, 2] == 3 * bond_e              # released at the edge owner
    assert s1["cell_heat"][2, 3] == ex_e                    # the emptied excited cell returns its store
    assert ref.invariants(cfg, p, s0, s1)["ok"]


def test_dissolution_when_a_reaction_converts_the_glue():
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}}]  # e + i -> ab (ab does not glue)
    cfg, p = world(reactions=rx, mu=(30, 30, 20))
    s0 = state(cfg, {(2, 2): (1, 1, 0), (2, 3): (1, 0, 0)})
    set_bond(s0, (2, 2), (2, 3), 1)
    s1, ev = ref.step(cfg, p, s0, [A_WAIT])
    assert list(s1["cell_matter"][2, 2]) == [0, 0, 1] and s1["cell_bond"].sum() == 0
    assert int(ev["bond_units_broken"]) == 1 and ref.invariants(cfg, p, s0, s1)["ok"]


def test_melting_one_unit_per_tick():
    cfg, p = world(v2={"bond_melt_heat": 100})
    s0 = state(cfg, {(2, 2): (1, 0, 0), (2, 3): (1, 0, 0)})
    s0["cell_heat"][2, 3] = 150                              # max(heat_a, heat_b) >= melt heat
    set_bond(s0, (2, 2), (2, 3), 2)
    s1, ev = ref.step(cfg, p, s0, [A_WAIT])
    assert s1["cell_bond"][2, 2, 0] == 1 and int(ev["bond_units_broken"]) == 1
    assert s1["cell_heat"][2, 2] == cfg.m2.bond_energy
    s2, _ = ref.step(cfg, p, s1, [A_WAIT])
    assert s2["cell_bond"].sum() == 0 and ref.invariants(cfg, p, s0, s2)["ok"]


def test_marks_need_matter_and_move_with_it():
    cfg, p = world()
    mark = np.zeros((5, 6), np.int32)
    mark[2, 2] = 4
    s0 = state(cfg, {(2, 2): (0, 0, 1)}, agent={"pos": (1, 2), "dir": 2, "energy": 100}, mark=mark)
    s1, _ = ref.step(cfg, p, s0, [4 + 2])                    # GRASP the last unit: the record is gone
    assert s1["cell_mark"].sum() == 0


def test_rock_and_border_never_hold_bonds():
    cfg, p = world()
    s0 = state(cfg, {(2, 5): (1, 0, 0), (4, 2): (1, 0, 0)})
    s0["cell_bond"][2, 5, 0] = 1                             # east edge of the last column (invalid)
    s0["cell_bond"][4, 2, 1] = 1                             # south edge of the last row (invalid)
    s1, ev = ref.step(cfg, p, s0, [A_WAIT])
    assert s1["cell_bond"].sum() == 0 and int(ev["bond_units_broken"]) == 2
    assert ref.invariants(cfg, p, s0, s1)["energy_ok"]
