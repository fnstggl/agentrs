"""Excitation layer (INTERFACE_CONTRACTS_v2 3.6, 3.7; rulings L1 contact conduction, L5 firing cost, L6 per-cell
thresholds, L7 inhibition re-arms refractoriness, L15 reaction-condition hook) on hand-built tiny worlds."""
import numpy as np
import pytest

from crucible6 import ref
from crucible6.gen import schema2
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.gen.schema2 import M2Config
from crucible6.ref import conditions
from crucible6.schema import A_WAIT

COMP = [[1, 0], [0, 1], [1, 1]]
# species 0 "e": excitable conductor; 1 "i": inhibitor; 2 "ab": inert. ex_threshold_base 2, ex_energy 2,
# refractory 2, ex_min 3, ih_min 3 (handmade defaults)
LAWS = {"species_bond_aff": [3, 1, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 3, 0]}
E1, I1 = (1, 0, 0), (1, 1, 0)        # an excitable cell; an excitable inhibitory cell


def world(m2=None, v2=None, reactions=(), mu=(10, 10, 20), W=8):
    cfg = tiny_config(H=3, W=W, n_agents=1, m2=m2 or M2Config(contact_conduction=False))
    return cfg, tiny_params(cfg, COMP, mu=mu, reactions=reactions, v2=dict(LAWS, **(v2 or {})))


def line_state(cfg, cells, heat=20, excite=None, bonds=(), strength=2):
    """cells: {x: units} on row 1; bonds between consecutive listed xs (or explicit pairs)."""
    m = np.zeros((cfg.height, cfg.width, 3), np.int32)
    for x, u in cells.items():
        m[1, x] = u
    ex = np.zeros((cfg.height, cfg.width), np.int32)
    for x, v in (excite or {}).items():
        ex[1, x] = v
    s = tiny_state(cfg, matter=m, heat=np.full((cfg.height, cfg.width), heat, np.int32), excite=ex,
                   agents=[{"pos": (0, 0), "alive": 0, "energy": 0}])
    for a, b, *st in bonds:
        set_bond(s, (1, a), (1, b), st[0] if st else strength)
    return s


def run(cfg, p, s, n):
    s0, rows = s, []
    for _ in range(n):
        s, ev = ref.step(cfg, p, s, [A_WAIT])
        rep = ref.invariants(cfg, p, s0, s)
        assert rep["ok"], rep
        rows.append(s["cell_excite"][1].tolist())
    return s, rows


def test_pulse_moves_one_cell_per_tick_and_is_unidirectional():
    cfg, p = world()
    s = line_state(cfg, {x: E1 for x in range(1, 7)}, excite={1: 1}, bonds=[(x, x + 1) for x in range(1, 6)])
    _, rows = run(cfg, p, s, 7)
    fired = [[x for x in range(8) if r[x] == 1] for r in rows]
    assert fired == [[2], [3], [4], [5], [6], [], []]


def test_bond_weight_below_threshold_does_not_propagate_unless_excitability_lowers_it_l6():
    cfg, p = world()
    s = line_state(cfg, {1: E1, 2: E1}, excite={1: 1}, bonds=[(1, 2, 1)])
    _, rows = run(cfg, p, s, 2)
    assert rows[0][2] == 0                                    # weight 1 < threshold 2
    cfg, p = world(v2={"species_excitability": [1, 0, 0]})   # th = max(1, 2 - 1) = 1
    _, rows = run(cfg, p, s, 2)
    assert rows[0][2] == 1
    cfg, p = world(v2={"species_excitability": [-1, 0, 0]})  # th = 3: even a strength-2 bond is too weak
    s = line_state(cfg, {1: E1, 2: E1}, excite={1: 1}, bonds=[(1, 2, 2)])
    _, rows = run(cfg, p, s, 2)
    assert rows[0][2] == 0


def test_and_threshold_from_two_weak_inputs():
    cfg, p = world()
    m = {1: E1, 2: E1, 3: E1}
    for ex, expect in (({1: 1}, 0), ({3: 1}, 0), ({1: 1, 3: 1}, 1)):
        s = line_state(cfg, m, excite=ex, bonds=[(1, 2, 1), (2, 3, 1)])
        _, rows = run(cfg, p, s, 1)
        assert rows[0][2] == expect


def test_inhibitory_input_blocks_and_rearms_refractoriness_l7():
    cfg, p = world()
    s = line_state(cfg, {1: I1, 2: E1}, excite={1: 1}, bonds=[(1, 2, 2)])
    _, rows = run(cfg, p, s, 3)
    assert rows[0][2] == -int(p["ex_refractory"])             # resting cell pushed into refractoriness
    assert rows[1][2] == -int(p["ex_refractory"]) + 1
    s = line_state(cfg, {1: I1, 2: E1}, excite={1: 1, 2: -1}, bonds=[(1, 2, 2)])
    _, rows = run(cfg, p, s, 1)
    assert rows[0][2] == -int(p["ex_refractory"])             # a recovering cell is re-armed too


def test_contact_conduction_between_unbonded_conductors_l1():
    v2 = {"species_econd": [3, 0, 0], "econd_min": 3, "species_excitability": [1, 0, 0]}    # th = 1
    for contact, expect in ((True, 1), (False, 0)):
        cfg, p = world(m2=M2Config(contact_conduction=contact), v2=v2)
        s = line_state(cfg, {1: E1, 2: E1}, excite={1: 1})    # adjacent, NOT bonded
        _, rows = run(cfg, p, s, 1)
        assert rows[0][2] == expect
    cfg, p = world(m2=M2Config(contact_conduction=True), v2=dict(v2, species_excitability=[0, 0, 0]))
    s = line_state(cfg, {1: E1, 2: E1}, excite={1: 1})
    _, rows = run(cfg, p, s, 1)
    assert rows[0][2] == 0                                    # contact weight 1 < threshold 2
    cfg, p = world(m2=M2Config(contact_conduction=True), v2=dict(v2, econd_min=4))
    _, rows = run(cfg, p, line_state(cfg, {1: E1, 2: E1}, excite={1: 1}), 1)
    assert rows[0][2] == 0                                    # conductor content below the contact threshold


def test_firing_needs_ex_energy_plus_one_and_radiates_one_l5():
    cfg, p = world()
    ex_e = int(p["ex_energy"])
    for heat, fires in ((ex_e, False), (ex_e + 1, True)):
        s = line_state(cfg, {1: E1, 2: E1}, heat=0, excite={1: 1}, bonds=[(1, 2)])
        s["cell_heat"][1, 2] = heat
        s1, ev = ref.step(cfg, p, s, [A_WAIT])
        assert (s1["cell_excite"][1, 2] == 1) == fires
        assert int(ev["ex_fired"]) == int(fires) and int(ev["energy_out"]) == int(fires)
        assert int(s1["ledger_energy_out"]) == int(fires)
        assert ref.invariants(cfg, p, s, s1)["ok"]
        if fires:
            assert s1["cell_heat"][1, 2] == 0                 # ex_energy stored + 1 radiated
            s2, _ = ref.step(cfg, p, s1, [A_WAIT])
            assert s2["cell_heat"][1, 2] == ex_e and s2["cell_excite"][1, 2] == -int(p["ex_refractory"])


def test_spontaneous_firing_at_fire_heat():
    cfg, p = world()
    s = line_state(cfg, {1: E1}, heat=0)
    s["cell_heat"][1, 1] = int(p["ex_fire_heat"]) - 1
    assert ref.step(cfg, p, s, [A_WAIT])[0]["cell_excite"][1, 1] == 0
    s["cell_heat"][1, 1] = int(p["ex_fire_heat"])
    assert ref.step(cfg, p, s, [A_WAIT])[0]["cell_excite"][1, 1] == 1


def test_excitation_coupled_reaction_runs_only_in_excited_cells():
    """r0 (activation 100, ex_drop 95) in cold cells (heat 10): it fires only in the chamber cell excited through
    its bond to an excited wire cell, and only when ex_chem is on."""
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "activation": 100, "ex_drop": 95}]
    for ex_chem in (True, False):
        cfg, p = world(m2=M2Config(contact_conduction=False, ex_chem=ex_chem), reactions=rx, mu=(30, 30, 20))
        s = line_state(cfg, {0: E1, 1: (2, 1, 0), 3: (2, 1, 0)}, heat=10, excite={0: 1}, bonds=[(0, 1)])
        s1, ev = ref.step(cfg, p, s, [A_WAIT])
        assert s1["cell_excite"][1, 1] == 1 and s1["cell_excite"][1, 3] == 0
        assert list(s1["cell_matter"][1, 1]) == ([1, 0, 1] if ex_chem else [2, 1, 0])
        assert list(s1["cell_matter"][1, 3]) == [2, 1, 0]
        assert int(ev["rx_cell_count"][0]) == int(ex_chem)
        assert ref.invariants(cfg, p, s, s1)["ok"]


def test_condition_hook_l15():
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "activation": 0}]
    cfg, p = world(reactions=rx, mu=(30, 30, 20))
    s = line_state(cfg, {1: (1, 1, 0), 2: (1, 1, 0)}, heat=0)
    s["cell_heat"][1, 1] = 60
    s1, _ = ref.step(cfg, p, s, [A_WAIT])                    # no condition programs: both cells react
    assert s1["cell_matter"][1, 1, 2] == 1 and s1["cell_matter"][1, 2, 2] == 1
    seen = []

    def evaluator(row, ctx):
        seen.append((row.tolist(), sorted(ctx)))
        return ctx["heat"] > 50
    pc = dict(p, rx_cond=np.array([[7, 1, 0, 0]], np.int32))
    conditions.set_evaluator(evaluator)
    try:
        s1, ev = ref.step(cfg, pc, s, [A_WAIT])
    finally:
        conditions.set_evaluator(None)
    assert s1["cell_matter"][1, 1, 2] == 1 and s1["cell_matter"][1, 2, 2] == 0 and int(ev["rx_cell_count"][0]) == 1
    assert seen and seen[0][0] == [7, 1, 0, 0]
    assert {"heat", "excite", "matter", "bond_count", "bond_deg", "terrain"} <= set(seen[0][1])
    pz = dict(p, rx_cond=np.zeros((1, 4), np.int32))          # all no-op programs: no condition
    s1, _ = ref.step(cfg, pz, s, [A_WAIT])
    assert s1["cell_matter"][1, 2, 2] == 1


def test_excitation_toggle_off_freezes_the_layer():
    cfg, p = world(m2=M2Config(contact_conduction=False, excitation=False))
    s = line_state(cfg, {1: E1, 2: E1}, excite={1: 1}, bonds=[(1, 2)])
    s1, ev = ref.step(cfg, p, s, [A_WAIT])
    assert s1["cell_excite"][1].tolist() == s["cell_excite"][1].tolist() and int(ev["ex_fired"]) == 0
