"""Generated reaction conditions (ruling L15; contract amendment v2.1 sections 1, 5, 9) in gen and ref: rx_cond is a
hidden v2 param drawn by crucible6.law; ref evaluates every condition ONCE per tick on the snapshot at the start of
step 5.4 and gates cell reactions on activation AND condition; agent REACT ignores conditions; law_conditions=False
worlds behave exactly as before; conservation stays exact."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, law, ref, schema
from crucible6.config import M2Config, WorldConfig
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.law.lang import AND, CONST, EQ, LT, READ, field_index, word

COMP = [[1, 0], [0, 1], [1, 1]]
LAWS = {"species_bond_aff": [3, 1, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 0, 0]}
K = 3


def heat_above(c):                                     # c < heat
    return [word(CONST, c), word(READ, field_index("heat", K)), word(LT)]


def matter_present(k, nsum=False):                     # 0 < matter[k] (or its 4-neighbour sum)
    return [word(CONST, 0), word(READ, field_index("matter", K, k, nsum)), word(LT)]


def world(reactions, H=3, W=7, m2=None):
    cfg = tiny_config(H=H, W=W, n_agents=1, m2=m2 or M2Config(contact_conduction=False))
    return cfg, tiny_params(cfg, COMP, mu=(30, 30, 20), reactions=reactions, v2=dict(LAWS))


def state(cfg, cells, heat=0, agents=None, **kw):
    m = np.zeros((cfg.height, cfg.width, K), np.int32)
    h = np.full((cfg.height, cfg.width), heat, np.int32)
    for (y, x), (units, hh) in cells.items():
        m[y, x] = units
        if hh is not None:
            h[y, x] = hh
    return tiny_state(cfg, matter=m, heat=h, agents=agents or [{"pos": (0, 0), "alive": 0, "energy": 0}], **kw)


def test_condition_gates_cell_reactions():
    cfg, p = world([{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "cond": heat_above(50)}])
    s0 = state(cfg, {(1, 1): ((1, 1, 0), 60), (1, 4): ((1, 1, 0), 40)})
    s1, ev = ref.step(cfg, p, s0, [0])
    assert s1["cell_matter"][1, 1, 2] == 1 and s1["cell_matter"][1, 4, 2] == 0 and int(ev["rx_cell_count"][0]) == 1
    assert ref.invariants(cfg, p, s0, s1)["ok"]


def test_conditions_are_a_snapshot_taken_before_the_reaction_loop():
    """r0 makes ab; r1 (ab -> a + b) needs 'ab present'. The snapshot predates r0, so r1 cannot see r0's product in
    the same tick (without the condition, r1 would undo r0 in the same tick)."""
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}},
          {"reactants": {2: 1}, "products": {0: 1, 1: 1}, "cond": matter_present(2)}]
    cfg, p = world(rx)
    s0 = state(cfg, {(1, 1): ((1, 1, 0), 60)})
    s1, ev = ref.step(cfg, p, s0, [0])
    assert list(s1["cell_matter"][1, 1]) == [0, 0, 1] and list(ev["rx_cell_count"]) == [1, 0]
    s2, ev = ref.step(cfg, p, s1, [0])                    # next tick the snapshot sees ab
    assert list(ev["rx_cell_count"]) == [0, 1]
    cfg, p0 = world([rx[0], {k: v for k, v in rx[1].items() if k != "cond"}])
    s1, ev = ref.step(cfg, p0, s0, [0])
    assert list(ev["rx_cell_count"]) == [1, 1] and list(s1["cell_matter"][1, 1]) == [1, 1, 0]


def test_neighbour_sum_and_post_excitation_reads():
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "cond": matter_present(2, nsum=True)}]
    cfg, p = world(rx)
    s0 = state(cfg, {(1, 1): ((1, 1, 0), 60), (1, 2): ((0, 0, 1), None), (1, 5): ((1, 1, 0), 60)})
    s1, _ = ref.step(cfg, p, s0, [0])
    assert s1["cell_matter"][1, 1, 2] == 1 and s1["cell_matter"][1, 5, 2] == 0   # only next to an ab cell
    excited = [word(CONST, 1), word(READ, field_index("excite", K)), word(EQ)]
    cfg, p = world([{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "cond": excited}])
    s0 = state(cfg, {(1, 1): ((1, 0, 0), 60), (1, 2): ((2, 1, 0), 60), (1, 5): ((2, 1, 0), 60)},
               excite=np.pad(np.array([[1]]), ((1, 1), (1, 5))).astype(np.int32))
    set_bond(s0, (1, 1), (1, 2), 2)
    s1, _ = ref.step(cfg, p, s0, [0])                    # (1, 2) fires this tick (5.3) and its condition sees it
    assert s1["cell_excite"][1, 2] == 1 and s1["cell_matter"][1, 2, 2] == 1 and s1["cell_matter"][1, 5, 2] == 0


def test_agent_react_ignores_conditions():
    never = [word(CONST, -1), word(READ, field_index("heat", K)), word(LT), word(CONST, 0),
             word(READ, field_index("heat", K)), word(LT), word(AND)]           # (-1 < heat) and (0 < heat)
    cfg, p = world([{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "cond": never}])
    s0 = state(cfg, {(1, 1): ((1, 1, 0), 0)}, agents=[{"pos": (1, 3), "energy": 100, "carry": {0: 1, 1: 1}}])
    s1, ev = ref.step(cfg, p, s0, [schema.a_react(cfg)])
    assert ev["ok"][0] == 1 and list(ev["rx_agent_count"]) == [1] and s1["cell_matter"][1, 1, 2] == 0


def test_generated_conditions_valid_hidden_deterministic_and_independent():
    cfg = WorldConfig(m2=M2Config())
    L = cfg.m2.law.size_max
    for seed in range(10):
        p = gen.generate(cfg, seed)
        R = p["rx_reactants"].shape[0]
        assert p["rx_cond"].shape == (R, L) and p["rx_cond"].dtype == np.int32
        law.validate(p["rx_cond"], cfg.chemistry.n_species, L, cfg.m2.law.depth_max, cfg.m2.law.stack_max)
        assert np.array_equal(p["rx_cond"], law.generate(cfg, seed, R))
        off = gen.generate(dataclasses.replace(cfg, m2=dataclasses.replace(cfg.m2, law_conditions=False)), seed)
        assert not off["rx_cond"].any()
        assert all(np.array_equal(p[k], off[k]) for k in p if k != "rx_cond")
        assert "rx_cond" not in gen.public_params(p) and "rx_cond" in schema.HIDDEN_PARAMS
    p1 = gen.generate(WorldConfig(), 3)
    assert "rx_cond" not in p1                           # v1 worlds have no conditions


def test_law_conditions_off_matches_conditions_stripped():
    """law_conditions=False is bit-identical to the same world with empty programs (and conditions-on worlds whose
    programs are all NOP behave the same): the gate is the only change."""
    cfg_on = WorldConfig(height=12, width=12, n_agents=3, m2=M2Config())
    cfg_off = dataclasses.replace(cfg_on, m2=dataclasses.replace(cfg_on.m2, law_conditions=False))
    for seed in (1, 2):
        p_off = gen.generate(cfg_off, seed)
        p_on = gen.generate(cfg_on, seed)
        p_strip = dict(p_on, rx_cond=np.zeros_like(p_on["rx_cond"]))
        s_a = s_b = gen.initial_state(cfg_off, p_off, seed)
        r = np.random.default_rng(seed)
        for _ in range(60):
            a = r.integers(0, schema.n_actions(cfg_off), cfg_off.n_agents).astype(np.int32)
            s_a, e_a = ref.step(cfg_off, p_off, s_a, a)
            s_b, e_b = ref.step(cfg_on, p_strip, s_b, a)
            assert all(np.array_equal(s_a[k], s_b[k]) for k in s_a)
            assert all(np.array_equal(np.asarray(e_a[k]), np.asarray(e_b[k])) for k in e_a)


def test_admission_validates_conditions_and_reports_m5():
    cfg = WorldConfig(height=12, width=12, n_agents=2, m2=M2Config())
    p = gen.generate(cfg, 0)
    s0 = gen.initial_state(cfg, p, 0)
    rep = gen.admit(cfg, p, s0, ticks=150)
    m5 = rep["details"]["conditions_m5"]
    assert len(m5["held_fraction"]) == p["rx_reactants"].shape[0]
    assert m5["never_held"] + m5["never_tested"] <= len(m5["held_fraction"])
    bad = p["rx_cond"].copy()
    bad[0, :2] = [word(CONST, 1), word(LT)]              # stack underflow / type error
    rep = gen.admit(cfg, dict(p, rx_cond=bad), s0, ticks=150)
    assert not rep["checks"]["well_formed"] and rep["details"]["well_formed"]["condition_errors"]


def test_conservation_exact_with_conditions():
    cfg = WorldConfig(height=12, width=12, n_agents=4, m2=M2Config())
    for seed in (3, 4):
        p = gen.generate(cfg, seed)
        assert p["rx_cond"].any()
        s0 = gen.initial_state(cfg, p, seed)
        s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 3))
        r = np.random.default_rng(seed)
        acts = ([schema.a_release(cfg, k) for k in range(6)] + [schema.a_attach(cfg, k) for k in range(3)] * 2 +
                [schema.a_activate(cfg)] * 2 + [schema.a_react(cfg), 1, 2, 3])
        s = s0
        for _ in range(200):
            s, _ = ref.step(cfg, p, s, r.choice(acts, cfg.n_agents).astype(np.int32))
            rep = ref.invariants(cfg, p, s0, s)
            assert rep["ok"], rep
