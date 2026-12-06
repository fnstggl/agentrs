"""Contract v2 agent actions on hand-built tiny worlds (INTERFACE_CONTRACTS_v2 3.3, 3.5; rulings L2, L3, L12, L13,
L14). Tiny worlds: no diffusion (terrain/species conductance 0), no radiation (rad_shift 30), no sunlight."""
import dataclasses

import numpy as np
import pytest

from crucible6 import ref, rng, schema
from crucible6.config import M2Config
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from crucible6.schema import A_MOVE, A_WAIT, TERRAIN_ROCK

COMP = [[1, 0], [0, 1], [1, 1]]           # 0 "e": glue + excitable, 1 "i": weak glue + inhibitor, 2 "ab": inert
LAWS = {"species_bond_aff": [3, 1, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 3, 0]}
M2 = M2Config(contact_conduction=False)


def world(m2=M2, reactions=(), v2=None, mu=(10, 10, 30), mass=None, H=6, W=6, **cfg_kw):
    cfg = tiny_config(H=H, W=W, m2=m2, **cfg_kw)
    laws = dict(LAWS, **(v2 or {}))
    return cfg, tiny_params(cfg, COMP, mu=mu, mass=mass, reactions=reactions, v2=laws)


def matter_at(cells, H=6, W=6, K=3):
    m = np.zeros((H, W, K), np.int32)
    for (y, x), units in cells.items():
        m[y, x] = units
    return m


def act(cfg, p, s, actions):
    return ref.step(cfg, p, s, np.asarray(actions, np.int32))


def check(cfg, p, s0, s1):
    rep = ref.invariants(cfg, p, s0, s1)
    assert rep["ok"], rep


# ------------------------------------------------------------------ encoding (3.3, L13)

def test_action_encoding_appends_v2_ids():
    cfg, _ = world()
    cfg1 = dataclasses.replace(cfg, m2=None)
    b = schema.n_actions(cfg1)
    assert b == schema.v1_n_actions(cfg) and schema.n_actions(cfg) == b + 10 + cfg.m2.n_marks
    f = schema.action_factors(cfg)
    assert f[:b] == [schema.decode_action(cfg, a) for a in range(b)]
    assert f[b:] == ([("ATTACH", r) for r in range(3)] + [("DETACH", r) for r in range(3)] + [("PUSH", 0),
                     ("ACTIVATE", 0)] + [("MARK", v) for v in range(cfg.m2.n_marks + 1)] + [("EXEC", 0)])
    with pytest.raises(ValueError):
        schema.decode_action(cfg, schema.n_actions(cfg))
    assert schema.action_cost_table(cfg)[:b] == schema.action_cost_table(cfg1)
    assert f[:b] == schema.action_factors(cfg1)
    with pytest.raises(ValueError):
        schema.a_attach(cfg1, 0)                                      # v1 worlds have no v2 ids


# ------------------------------------------------------------------ ATTACH / DETACH

@pytest.mark.parametrize("rel,g", [(0, (2, 1)), (1, (1, 2)), (2, (2, 3))])
def test_attach_targets_relative_edge_and_stores_bond_energy(rel, g):
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), g: (1, 0, 0)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [schema.a_attach(cfg, rel), A_WAIT])
    assert ev["ok"][0] == 1 and int(ev["bond_units_made"]) == 1
    from crucible6.ref.step2 import bond_slot
    oy, ox, ch = bond_slot((2, 2), g)
    assert s1["cell_bond"][oy, ox, ch] == 1 and s1["cell_bond"].sum() == 1
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.m2.attach_cost - cfg.m2.bond_energy
    assert list(ev["act_front"][0]) == [2, 2] and ev["act_dir"][0] == 0
    check(cfg, p, s0, s1)


def test_attach_strengthens_up_to_bond_max():
    cfg, p = world()
    s = s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (1, 2): (1, 0, 0)}),
                        agents=[{"pos": (3, 2), "dir": 0, "energy": 200}])
    a = schema.a_attach(cfg, 1)
    for n in range(1, cfg.m2.bond_max + 1):
        s, ev = act(cfg, p, s, [a, A_WAIT])
        assert ev["ok"][0] == 1 and s["cell_bond"][1, 2, 1] == n
    s, ev = act(cfg, p, s, [a, A_WAIT])
    assert ev["ok"][0] == 0 and s["cell_bond"][1, 2, 1] == cfg.m2.bond_max
    check(cfg, p, s0, s)


@pytest.mark.parametrize("case", ["g_out_of_bounds", "g_rock", "g_empty", "weak_glue", "no_energy_for_bond"])
def test_attach_failures_keep_cost_charged(case):
    cfg, p = world()
    cells = {(2, 2): (1, 0, 0), (1, 2): (1, 0, 0)}
    terrain = np.zeros((6, 6), np.int32)
    agent = {"pos": (3, 2), "dir": 0, "energy": 100}
    if case == "g_out_of_bounds":
        cells, agent = {(0, 2): (1, 0, 0)}, {"pos": (1, 2), "dir": 0, "energy": 100}   # f = (0,2), g = (-1,2)
    elif case == "g_rock":
        cells = {(2, 2): (1, 0, 0)}
        terrain[1, 2] = TERRAIN_ROCK
    elif case == "g_empty":
        cells = {(2, 2): (1, 0, 0)}
    elif case == "weak_glue":
        cells = {(2, 2): (0, 1, 0), (1, 2): (0, 1, 0)}             # aff 1 + 1 < bond_threshold 4
    else:
        agent["energy"] = cfg.basal_cost + cfg.m2.attach_cost + cfg.m2.bond_energy - 1
    s0 = tiny_state(cfg, terrain=terrain, matter=matter_at(cells), agents=[agent])
    s1, ev = act(cfg, p, s0, [schema.a_attach(cfg, 1), A_WAIT])
    assert ev["ok"][0] == 0 and s1["cell_bond"].sum() == 0 and int(ev["bond_units_made"]) == 0
    assert s1["agent_energy"][0] == agent["energy"] - cfg.basal_cost - cfg.m2.attach_cost
    check(cfg, p, s0, s1)


def test_attach_allowed_on_occupied_cells():
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (1, 2): (1, 0, 0)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}, {"pos": (2, 2), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [schema.a_attach(cfg, 1), A_WAIT])
    assert ev["ok"][0] == 1 and s1["cell_bond"][1, 2, 1] == 1


def test_detach_returns_bond_energy_to_the_agent_l2():
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (2, 3): (1, 0, 0)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}])
    set_bond(s0, (2, 2), (2, 3), 3)
    s1, ev = act(cfg, p, s0, [schema.a_detach(cfg, 2), A_WAIT])
    assert ev["ok"][0] == 1 and s1["cell_bond"][2, 2, 0] == 2
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.m2.detach_cost + cfg.m2.bond_energy
    assert s1["cell_heat"].sum() == cfg.basal_cost + cfg.m2.detach_cost       # nothing released as heat
    check(cfg, p, s0, s1)
    s2, ev = act(cfg, p, s1, [schema.a_detach(cfg, 1), A_WAIT])              # no bond toward (1, 2)
    assert ev["ok"][0] == 0


def test_detach_above_energy_cap_releases_excess_as_heat():
    cfg, p = world(agent_energy_cap=100)
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (2, 3): (1, 0, 0)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}])
    set_bond(s0, (2, 2), (2, 3), 1)
    s1, _ = act(cfg, p, s0, [schema.a_detach(cfg, 2), A_WAIT])
    assert s1["agent_energy"][0] == 100                                       # 98 + 4 = 102 -> capped
    assert s1["cell_heat"][3, 2] == cfg.basal_cost + cfg.m2.detach_cost + 2
    check(cfg, p, s0, s1)


# ------------------------------------------------------------------ PUSH

def test_push_moves_loose_matter_with_mark_and_excitation_heat_stays():
    cfg, p = world(mass=(10, 10, 10))
    heat = np.zeros((6, 6), np.int32)
    heat[2, 2] = 7
    excite = np.zeros((6, 6), np.int32)
    excite[2, 2] = -1
    mark = np.zeros((6, 6), np.int32)
    mark[2, 2] = 3
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (2, 1, 0)}), heat=heat, excite=excite, mark=mark,
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [schema.a_push(cfg), A_WAIT])
    assert ev["ok"][0] == 1 and int(ev["push_mass"][0]) == 30
    assert list(s1["cell_matter"][1, 2]) == [2, 1, 0] and not s1["cell_matter"][2, 2].any()
    assert s1["cell_mark"][1, 2] == 3 and s1["cell_mark"][2, 2] == 0
    assert s1["cell_excite"][1, 2] == 0 and s1["cell_excite"][2, 2] == 0     # moved (-1), then recovered to 0
    assert s1["cell_heat"][2, 2] == 7                                          # heat stays with the location
    assert ev["origin"][1, 2] == 2 * 6 + 2 and ev["origin"][2, 2] == -1 and ev["origin"][0, 0] == 0
    work = 1 + (30 >> cfg.m2.push_mass_shift)
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.m2.push_cost - work
    assert tuple(s1["agent_pos"][0]) == (3, 2)                                 # the pusher does not move
    check(cfg, p, s0, s1)


def test_push_translates_a_bonded_component_and_its_bonds():
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(3, 2): (1, 0, 0), (2, 2): (1, 0, 0), (2, 3): (1, 0, 0)}),
                    agents=[{"pos": (4, 2), "dir": 0, "energy": 100}])
    set_bond(s0, (3, 2), (2, 2), 2)
    set_bond(s0, (2, 2), (2, 3), 1)
    s1, ev = act(cfg, p, s0, [schema.a_push(cfg), A_WAIT])
    assert ev["ok"][0] == 1
    held = {tuple(c) for c in np.argwhere(s1["cell_matter"].sum(-1) > 0).tolist()}
    assert held == {(2, 2), (1, 2), (1, 3)}
    assert s1["cell_bond"][1, 2, 1] == 2 and s1["cell_bond"][1, 2, 0] == 1 and s1["cell_bond"].sum() == 3
    assert ev["origin"][2, 2] == 3 * 6 + 2 and ev["origin"][1, 2] == 2 * 6 + 2 and ev["origin"][3, 2] == -1
    check(cfg, p, s0, s1)


@pytest.mark.parametrize("case", ["empty_seed", "too_large", "agent_on_component", "pusher_on_component",
                                  "target_matter", "target_bonded", "target_excited", "target_agent", "target_rock",
                                  "out_of_bounds", "too_heavy", "no_energy_for_work"])
def test_push_failures(case):
    m2 = M2Config(contact_conduction=False, push_force=800)
    cfg, p = world(m2=m2, mass=(10, 10, 10))
    cells = {(2, 2): (1, 0, 0)}
    terrain = np.zeros((6, 6), np.int32)
    excite = np.zeros((6, 6), np.int32)
    agents = [{"pos": (3, 2), "dir": 0, "energy": 100}]
    bonds = []
    if case == "empty_seed":
        cells = {}
    elif case == "too_large":                                   # a 9-cell bonded component > push_max_cells = 8
        cfg, p = world(m2=m2, mass=(10, 10, 10), W=12, H=6)
        chain = [(2, 2 + k) for k in range(9)]
        cells = {c: (1, 0, 0) for c in chain}
        bonds = list(zip(chain, chain[1:]))
        terrain = np.zeros((6, 12), np.int32)
        excite = np.zeros((6, 12), np.int32)
    elif case == "agent_on_component":
        cells = {(2, 2): (1, 0, 0), (2, 3): (1, 0, 0)}
        bonds = [((2, 2), (2, 3))]
        agents.append({"pos": (2, 3), "dir": 0, "energy": 100})
    elif case == "pusher_on_component":
        cells = {(2, 2): (1, 0, 0), (3, 2): (1, 0, 0)}
        bonds = [((2, 2), (3, 2))]
    elif case == "target_matter":
        cells = {(2, 2): (1, 0, 0), (1, 2): (0, 0, 1)}
    elif case == "target_bonded":
        cells = {(2, 2): (1, 0, 0), (0, 2): (1, 0, 0)}
        bonds = [((1, 2), (0, 2))]                              # the empty target cell carries a (stale) bond
    elif case == "target_excited":
        excite[1, 2] = -1
    elif case == "target_agent":
        agents.append({"pos": (1, 2), "dir": 0, "energy": 100})
    elif case == "target_rock":
        terrain[1, 2] = TERRAIN_ROCK
    elif case == "out_of_bounds":
        cells = {(0, 2): (1, 0, 0)}
        agents = [{"pos": (1, 2), "dir": 0, "energy": 100}]
    elif case == "too_heavy":
        cells = {(2, 2): (81, 0, 0)}                            # mass 810 > push_force 800
    else:
        agents[0]["energy"] = cfg.basal_cost + cfg.m2.push_cost       # nothing left for the work
    H, W = cfg.height, cfg.width
    s0 = tiny_state(cfg, terrain=terrain, matter=matter_at(cells, H, W), excite=excite, agents=agents)
    for a, b in bonds:
        set_bond(s0, a, b, 1)
    s1, ev = act(cfg, p, s0, [schema.a_push(cfg)] + [A_WAIT] * (cfg.n_agents - 1))
    assert ev["ok"][0] == 0 and int(ev["push_mass"][0]) == 0
    assert np.array_equal(ev["origin"].reshape(-1), np.arange(H * W))
    assert s1["agent_energy"][0] == agents[0]["energy"] - cfg.basal_cost - cfg.m2.push_cost
    if case not in ("target_bonded",):                          # (that stale bond dissolves in integrity)
        check(cfg, p, s0, s1)


# ------------------------------------------------------------------ ACTIVATE / MARK / EXEC

def test_activate_sparks_heat_and_fires_an_excitable_cell():
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (2, 3): (0, 0, 1)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}, {"pos": (3, 3), "dir": 0, "energy": 100}])
    a = schema.a_activate(cfg)
    s1, ev = act(cfg, p, s0, [a, a])
    assert list(ev["ok"]) == [1, 1]
    assert s1["cell_excite"][2, 2] == 1 and s1["cell_excite"][2, 3] == 0      # only the excitable cell fires
    ex_e = int(p["ex_energy"])
    assert s1["cell_heat"][2, 2] == cfg.m2.spark_energy - ex_e - 1             # L5: firing radiates 1
    assert s1["cell_heat"][2, 3] == cfg.m2.spark_energy
    assert int(ev["ex_fired"]) == 1 and int(ev["energy_out"]) == 1
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.m2.activate_cost - cfg.m2.spark_energy
    check(cfg, p, s0, s1)


def test_activate_failures():
    cfg, p = world()
    terrain = np.zeros((6, 6), np.int32)
    terrain[2, 2] = TERRAIN_ROCK
    a = schema.a_activate(cfg)
    s0 = tiny_state(cfg, terrain=terrain, agents=[{"pos": (3, 2), "dir": 0, "energy": 100}])
    assert act(cfg, p, s0, [a, A_WAIT])[1]["ok"][0] == 0
    s0 = tiny_state(cfg, agents=[{"pos": (3, 2), "dir": 0, "energy": 5}])    # 5 - 1 - 1 = 3 < spark 4
    s1, ev = act(cfg, p, s0, [a, A_WAIT])
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 3


def test_mark_needs_matter_and_zero_erases():
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (0, 0, 1)}), agents=[{"pos": (3, 2), "dir": 0, "energy": 100},
                                                                      {"pos": (3, 3), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [schema.a_mark(cfg, 4), schema.a_mark(cfg, 2)])
    assert list(ev["ok"]) == [1, 0] and s1["cell_mark"][2, 2] == 4 and s1["cell_mark"][2, 3] == 0
    s2, ev = act(cfg, p, s1, [schema.a_mark(cfg, 0), A_WAIT])
    assert ev["ok"][0] == 1 and s2["cell_mark"][2, 2] == 0
    check(cfg, p, s0, s2)


def test_exec_without_vm_and_disabled_layers_are_charged_and_fail():
    cfg, p = world(m2=M2Config.all_off())
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (1, 2): (1, 0, 0)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}])
    set_bond(s0, (2, 2), (1, 2), 1)
    m2 = cfg.m2
    for a, cost in ((schema.a_attach(cfg, 1), m2.attach_cost), (schema.a_detach(cfg, 1), m2.detach_cost),
                    (schema.a_push(cfg), m2.push_cost), (schema.a_activate(cfg), m2.activate_cost),
                    (schema.a_mark(cfg, 1), m2.mark_cost), (schema.a_exec(cfg), m2.exec_cost)):
        s1, ev = act(cfg, p, s0, [a, A_WAIT])
        assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - cfg.basal_cost - cost, schema.decode_action(cfg, a)
        assert np.array_equal(s1["cell_bond"], s0["cell_bond"]) and not s1["cell_mark"].any()


# ------------------------------------------------------------------ REACT (L14) and events

def test_react_picks_the_most_specific_reaction_in_v2_worlds_only():
    rx = [{"reactants": {2: 1}, "products": {0: 1, 1: 1}},           # r0: ab -> a + b (1 unit)
          {"reactants": {0: 1, 1: 1}, "products": {2: 1}}]           # r1: a + b -> ab (2 units)
    agent = [{"pos": (2, 2), "energy": 100, "carry": {0: 1, 1: 1, 2: 1}}]
    cfg, p = world(reactions=rx, mu=(30, 30, 20))
    s1, ev = act(cfg, p, tiny_state(cfg, agents=agent), [schema.a_react(cfg), A_WAIT])
    assert list(ev["rx_agent_count"]) == [0, 1] and list(s1["agent_carry"][0]) == [0, 0, 2]
    cfg1 = tiny_config(H=6, W=6)
    p1 = tiny_params(cfg1, COMP, mu=(30, 30, 20), reactions=rx)
    s1, ev = act(cfg1, p1, tiny_state(cfg1, agents=agent), [schema.a_react(cfg1), A_WAIT])
    assert list(ev["rx_agent_count"]) == [1, 0]                       # v1: index order


def test_events_v2_fields_and_act_front():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (3, 2), "dir": 1, "energy": 100}, {"pos": (0, 0), "alive": 0}])
    _, ev = act(cfg, p, s0, [A_MOVE, A_MOVE])
    expect = {name: (dt, shape) for name, dt, shape in schema.event_fields(cfg, 0)}
    assert set(ev) == set(expect)
    for k, (dt, shape) in expect.items():
        assert np.asarray(ev[k]).dtype == np.dtype(dt) and np.asarray(ev[k]).shape == shape, k
    assert list(ev["act_front"][0]) == [3, 3] and ev["act_dir"][0] == 1
    assert list(ev["act_front"][1]) == [-1, -1] and ev["act_dir"][1] == -1


def test_v2_step_is_pure_and_deterministic():
    cfg, p = world()
    s0 = tiny_state(cfg, matter=matter_at({(2, 2): (1, 0, 0), (1, 2): (1, 0, 0)}),
                    agents=[{"pos": (3, 2), "dir": 0, "energy": 100}, {"pos": (2, 3), "dir": 3, "energy": 100}])
    snap = {k: v.copy() for k, v in s0.items()}
    a = [schema.a_attach(cfg, 1), schema.a_push(cfg)]
    o1, o2 = act(cfg, p, s0, a), act(cfg, p, s0, a)
    for k in s0:
        assert np.array_equal(s0[k], snap[k])
    for k in o1[0]:
        assert np.array_equal(o1[0][k], o2[0][k]) and o1[0][k].dtype == o2[0][k].dtype
    assert list(o1[0]) == [n for n, _, _ in schema.state_fields(cfg)]
    for name, dt, shape in schema.state_fields(cfg):
        assert o1[0][name].dtype == np.dtype(dt) and o1[0][name].shape == tuple(shape)
    assert int(rng.agent_order(np, p["seed"], np.int64(0), 2)[0]) in (0, 1)
