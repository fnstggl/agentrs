"""Targeted semantics of every agent action (INTERFACE_CONTRACTS 3.1 steps 1-4, 6) on hand-built tiny worlds.

Tiny worlds use terrain_cond = species_cond = 0 (no diffusion) and rad_shift = 30 (no radiation), so heat
deposited by agents can be read back exactly.
"""
import numpy as np
import pytest

from crucible6 import ref, rng, schema
from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state
from crucible6.schema import A_MOVE, A_TURN_L, A_TURN_R, A_WAIT, TERRAIN_ROCK

COMP = [[1, 0], [0, 1], [1, 1]]          # species 0 = a, 1 = b, 2 = ab


def world(reactions=(), mu=(10, 10, 30), mass=None, **cfg_kw):
    cfg = tiny_config(**cfg_kw)
    params = tiny_params(cfg, COMP, mu=mu, mass=mass, reactions=reactions)
    return cfg, params


def act(cfg, params, state, actions):
    return ref.step(cfg, params, state, np.asarray(actions, dtype=np.int32))


def check_inv(cfg, params, s0, s1):
    rep = ref.invariants(cfg, params, s0, s1)
    assert rep["ok"], rep


# ------------------------------------------------------------------ MOVE / TURN

def test_move_success_charges_cost_and_heats_origin():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [A_MOVE, A_WAIT])
    assert tuple(s1["agent_pos"][0]) == (1, 2)
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.move_cost
    assert s1["cell_heat"][2, 2] == cfg.basal_cost + cfg.move_cost     # work dissipated where the agent stood
    assert s1["agent_last_ok"][0] == 1 and ev["ok"][0] == 1 and s1["agent_last_action"][0] == A_MOVE
    assert s1["agent_last_denergy"][0] == -(cfg.basal_cost + cfg.move_cost)
    assert s1["agent_age"][0] == 1 and s1["tick"] == 1
    check_inv(cfg, p, s0, s1)


@pytest.mark.parametrize("case", ["rock", "solid", "occupied", "out_of_bounds"])
def test_move_blocked_keeps_position_but_charges(case):
    cfg, p = world(mass=(10, 10, 10), solid_mass=50)
    terrain = np.zeros((5, 5), np.int32)
    matter = np.zeros((5, 5, 3), np.int32)
    agents = [{"pos": (2, 2), "dir": 0, "energy": 100}]
    if case == "rock":
        terrain[1, 2] = TERRAIN_ROCK
    elif case == "solid":
        matter[1, 2, 0] = 5                                            # mass 5 * 10 = 50 >= solid_mass
    elif case == "occupied":
        agents.append({"pos": (1, 2), "dir": 2, "energy": 100})
    else:
        agents = [{"pos": (0, 2), "dir": 0, "energy": 100}]
    s0 = tiny_state(cfg, terrain=terrain, matter=matter, agents=agents)
    s1, ev = act(cfg, p, s0, [A_MOVE, A_WAIT])
    assert np.array_equal(s1["agent_pos"][0], s0["agent_pos"][0])
    assert s1["agent_last_ok"][0] == 0 and ev["ok"][0] == 0
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.move_cost   # the cost stays charged on failure
    check_inv(cfg, p, s0, s1)


def test_move_into_matter_below_solid_mass_succeeds():
    cfg, p = world(mass=(10, 10, 10), solid_mass=50)
    matter = np.zeros((5, 5, 3), np.int32)
    matter[1, 2, 0] = 4                                                # mass 40 < 50
    s0 = tiny_state(cfg, matter=matter, agents=[{"pos": (2, 2), "dir": 0, "energy": 100}])
    s1, _ = act(cfg, p, s0, [A_MOVE, A_WAIT])
    assert tuple(s1["agent_pos"][0]) == (1, 2)


def test_insufficient_energy_fails_without_charge():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 0, "energy": 2}])
    s1, ev = act(cfg, p, s0, [A_MOVE, A_WAIT])                         # after basal: 1 < move_cost 2
    assert tuple(s1["agent_pos"][0]) == (2, 2)
    assert s1["agent_energy"][0] == 1 and s1["cell_heat"][2, 2] == 1 and ev["ok"][0] == 0
    assert s1["agent_alive"][0] == 1
    check_inv(cfg, p, s0, s1)


def test_turns():
    cfg, p = world()
    s = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 0, "energy": 100}])
    s, _ = act(cfg, p, s, [A_TURN_L, A_WAIT])
    assert s["agent_dir"][0] == 3 and s["agent_last_ok"][0] == 1
    s, _ = act(cfg, p, s, [A_TURN_R, A_WAIT])
    s, _ = act(cfg, p, s, [A_TURN_R, A_WAIT])
    assert s["agent_dir"][0] == 1
    assert s["agent_energy"][0] == 100 - 3 * (cfg.basal_cost + cfg.turn_cost)


def test_simultaneous_move_conflict_resolved_by_agent_order():
    cfg, p = world()
    # both agents face cell (2, 2): agent 0 from the south, agent 1 from the north
    for tick in range(6):
        s0 = tiny_state(cfg, tick=tick, agents=[{"pos": (3, 2), "dir": 0, "energy": 100},
                                                {"pos": (1, 2), "dir": 2, "energy": 100}])
        s1, ev = act(cfg, p, s0, [A_MOVE, A_MOVE])
        first = int(rng.agent_order(np, p["seed"], np.int64(tick), 2)[0])
        assert tuple(s1["agent_pos"][first]) == (2, 2) and ev["ok"][first] == 1
        assert tuple(s1["agent_pos"][1 - first]) == tuple(s0["agent_pos"][1 - first]) and ev["ok"][1 - first] == 0
        check_inv(cfg, p, s0, s1)


def test_agent_can_follow_a_leader_within_a_tick():
    """Earlier agents act first and later agents see the effect: a follower may move into the cell just vacated."""
    cfg, p = world()
    for tick in range(8):
        s0 = tiny_state(cfg, tick=tick, agents=[{"pos": (2, 2), "dir": 0, "energy": 100},
                                                {"pos": (3, 2), "dir": 0, "energy": 100}])
        s1, ev = act(cfg, p, s0, [A_MOVE, A_MOVE])
        leader_first = int(rng.agent_order(np, p["seed"], np.int64(tick), 2)[0]) == 0
        assert tuple(s1["agent_pos"][0]) == (1, 2)
        assert tuple(s1["agent_pos"][1]) == ((2, 2) if leader_first else (3, 2))


# ------------------------------------------------------------------ GRASP / RELEASE

def test_grasp_limits():
    cfg, p = world(grasp_units=2, carry_cap=5)
    matter = np.zeros((5, 5, 3), np.int32)
    matter[1, 2, 0] = 3
    s = tiny_state(cfg, matter=matter, agents=[{"pos": (2, 2), "dir": 0, "energy": 100, "carry": {1: 2}}])
    g0 = schema.a_grasp(cfg, 0)
    s, ev = act(cfg, p, s, [g0, A_WAIT])                                # grasp_units bound: 2
    assert s["agent_carry"][0, 0] == 2 and s["cell_matter"][1, 2, 0] == 1 and ev["ok"][0] == 1
    s, ev = act(cfg, p, s, [g0, A_WAIT])                                # carry_cap bound: 5 - 4 = 1
    assert s["agent_carry"][0, 0] == 3 and s["cell_matter"][1, 2, 0] == 0 and ev["ok"][0] == 1
    s, ev = act(cfg, p, s, [schema.a_grasp(cfg, 2), A_WAIT])           # nothing there / cap full
    assert ev["ok"][0] == 0


def test_grasp_fails_on_empty_rock_and_out_of_bounds_and_respects_full_carry():
    cfg, p = world(carry_cap=2)
    terrain = np.zeros((5, 5), np.int32)
    terrain[1, 2] = TERRAIN_ROCK
    g = schema.a_grasp(cfg, 0)
    s0 = tiny_state(cfg, terrain=terrain, agents=[{"pos": (2, 2), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [g, A_WAIT])
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.grasp_cost
    s0 = tiny_state(cfg, agents=[{"pos": (0, 0), "dir": 3, "energy": 100}])
    assert act(cfg, p, s0, [g, A_WAIT])[1]["ok"][0] == 0
    matter = np.zeros((5, 5, 3), np.int32)
    matter[1, 2, 0] = 4
    s0 = tiny_state(cfg, matter=matter, agents=[{"pos": (2, 2), "dir": 0, "energy": 100, "carry": {1: 2}}])
    assert act(cfg, p, s0, [g, A_WAIT])[1]["ok"][0] == 0                # carry full


def test_grasp_from_a_cell_occupied_by_another_agent_is_allowed():
    cfg, p = world()
    matter = np.zeros((5, 5, 3), np.int32)
    matter[1, 2, 0] = 2
    s0 = tiny_state(cfg, matter=matter, agents=[{"pos": (2, 2), "dir": 0, "energy": 100},
                                                {"pos": (1, 2), "dir": 0, "energy": 100}])
    s1, ev = act(cfg, p, s0, [schema.a_grasp(cfg, 0), A_WAIT])
    assert ev["ok"][0] == 1 and s1["agent_carry"][0, 0] == 1


def test_release_rules_and_building_a_solid_cell():
    cfg, p = world(mass=(10, 10, 10), solid_mass=30, grasp_units=1)
    terrain = np.zeros((5, 5), np.int32)
    terrain[2, 3] = TERRAIN_ROCK
    rel = schema.a_release(cfg, 0)
    s = tiny_state(cfg, terrain=terrain, agents=[{"pos": (2, 2), "dir": 0, "energy": 100, "carry": {0: 3}},
                                                 {"pos": (3, 2), "dir": 0, "energy": 100}])
    for n in (1, 2, 3):
        s, ev = act(cfg, p, s, [rel, A_WAIT])
        assert ev["ok"][0] == 1 and s["cell_matter"][1, 2, 0] == n and s["agent_carry"][0, 0] == 3 - n
    s, ev = act(cfg, p, s, [rel, A_WAIT])                               # empty carry
    assert ev["ok"][0] == 0
    s, ev = act(cfg, p, s, [A_MOVE, A_WAIT])                            # cell (1, 2) now has mass 30: solid
    assert ev["ok"][0] == 0 and tuple(s["agent_pos"][0]) == (2, 2)
    s2 = dict(s, agent_carry=np.array([[1, 0, 0], [0, 0, 0]], np.int32))
    s2["agent_dir"] = np.array([1, 0], np.int32)                        # face the rock
    assert act(cfg, p, s2, [rel, A_WAIT])[1]["ok"][0] == 0
    s2["agent_dir"] = np.array([2, 0], np.int32)                        # face the other agent
    assert act(cfg, p, s2, [rel, A_WAIT])[1]["ok"][0] == 0


# ------------------------------------------------------------------ REACT

RX = [
    {"reactants": {0: 1, 1: 1}, "products": {2: 1}, "catalyst": 2, "activation": 50},   # r0 catalysed by ab
    {"reactants": {0: 1, 1: 1}, "products": {2: 1}, "activation": 999},                 # r1 (activation ignored)
    {"reactants": {2: 1}, "products": {0: 1, 1: 1}},                                    # r2 endothermic
]


def test_react_picks_first_applicable_reaction_and_respects_catalyst():
    cfg, p = world(reactions=RX, mu=(30, 30, 20))                       # a + b -> ab releases 40
    r = schema.a_react(cfg)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100, "carry": {0: 1, 1: 1}}])
    s1, ev = act(cfg, p, s0, [r, A_WAIT])                               # no catalyst carried: r1, not r0
    assert ev["ok"][0] == 1 and list(ev["rx_agent_count"]) == [0, 1, 0]
    assert list(s1["agent_carry"][0]) == [0, 0, 1]
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.react_cost + 40
    assert s1["agent_last_denergy"][0] == 40 - cfg.basal_cost - cfg.react_cost
    check_inv(cfg, p, s0, s1)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100, "carry": {0: 1, 1: 1, 2: 1}}])
    s1, ev = act(cfg, p, s0, [r, A_WAIT])                               # catalyst carried: r0 first
    assert list(ev["rx_agent_count"]) == [1, 0, 0] and list(s1["agent_carry"][0]) == [0, 0, 2]
    check_inv(cfg, p, s0, s1)


def test_react_respects_energy_and_fails_with_nothing_applicable():
    cfg, p = world(reactions=RX, mu=(30, 30, 20))
    r = schema.a_react(cfg)
    # only r2 (ab -> a + b, delta_e = -40) is possible; energy after basal+cost = 38 < 40 -> fails
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 40, "carry": {2: 1}}])
    s1, ev = act(cfg, p, s0, [r, A_WAIT])
    assert ev["ok"][0] == 0 and list(s1["agent_carry"][0]) == [0, 0, 1] and s1["agent_energy"][0] == 38
    # with exactly enough energy (energy + delta_e == 0) it applies, and the agent then dies of exhaustion
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 42, "carry": {2: 1}}])
    s1, ev = act(cfg, p, s0, [r, A_WAIT])
    assert ev["ok"][0] == 1 and ev["died"][0] == 1 and s1["agent_alive"][0] == 0
    assert list(s1["agent_carry"][0]) == [0, 0, 0] and list(s1["cell_matter"][2, 2]) == [1, 1, 0]
    check_inv(cfg, p, s0, s1)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100, "carry": {0: 2}}])
    s1, ev = act(cfg, p, s0, [r, A_WAIT])
    assert ev["ok"][0] == 0 and s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.react_cost


def test_react_energy_cap_excess_becomes_heat():
    cfg, p = world(reactions=RX, mu=(30, 30, 20), agent_energy_cap=120)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100, "carry": {0: 1, 1: 1}}])
    s1, _ = act(cfg, p, s0, [schema.a_react(cfg), A_WAIT])
    assert s1["agent_energy"][0] == 120                                 # 98 + 40 = 138 -> capped
    assert s1["cell_heat"][2, 2] == cfg.basal_cost + cfg.react_cost + 18
    check_inv(cfg, p, s0, s1)


# ------------------------------------------------------------------ APPLY_HEAT / EMIT / WAIT

def test_apply_heat():
    cfg, p = world(heat_units=8)
    h = schema.a_heat(cfg)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 1, "energy": 100}])
    s1, ev = act(cfg, p, s0, [h, A_WAIT])
    assert ev["ok"][0] == 1 and s1["cell_heat"][2, 3] == 8 and s1["agent_energy"][0] == 100 - 2 - 8
    check_inv(cfg, p, s0, s1)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 1, "energy": 5}])   # n = min(8, 3) = 3 -> energy 0, dies
    s1, ev = act(cfg, p, s0, [h, A_WAIT])
    assert s1["cell_heat"][2, 3] == 3 and ev["died"][0] == 1
    terrain = np.zeros((5, 5), np.int32)
    terrain[2, 3] = TERRAIN_ROCK
    s0 = tiny_state(cfg, terrain=terrain, agents=[{"pos": (2, 2), "dir": 1, "energy": 100}])
    s1, ev = act(cfg, p, s0, [h, A_WAIT])
    assert ev["ok"][0] == 0 and s1["cell_heat"][2, 3] == 0 and s1["agent_energy"][0] == 98
    s0 = tiny_state(cfg, agents=[{"pos": (2, 4), "dir": 1, "energy": 100}])  # out of bounds
    assert act(cfg, p, s0, [h, A_WAIT])[1]["ok"][0] == 0


def test_emit_visible_after_the_tick_and_cleared_when_silent():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100}, {"pos": (2, 3), "energy": 100}])
    s1, ev = act(cfg, p, s0, [schema.a_emit(cfg, 1), A_WAIT])
    assert list(s1["agent_signal"]) == [2, 0] and ev["ok"][0] == 1
    assert s1["agent_energy"][0] == 100 - cfg.basal_cost - cfg.emit_cost
    s2, _ = act(cfg, p, s1, [A_WAIT, schema.a_emit(cfg, 0)])
    assert list(s2["agent_signal"]) == [0, 1]


def test_wait_succeeds_for_free():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100}])
    s1, ev = act(cfg, p, s0, [A_WAIT, A_WAIT])
    assert ev["ok"][0] == 1 and s1["agent_energy"][0] == 100 - cfg.basal_cost


# ------------------------------------------------------------------ deaths, dead agents, purity

def test_death_deposits_carry_and_freezes_agent():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 1, "carry": {0: 2, 2: 1}, "age": 7}])
    s1, ev = act(cfg, p, s0, [A_MOVE, A_WAIT])                         # basal takes the last unit; MOVE fails
    assert ev["died"][0] == 1 and s1["agent_alive"][0] == 0
    assert list(s1["cell_matter"][2, 2]) == [2, 0, 1] and not s1["agent_carry"][0].any()
    assert s1["agent_last_denergy"][0] == -1 and s1["agent_age"][0] == 7          # v1.1 (C4): loss visible
    assert tuple(s1["agent_pos"][0]) == (2, 2)
    check_inv(cfg, p, s0, s1)
    s2, ev2 = act(cfg, p, s1, [A_MOVE, A_WAIT])                        # dead agents' actions are ignored
    assert ev2["ok"][0] == 0 and ev2["died"][0] == 0 and s2["agent_last_denergy"][0] == 0
    for k in ("agent_pos", "agent_energy", "agent_last_action", "agent_last_ok", "agent_age"):
        assert np.array_equal(s2[k], s1[k]), k


def test_denergy_at_death_is_minus_start_of_tick_energy():
    """Contract v1.1 (C4): an agent alive at the start of the tick that dies during it reports energy_after (0) minus
    its start-of-tick energy; an agent already dead before the tick reports 0 even if its slot holds energy."""
    cfg, p = world(heat_units=8)
    # slot 0: 7 energy, APPLY_HEAT: basal 1 + cost 1 + n = min(8, 5) = 5 -> 0, dies this tick
    # slot 1: dead before the tick (with leftover energy in its slot, which must not produce a denergy)
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "dir": 1, "energy": 7},
                                 {"pos": (0, 0), "energy": 9, "alive": 0}])
    s1, ev = act(cfg, p, s0, [schema.a_heat(cfg), A_WAIT])
    assert ev["died"][0] == 1 and s1["agent_alive"][0] == 0 and s1["agent_energy"][0] == 0
    assert s1["agent_last_denergy"][0] == -7
    assert s1["agent_last_denergy"][1] == 0 and ev["died"][1] == 0
    check_inv(cfg, p, s0, s1)
    s2, _ = act(cfg, p, s1, [A_WAIT, A_WAIT])                           # the next tick it is "already dead"
    assert list(s2["agent_last_denergy"]) == [0, 0]


def test_dead_agent_invalid_action_is_ignored_but_alive_one_raises():
    cfg, p = world()
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100}])
    ref.step(cfg, p, s0, np.array([A_WAIT, 999], np.int32))            # slot 1 is dead
    with pytest.raises(ValueError):
        ref.step(cfg, p, s0, np.array([999, A_WAIT], np.int32))


def test_step_is_pure_and_deterministic():
    cfg, p = world(reactions=RX, mu=(30, 30, 20))
    s0 = tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 100, "carry": {0: 1, 1: 1}},
                                 {"pos": (1, 2), "energy": 3}])
    snap = {k: v.copy() for k, v in s0.items()}
    psnap = {k: v.copy() for k, v in p.items()}
    a = np.array([schema.a_react(cfg), schema.a_release(cfg, 0)], np.int32)
    out1 = act(cfg, p, s0, a)
    out2 = act(cfg, p, s0, a)
    for k in s0:
        assert np.array_equal(s0[k], snap[k]) and s0[k].dtype == snap[k].dtype
    for k in p:
        assert np.array_equal(p[k], psnap[k])
    for k in out1[0]:
        assert np.array_equal(out1[0][k], out2[0][k]) and out1[0][k].dtype == out2[0][k].dtype
    for k in out1[1]:
        assert np.array_equal(out1[1][k], out2[1][k])
    assert [n for n, _, _ in schema.state_fields(cfg)] == list(out1[0].keys())
    for name, dt, shape in schema.state_fields(cfg):
        assert out1[0][name].dtype == np.dtype(dt) and out1[0][name].shape == tuple(shape)


def test_int32_overflow_raises_instead_of_wrapping():
    cfg, p = world(rad_shift=40)                                        # no radiative loss at all
    heat = np.zeros((5, 5), np.int32)
    heat[2, 2] = 2 ** 31 - 1
    s0 = tiny_state(cfg, heat=heat, agents=[{"pos": (2, 2), "energy": 100}])
    with pytest.raises(OverflowError):
        ref.step(cfg, p, s0, np.array([A_WAIT, A_WAIT], np.int32))      # basal upkeep pushes the cell past int32
