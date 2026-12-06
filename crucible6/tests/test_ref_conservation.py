"""Exact conservation (INTERFACE_CONTRACTS 3.4, acceptance E2) on generated worlds under random actions.

12 generated worlds x 500 ticks; the invariants are checked after every tick. The run must exercise deaths, solid
cells, catalysed and endothermic reactions (spontaneous and agent-catalysed), and simultaneous movement conflicts
(two alive agents trying to MOVE into the same cell in the same tick); the test asserts each was exercised.
"""
import dataclasses

import numpy as np

from crucible6 import gen, ref, schema
from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.schema import A_MOVE, DIRS, TERRAIN_ROCK

TICKS = 500

DEFAULT = WorldConfig()
# a crowded, heavy, catalysis-rich variant: small grid, many agents, low solid threshold, lean energy
DENSE = WorldConfig(height=12, width=12, n_agents=8, solid_mass=60, agent_energy_init=150, deposit_fraction=0.3,
                    chemistry=dataclasses.replace(ChemistryBudget(), n_species=8, p_catalysed=0.6, n_reactions=12))
WORLDS = [(DEFAULT, s) for s in (11, 12, 13, 14, 15, 16)] + [(DENSE, s) for s in (21, 22, 23, 24, 25, 26)]


def random_actions(cfg, gen_rng):
    """Uniform over all actions, with MOVE and REACT boosted so movement conflicts and agent reactions occur."""
    a = gen_rng.integers(0, cfg.n_actions, cfg.n_agents)
    u = gen_rng.random(cfg.n_agents)
    a = np.where(u < 0.25, A_MOVE, a)
    a = np.where((u >= 0.25) & (u < 0.35), schema.a_react(cfg), a)
    return a.astype(np.int32)


def solid_mask(cfg, params, state):
    mass = state["cell_matter"].astype(np.int64) @ params["species_mass"].astype(np.int64)
    return (state["cell_terrain"] == TERRAIN_ROCK) | (mass >= cfg.solid_mass)


def move_conflicts(cfg, state, actions):
    """Number of cells targeted by MOVE from >= 2 alive agents this tick."""
    targets = []
    for i in range(cfg.n_agents):
        if state["agent_alive"][i] == 1 and actions[i] == A_MOVE:
            dy, dx = DIRS[int(state["agent_dir"][i])]
            targets.append((int(state["agent_pos"][i, 0]) + dy, int(state["agent_pos"][i, 1]) + dx))
    return len(targets) - len(set(targets))


def test_exact_conservation_over_generated_worlds_with_random_actions():
    cov = {"deaths": 0, "solid_cell_ticks": 0, "blocked_by_solid_matter": 0, "catalysed_cell": 0,
           "catalysed_agent": 0, "endothermic_cell": 0, "endothermic_agent": 0, "move_conflicts": 0,
           "source_emissions": 0, "worlds": 0, "ticks": 0}
    for wi, (cfg, seed) in enumerate(WORLDS):
        params = gen.generate(cfg, seed)
        s0 = gen.initial_state(cfg, params, seed)
        if cfg is DENSE:
            # stocked agents (2 units of every species, within carry_cap) so agent-catalysed reactions, including
            # catalysed and endothermic ones, are reachable by random REACTs; still a valid schema state
            s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 2))
        gen_rng = np.random.default_rng(1000 + wi)
        cat = params["rx_catalyst"] != -1
        endo = params["rx_delta_e"] < 0
        s = s0
        for _ in range(TICKS):
            a = random_actions(cfg, gen_rng)
            cov["move_conflicts"] += move_conflicts(cfg, s, a)
            solid = solid_mask(cfg, params, s)
            heavy = solid & (s["cell_terrain"] != TERRAIN_ROCK)
            cov["solid_cell_ticks"] += int(heavy.any())
            for i in range(cfg.n_agents):              # MOVE attempts at a heavy (non-rock) solid cell
                if s["agent_alive"][i] == 1 and a[i] == A_MOVE:
                    dy, dx = DIRS[int(s["agent_dir"][i])]
                    y, x = int(s["agent_pos"][i, 0]) + dy, int(s["agent_pos"][i, 1]) + dx
                    if 0 <= y < cfg.height and 0 <= x < cfg.width and heavy[y, x]:
                        cov["blocked_by_solid_matter"] += 1
            s1, ev = ref.step(cfg, params, s, a)
            rep = ref.invariants(cfg, params, s0, s1)
            assert rep["ok"], (cfg.height, seed, int(s1["tick"]), rep)
            # a moving agent never lands on ROCK (blocking by heavy matter is covered by test_ref_actions)
            moved = (s1["agent_pos"] != s["agent_pos"]).any(axis=1) & (s1["agent_alive"] == 1)
            for i in np.flatnonzero(moved):
                assert not (s["cell_terrain"][tuple(s1["agent_pos"][i])] == TERRAIN_ROCK)
            cov["deaths"] += int(ev["died"].sum())
            cov["catalysed_cell"] += int(ev["rx_cell_count"][cat].sum())
            cov["catalysed_agent"] += int(ev["rx_agent_count"][cat].sum())
            cov["endothermic_cell"] += int(ev["rx_cell_count"][endo].sum())
            cov["endothermic_agent"] += int(ev["rx_agent_count"][endo].sum())
            cov["source_emissions"] += int(ev["atoms_in"].sum() > 0)
            cov["ticks"] += 1
            s = s1
        cov["worlds"] += 1
    print("coverage:", cov)
    assert cov["worlds"] >= 10 and cov["ticks"] >= 10 * TICKS
    for k in ("deaths", "solid_cell_ticks", "blocked_by_solid_matter", "catalysed_cell", "catalysed_agent",
              "endothermic_cell", "endothermic_agent", "move_conflicts", "source_emissions"):
        assert cov[k] > 0, (k, cov)


def test_generation_and_rollout_reproducible():
    cfg = DENSE
    outs = []
    for _ in range(2):
        p = gen.generate(cfg, 77)
        s = gen.initial_state(cfg, p, 77)
        gen_rng = np.random.default_rng(5)
        for _ in range(100):
            s, _ = ref.step(cfg, p, s, random_actions(cfg, gen_rng))
        outs.append((p, s))
    for k in outs[0][0]:
        assert np.array_equal(outs[0][0][k], outs[1][0][k])
    for k in outs[0][1]:
        assert np.array_equal(outs[0][1][k], outs[1][1][k])
