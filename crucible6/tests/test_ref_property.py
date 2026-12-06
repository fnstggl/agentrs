"""Property test: for arbitrary schema-valid states (random matter, heat, carries, energies near zero, agents packed
together) on generated small worlds and arbitrary actions, one reference step conserves energy and atoms exactly,
keeps every quantity non-negative, never stacks agents, never moves an agent into a solid cell, and is pure."""
import dataclasses

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from crucible6 import gen, ref
from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.schema import A_MOVE, DIRS, TERRAIN_ROCK

CFG = WorldConfig(height=8, width=8, n_agents=6, solid_mass=80, n_sources=4, source_period_range=(1, 3),
                  chemistry=dataclasses.replace(ChemistryBudget(), n_species=8, n_reactions=12, p_catalysed=0.5))


def random_state(cfg, params, r):
    s = gen.initial_state(cfg, params, int(r.integers(0, 2 ** 31)))
    H, W, K, A = cfg.height, cfg.width, cfg.chemistry.n_species, cfg.n_agents
    rock = s["cell_terrain"] == TERRAIN_ROCK
    matter = r.integers(0, 6, (H, W, K)) * (r.random((H, W, K)) < 0.4)
    matter[rock] = 0
    heat = r.integers(0, 400, (H, W))
    free = np.flatnonzero(~rock.reshape(-1))
    cells = r.choice(free, size=A, replace=False)
    s = dict(s, tick=np.int64(r.integers(0, 10 ** 6)), cell_matter=matter.astype(np.int32),
             cell_heat=heat.astype(np.int32),
             agent_alive=(r.random(A) < 0.85).astype(np.int32),
             agent_pos=np.stack([cells // W, cells % W], axis=1).astype(np.int32),
             agent_dir=r.integers(0, 4, A).astype(np.int32),
             agent_energy=np.where(r.random(A) < 0.4, r.integers(0, 4, A), r.integers(0, 3000, A)).astype(np.int32),
             agent_carry=r.integers(0, 4, (A, K)).astype(np.int32))
    s["agent_energy"] = np.where(s["agent_alive"] == 1, s["agent_energy"], 0).astype(np.int32)
    s["agent_carry"] = np.where(s["agent_alive"][:, None] == 1, s["agent_carry"], 0).astype(np.int32)
    return s


@settings(max_examples=150, deadline=None)
@given(st.integers(0, 2 ** 32 - 1), st.integers(0, 2 ** 32 - 1))
def test_one_step_invariants_on_arbitrary_states(world_seed, state_seed):
    params = gen.generate(CFG, world_seed % 64)
    r = np.random.default_rng(state_seed)
    s0 = random_state(CFG, params, r)
    snap = {k: np.array(v, copy=True) for k, v in s0.items()}
    actions = np.where(r.random(CFG.n_agents) < 0.3, A_MOVE,
                       r.integers(0, CFG.n_actions, CFG.n_agents)).astype(np.int32)
    s1, ev = ref.step(CFG, params, s0, actions)
    rep = ref.invariants(CFG, params, s0, s1)
    assert rep["ok"], rep
    for k in s0:
        assert np.array_equal(s0[k], snap[k])
    mass = s0["cell_matter"].astype(np.int64) @ params["species_mass"].astype(np.int64)
    solid0 = (s0["cell_terrain"] == TERRAIN_ROCK) | (mass >= CFG.solid_mass)
    K = CFG.chemistry.n_species
    grasped_from = set()
    for j in range(CFG.n_agents):
        if 4 <= actions[j] < 4 + K and ev["ok"][j] == 1:
            dy, dx = DIRS[int(s1["agent_dir"][j])]
            grasped_from.add((int(s1["agent_pos"][j, 0]) + dy, int(s1["agent_pos"][j, 1]) + dx))
    for i in range(CFG.n_agents):
        if s1["agent_alive"][i] == 1 or ev["died"][i] == 1:
            moved = not np.array_equal(s1["agent_pos"][i], s0["agent_pos"][i])
            if moved:
                dy, dx = DIRS[int(s0["agent_dir"][i])]
                assert tuple(s1["agent_pos"][i]) == (s0["agent_pos"][i, 0] + dy, s0["agent_pos"][i, 1] + dx)
                assert actions[i] == A_MOVE and ev["ok"][i] == 1
                # a destination solid at tick start can only be entered after another agent grasped from it
                y, x = (int(v) for v in s1["agent_pos"][i])
                if solid0[y, x]:
                    assert s0["cell_terrain"][y, x] != TERRAIN_ROCK and (y, x) in grasped_from
    assert (ev["ok"][s0["agent_alive"] == 0] == 0).all()
    # contract v1.1 (C4): denergy for every agent alive at the start of the tick, deaths included
    expect = np.where(s0["agent_alive"] == 1, s1["agent_energy"].astype(np.int64) - s0["agent_energy"], 0)
    assert np.array_equal(s1["agent_last_denergy"], expect)
