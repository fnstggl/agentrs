"""Deterministic stand-ins used to test the kernel without a physics backend.

``dummy_world(cfg, seed)`` returns (params, state0) that match ``schema.param_fields`` / ``schema.state_fields``;
``dummy_step`` is a pure integer transition with the ``ref.step`` signature whose next state depends on every
agent's action, so tampering with one recorded action changes the state at exactly that tick. ``hash_policy`` is a
stateless policy (counter RNG over (seed, tick)); ``CounterLearner`` is a stateful policy with save/load, used to
test learner-state checkpoints. None of this is physics: it only exercises the persistence layer.
"""
from __future__ import annotations

import struct

import numpy as np

from .. import rng, schema
from ..config import ChemistryBudget, WorldConfig


def small_config(**kw) -> WorldConfig:
    base = dict(height=8, width=8, n_agents=3, n_sources=2,
                chemistry=ChemistryBudget(n_atoms=2, n_species=3, n_reactions=4))
    base.update(kw)
    return WorldConfig(**base)


def dummy_world(cfg: WorldConfig, seed: int, n_reactions: int | None = None):
    R = cfg.chemistry.n_reactions if n_reactions is None else n_reactions
    S = cfg.n_sources
    params = {}
    for i, (name, dtype, shape) in enumerate(schema.param_fields(cfg, R, S)):
        n = int(np.prod(shape, dtype=np.int64))
        vals = rng.hash4(np, seed, 0, rng.STREAM_GEN, np.arange(n, dtype=np.uint32) + np.uint32(1000 * i)) % 7
        params[name] = vals.astype(dtype).reshape(shape)
    params["seed"] = np.asarray(seed & 0xFFFFFFFF, dtype=np.uint32)
    state = {}
    for i, (name, dtype, shape) in enumerate(schema.state_fields(cfg)):
        state[name] = np.zeros(shape, dtype=dtype)
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    cells = rng.uniform_int(np, seed, 0, rng.STREAM_INIT, np.arange(A, dtype=np.uint32), H * W)
    state["agent_alive"][:] = 1
    state["agent_pos"][:, 0] = cells // W
    state["agent_pos"][:, 1] = cells % W
    state["agent_energy"][:] = cfg.agent_energy_init
    state["cell_terrain"][:] = (rng.uniform_int(np, seed, 0, rng.STREAM_GEN, np.arange(H * W, dtype=np.uint32),
                                                3)).reshape(H, W)
    state["cell_matter"][:] = (rng.uniform_int(np, seed, 1, rng.STREAM_GEN,
                                               np.arange(H * W * cfg.chemistry.n_species, dtype=np.uint32), 5)
                               ).reshape(H, W, cfg.chemistry.n_species)
    return params, state


def dummy_step(cfg: WorldConfig, params, state, actions):
    """Pure, integer, action-sensitive: returns (new_state, events) like ``ref.step``; ``state`` is not mutated."""
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    t = int(s["tick"])
    A = cfg.n_agents
    a = np.asarray(actions, dtype=np.int32).reshape(A)
    alive = s["agent_alive"] == 1
    H, W = cfg.height, cfg.width
    noise = rng.uniform_int(np, int(params["seed"]), t, rng.STREAM_ENV, np.arange(H * W, dtype=np.uint32), 3)
    s["cell_heat"] = s["cell_heat"] + noise.reshape(H, W)
    s["cell_heat"] = s["cell_heat"] - (s["cell_heat"] >> 3)
    ok = np.zeros(A, dtype=np.int32)
    died = np.zeros(A, dtype=np.int32)
    for i in rng.agent_order(np, int(params["seed"]), t, A):
        if not alive[i]:
            continue
        ai = int(a[i])
        y, x = (int(v) for v in s["agent_pos"][i])
        if ai == schema.A_MOVE:
            dy, dx = schema.DIRS[int(s["agent_dir"][i])]
            ny, nx = min(max(y + dy, 0), H - 1), min(max(x + dx, 0), W - 1)
            s["agent_pos"][i] = (ny, nx)
            ok[i] = int((ny, nx) != (y, x))
        elif ai in (schema.A_TURN_L, schema.A_TURN_R):
            s["agent_dir"][i] = (s["agent_dir"][i] + (3 if ai == schema.A_TURN_L else 1)) % 4
            ok[i] = 1
        else:
            k = ai % cfg.chemistry.n_species
            s["agent_carry"][i, k] += 1
            ok[i] = 1
        s["agent_energy"][i] -= 1 + (ai % 3)
        s["cell_heat"][y, x] += 1 + ai
        s["agent_last_action"][i] = ai
        s["agent_last_ok"][i] = ok[i]
        if s["agent_energy"][i] <= 0:
            s["agent_energy"][i] = 0
            s["agent_alive"][i] = 0
            died[i] = 1
    s["agent_age"] = s["agent_age"] + s["agent_alive"]
    e_in = int(noise.sum())
    s["ledger_energy_in"] = np.asarray(int(s["ledger_energy_in"]) + e_in, dtype=np.int64)
    s["tick"] = np.asarray(t + 1, dtype=np.int64)
    R = int(np.shape(params["rx_reactants"])[0])
    events = {
        "actions": a.copy(), "ok": ok, "died": died,
        "rx_cell_count": (np.arange(R, dtype=np.int32) * (t % 3)).astype(np.int32),
        "rx_agent_count": np.zeros(R, dtype=np.int32),
        "energy_in": np.asarray(e_in, dtype=np.int64), "energy_out": np.asarray(0, dtype=np.int64),
        "atoms_in": np.zeros(cfg.chemistry.n_atoms, dtype=np.int64),
    }
    return s, events


def hash_policy(cfg: WorldConfig, seed: int):
    """Stateless random policy: actions are a pure function of (seed, tick)."""
    n = schema.n_actions(cfg)

    def policy(state):
        t = int(state["tick"])
        return rng.uniform_int(np, seed, t, rng.STREAM_LEARNER, np.arange(cfg.n_agents, dtype=np.uint32), n)
    return policy


class CounterLearner:
    """A stateful toy learner: its actions depend on an internal accumulator updated from every observed state,
    so resuming with the wrong learner state changes the action stream."""

    def __init__(self, cfg: WorldConfig, seed: int):
        self.cfg, self.seed, self.acc, self.steps = cfg, seed, 0, 0

    def act(self, state):
        self.acc = (self.acc * 31 + int(np.asarray(state["cell_heat"]).sum()) + int(state["tick"])) & 0xFFFFFFFF
        self.steps += 1
        n = schema.n_actions(self.cfg)
        return rng.uniform_int(np, self.seed ^ self.acc, int(state["tick"]), rng.STREAM_LEARNER,
                               np.arange(self.cfg.n_agents, dtype=np.uint32), n)

    def save(self) -> bytes:
        return b"CTRL" + struct.pack("<QQ", self.acc, self.steps)

    def load(self, data: bytes) -> None:
        assert data[:4] == b"CTRL"
        self.acc, self.steps = struct.unpack("<QQ", data[4:20])
