"""Deterministic test controllers for engineering acceptance (not learners; never evidence of learning).

* ``HashRandomPolicy(cfg, seed)``: uniform over every elementary action id, a pure function of (seed, tick, slot).
* ``ChemistPolicy(cfg, params, seed)``: a PRIVILEGED, stateless, interaction-heavy controller: it reads the hidden
  reaction table (allowed for a test controller, never for a learner) and REACTs when its carried matter enables a
  reaction, GRASPs reactants/catalysts in front of it, RELEASEs, moves, turns, heats and emits. It exercises the
  chemistry, death, solid-cell and conflict paths far more than a random policy does.
* ``OnlineLearner(cfg, params, seed)``: a STATEFUL stand-in learner with integer state (per agent slot, a running
  value estimate per action updated from ``agent_last_denergy``), epsilon-greedy with ChemistPolicy exploration.
  Its state changes every tick and determines its actions, so a restore that loses or corrupts learner state is
  visible in the world trajectory (E1/E12 joint world + learner checkpoints). ``save()``/``load()`` give bytes.

All randomness is ``rng.hash4`` on ``rng.STREAM_LEARNER`` (reserved for learner-side helpers; the world never reads
it) with disjoint index ranges per controller; no ``np.random``.
"""
from __future__ import annotations

import struct

import numpy as np

from .. import rng, schema
from ..config import WorldConfig
from ..schema import A_MOVE, A_TURN_L, A_TURN_R, A_WAIT, DIRS, TERRAIN_ROCK

_U32 = 4294967296.0


def uniforms(seed: int, tick: int, base: int, n: int) -> np.ndarray:
    """n floats in [0, 1) from hash4(seed, tick, STREAM_LEARNER, base + j)."""
    idx = (np.arange(n, dtype=np.uint64) + np.uint64(base)).astype(np.uint32)
    h = rng.hash4(np, np.uint32(int(seed) & 0xFFFFFFFF), np.int64(tick), rng.STREAM_LEARNER, idx)
    return h.astype(np.float64) / _U32


class HashRandomPolicy:
    BASE = 0

    def __init__(self, cfg: WorldConfig, seed: int):
        self.cfg, self.seed, self.n = cfg, int(seed) & 0xFFFFFFFF, schema.n_actions(cfg)

    def __call__(self, state) -> np.ndarray:
        A = self.cfg.n_agents
        idx = (np.arange(A, dtype=np.uint64) + np.uint64(self.BASE)).astype(np.uint32)
        return rng.uniform_int(np, np.uint32(self.seed), np.int64(int(state["tick"])), rng.STREAM_LEARNER, idx, self.n)


class ChemistPolicy:
    BASE = 1 << 20
    P_REACT, P_GRASP, P_RELEASE = 0.85, 0.75, 0.06

    def __init__(self, cfg: WorldConfig, params, seed: int):
        self.cfg, self.seed = cfg, int(seed) & 0xFFFFFFFF
        K = cfg.chemistry.n_species
        self.reac = np.asarray(params["rx_reactants"]).astype(np.int64)
        self.cat = np.asarray(params["rx_catalyst"]).astype(np.int64)
        de = np.asarray(params["rx_delta_e"]).astype(np.int64)
        useful, wanted = np.zeros(K, bool), np.zeros(K, bool)
        for r in range(self.reac.shape[0]):
            useful |= self.reac[r] > 0
            if self.cat[r] >= 0:
                useful[self.cat[r]] = True
            if de[r] > cfg.react_cost:
                wanted |= self.reac[r] > 0
                if self.cat[r] >= 0:
                    wanted[self.cat[r]] = True
        self.useful, self.wanted = useful, wanted
        self.a_react, self.a_heat = schema.a_react(cfg), schema.a_heat(cfg)

    def __call__(self, state) -> np.ndarray:
        cfg = self.cfg
        A, H, W, S = cfg.n_agents, cfg.height, cfg.width, cfg.n_symbols
        t = int(state["tick"])
        u = uniforms(self.seed, t, self.BASE, A * 6).reshape(A, 6)
        acts = np.zeros(A, dtype=np.int32)
        alive, carry = state["agent_alive"], state["agent_carry"]
        pos, dirs = state["agent_pos"], state["agent_dir"]
        terrain, matter = state["cell_terrain"], state["cell_matter"]
        R = self.reac.shape[0]
        for i in range(A):
            if not alive[i]:
                continue
            c = np.asarray(carry[i], dtype=np.int64)
            if R and u[i, 0] < self.P_REACT:
                ok = (c[None, :] >= self.reac).all(axis=1) & ((self.cat < 0) | (c[np.maximum(self.cat, 0)] >= 1))
                if ok.any():
                    acts[i] = self.a_react
                    continue
            dy, dx = DIRS[int(dirs[i])]
            fy, fx = int(pos[i, 0]) + dy, int(pos[i, 1]) + dx
            if (0 <= fy < H and 0 <= fx < W and terrain[fy, fx] != TERRAIN_ROCK and c.sum() < cfg.carry_cap
                    and u[i, 1] < self.P_GRASP):
                m = matter[fy, fx]
                cand = np.flatnonzero((m > 0) & self.wanted)
                if cand.size == 0:
                    cand = np.flatnonzero((m > 0) & self.useful)
                if cand.size:
                    acts[i] = schema.a_grasp(cfg, int(cand[int(u[i, 2] * cand.size)]))
                    continue
            held = np.flatnonzero(c > 0)
            if held.size and u[i, 3] < self.P_RELEASE:
                acts[i] = schema.a_release(cfg, int(held[int(u[i, 2] * held.size)]))
                continue
            r = u[i, 4]
            if r < 0.50:
                acts[i] = A_MOVE
            elif r < 0.65:
                acts[i] = A_TURN_L
            elif r < 0.80:
                acts[i] = A_TURN_R
            elif r < 0.88:
                acts[i] = self.a_heat
            elif r < 0.96:
                acts[i] = schema.a_emit(cfg, int(u[i, 5] * S))
            else:
                acts[i] = A_WAIT
        return acts


class OnlineLearner:
    BASE = 2 << 20
    MAGIC = b"C6OL"

    def __init__(self, cfg: WorldConfig, params, seed: int, eps_permille: int = 400):
        self.cfg, self.seed, self.eps = cfg, int(seed) & 0xFFFFFFFF, int(eps_permille)
        A, n = cfg.n_agents, schema.n_actions(cfg)
        self.q = np.zeros((A, n), dtype=np.int64)        # fixed point (x256) running mean of denergy per action
        self.count = np.zeros((A, n), dtype=np.int64)
        self.steps = 0
        self.explore = ChemistPolicy(cfg, params, self.seed ^ 0x5BD1E995)

    def act(self, state) -> np.ndarray:
        t = int(state["tick"])
        A = self.cfg.n_agents
        if t > 0:
            la = np.asarray(state["agent_last_action"])
            de = np.asarray(state["agent_last_denergy"]).astype(np.int64)
            for i in range(A):
                if state["agent_alive"][i]:
                    a = int(la[i])
                    self.q[i, a] += ((de[i] << 8) - self.q[i, a]) >> 3
                    self.count[i, a] += 1
        exp = self.explore(state)
        u = rng.hash4(np, np.uint32(self.seed), np.int64(t), rng.STREAM_LEARNER,
                      (np.arange(A, dtype=np.uint64) + np.uint64(self.BASE)).astype(np.uint32))
        greedy = np.argmax(self.q, axis=1).astype(np.int32)
        acts = np.where((u % np.uint32(1000)).astype(np.int64) < self.eps, exp, greedy).astype(np.int32)
        self.steps += 1
        return acts

    __call__ = act

    def save(self) -> bytes:
        A, n = self.q.shape
        return (self.MAGIC + struct.pack("<qqq", self.steps, A, n) + self.q.astype("<i8").tobytes()
                + self.count.astype("<i8").tobytes())

    def load(self, data: bytes) -> None:
        if data[:4] != self.MAGIC:
            raise ValueError("not an OnlineLearner state")
        steps, A, n = struct.unpack("<qqq", data[4:28])
        if (A, n) != self.q.shape:
            raise ValueError(f"learner state shape {(A, n)} != {self.q.shape}")
        k = A * n * 8
        self.q = np.frombuffer(data[28:28 + k], dtype="<i8").reshape(A, n).astype(np.int64)
        self.count = np.frombuffer(data[28 + k:28 + 2 * k], dtype="<i8").reshape(A, n).astype(np.int64)
        self.steps = int(steps)


POLICIES = ("random", "chemist")


def make_policy(name: str, cfg: WorldConfig, params, seed: int):
    if name == "random":
        return HashRandomPolicy(cfg, seed)
    if name == "chemist":
        return ChemistPolicy(cfg, params, seed)
    raise ValueError(f"unknown policy {name!r}")


__all__ = ["HashRandomPolicy", "ChemistPolicy", "OnlineLearner", "make_policy", "POLICIES", "uniforms"]
