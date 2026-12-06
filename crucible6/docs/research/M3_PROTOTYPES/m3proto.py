"""M3 prototype layer (throwaway, not src code): the contract v3 DRAFT communication / sensing / transfer additions
wrapped around the REAL v2 reference transition (`crucible6.ref.step.step`, contract v2 + lead rulings).

What is implemented here, and how it deviates from the draft's exact tick order (documented, prototype-only):
  * Parallel utterance channel (draft 3.3/3.5): every agent submits `utter[A, B]` (0 = silent, s + 1) with its
    action; the cost `utter_cost` per non-silent symbol is charged BEFORE the ref step (draft: at the agent's turn,
    after its physical action) as heat at the agent's cell (conserving), unaffordable utterances are silent;
    delivery uses end-of-tick positions and the Chebyshev range (draft 3.6), as the draft specifies.
  * Delivery conditions for the evaluation controls (draft 8.3): intact, ablated (receivers get silence, senders
    still pay), shuffled (each sender's stream replaced by the same sender's stream from another episode, same
    tick), random (each non-silent utterance replaced by a draw from that sender's empirical marginal).
  * Sensor profiles (draft 4): `perceive(i)` returns exactly what agent i's profile senses (radius, visible species,
    compass, assay) plus the messages delivered to it; Track D scripts read ONLY this (never the state), so the
    information asymmetry is real.
  * TRANSFER_E (draft 3.7) is applied as a pre-step phase (draft: inside step 2); pooled PUSH (draft 3.8) is
    prototyped in mechanics.py (`resolve_pooled`, applied to the state between reference steps; draft: step 2b).
Every tick checks the v2 energy/atom invariants of `crucible6.ref.invariants` (communication costs are heat).
"""
from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "src"))

from crucible6 import schema  # noqa: E402
from crucible6.ref.invariants import invariants  # noqa: E402
from crucible6.ref.step import step as ref_step  # noqa: E402

DIRS = schema.DIRS


@dataclass(frozen=True)
class Profile:
    """Draft section 4: what a body senses. species_visible None = all species."""
    radius: int = 3
    species_visible: tuple | None = None
    compass: bool = True
    assay: bool = False


@dataclass(frozen=True)
class Comm:
    bandwidth: int = 2           # B symbols per tick
    alphabet: int = 4            # S
    comm_range: int = -1         # Chebyshev radius, -1 = unlimited
    utter_cost: int = 1          # energy per non-silent symbol


@dataclass
class EpisodeLog:
    sent: list = field(default_factory=list)          # per tick: int[A, B] as sent (after affordability)
    delivered: list = field(default_factory=list)     # per tick: {receiver: [(sender, symbols tuple)]}
    actions: list = field(default_factory=list)


class M3World:
    def __init__(self, cfg, params, state, comm: Comm, profiles, condition="intact", bank=None, rng_seed=0):
        self.cfg, self.P, self.st = cfg, params, state
        self.s0 = copy.deepcopy(state)
        self.comm, self.profiles = comm, list(profiles)
        self.condition = condition
        self.bank = bank                     # shuffled: sent streams of another episode; random: per-sender marginals
        self.rng = np.random.default_rng(rng_seed)
        self.inbox = {i: [] for i in range(cfg.n_agents)}
        self.log = EpisodeLog()
        self.inv_fail = 0
        self.comm_energy = np.zeros(cfg.n_agents, np.int64)
        self.received_e = np.zeros(cfg.n_agents, np.int64)

    # ------------------------------------------------------------------------------------------ one tick
    def tick(self, actions, utter=None, transfers=()):
        cfg, A = self.cfg, self.cfg.n_agents
        B = self.comm.bandwidth
        utter = np.zeros((A, B), np.int64) if utter is None else np.asarray(utter, np.int64).reshape(A, B)
        st = copy.deepcopy(self.st)
        # TRANSFER_E (draft 3.7): giver i -> alive agent on its front cell; prototype pre-step phase
        for i, n in transfers:
            y, x = st["agent_pos"][i]
            fy, fx = y + DIRS[st["agent_dir"][i]][0], x + DIRS[st["agent_dir"][i]][1]
            for j in range(A):
                if j != i and st["agent_alive"][j] and tuple(st["agent_pos"][j]) == (fy, fx):
                    n = int(min(n, st["agent_energy"][i] - 1))
                    if n > 0:
                        st["agent_energy"][i] -= n
                        room = cfg.agent_energy_cap - int(st["agent_energy"][j])
                        st["agent_energy"][j] += min(n, room)
                        st["cell_heat"][fy, fx] += n - min(n, room)
                        self.received_e[j] += min(n, room)
        # utterance costs (paid as heat at the speaker's cell); unaffordable -> silent
        sent = np.zeros((A, B), np.int64)
        for i in range(A):
            if not st["agent_alive"][i]:
                continue
            n = int((utter[i] > 0).sum())
            c = n * self.comm.utter_cost
            if n and st["agent_energy"][i] > c:
                st["agent_energy"][i] -= c
                y, x = st["agent_pos"][i]
                st["cell_heat"][y, x] += c
                self.comm_energy[i] += c
                sent[i] = utter[i]
        s1, ev = ref_step(self.cfg, self.P, st, np.asarray(actions, np.int64))
        inv = invariants(self.cfg, self.P, self.s0, s1)
        if not inv["ok"]:
            self.inv_fail += 1
        self.st = s1
        t = len(self.log.sent)
        self.log.sent.append(sent.copy())
        self.log.actions.append(list(map(int, actions)))
        # delivery under the experimental condition
        content = sent.copy()
        if self.condition == "ablated":
            content[:] = 0
        elif self.condition == "shuffled":
            other = self.bank["streams"]
            content = other[t].copy() if t < len(other) else np.zeros_like(sent)
        elif self.condition == "random":
            for i in range(A):
                if (sent[i] > 0).any():
                    marg = self.bank["marginals"].get(i)
                    if marg:
                        content[i] = np.asarray(marg[self.rng.integers(len(marg))], np.int64)
        pos = s1["agent_pos"]
        self.inbox = {j: [] for j in range(A)}
        for i in range(A):
            if not (content[i] > 0).any() or not s1["agent_alive"][i]:
                continue
            for j in range(A):
                if j == i or not s1["agent_alive"][j]:
                    continue
                d = int(np.abs(pos[i] - pos[j]).max())
                if self.comm.comm_range < 0 or d <= self.comm.comm_range:
                    self.inbox[j].append((i, tuple(int(v) for v in content[i])))
        self.log.delivered.append(copy.deepcopy(self.inbox))
        return ev

    # ------------------------------------------------------------------------------------------ perception
    def perceive(self, i):
        """Draft section 4: only what agent i's profile senses (world-frame offsets require the compass sensor;
        every prototype profile has one) and the messages delivered to it."""
        st, prof, P = self.st, self.profiles[i], self.P
        H, W, K = self.cfg.height, self.cfg.width, self.cfg.chemistry.n_species
        y, x = (int(v) for v in st["agent_pos"][i])
        vis = np.ones(K, bool) if prof.species_visible is None else np.isin(np.arange(K), prof.species_visible)
        cells = {}
        for dy in range(-prof.radius, prof.radius + 1):
            for dx in range(-prof.radius, prof.radius + 1):
                cy, cx = y + dy, x + dx
                if not (0 <= cy < H and 0 <= cx < W):
                    cells[(dy, dx)] = {"oob": True}
                    continue
                m = np.where(vis, st["cell_matter"][cy, cx], 0)
                info = {"oob": False, "matter": m, "rock": bool(st["cell_terrain"][cy, cx] == schema.TERRAIN_ROCK),
                        "excited": int(st["cell_excite"][cy, cx]) if "cell_excite" in st else 0}
                if prof.assay:
                    info["assay"] = assay(P, st["cell_matter"][cy, cx])
                cells[(dy, dx)] = info
        agents = [(int(st["agent_pos"][j][0]) - y, int(st["agent_pos"][j][1]) - x)
                  for j in range(self.cfg.n_agents)
                  if j != i and st["agent_alive"][j] and max(abs(int(st["agent_pos"][j][0]) - y),
                                                             abs(int(st["agent_pos"][j][1]) - x)) <= prof.radius]
        return {"cells": cells, "agents": agents, "dir": int(st["agent_dir"][i]) if prof.compass else None,
                "energy": int(st["agent_energy"][i]), "denergy": int(st["agent_last_denergy"][i]),
                "last_ok": int(st["agent_last_ok"][i]), "carry": st["agent_carry"][i].copy(),
                "inbox": list(self.inbox[i])}


def assay(P, m):
    """Draft 4.2 assay sensor: the largest energy an agent REACT would release from this cell's contents."""
    best = 0
    for r in range(P["rx_reactants"].shape[0]):
        if np.all(m >= P["rx_reactants"][r]) and (P["rx_catalyst"][r] < 0 or m[P["rx_catalyst"][r]] >= 1):
            best = max(best, int(P["rx_delta_e"][r]))
    return best


# ---------------------------------------------------------------------------------------------- script helpers
def turn_to(dir_now, d):
    """Action that rotates towards world direction d (TURN_R if one step clockwise, else TURN_L)."""
    return schema.A_TURN_R if (d - dir_now) % 4 == 1 else schema.A_TURN_L


def step_towards(view, d):
    """MOVE if facing world direction d, else turn."""
    return schema.A_MOVE if view["dir"] == d else turn_to(view["dir"], d)


def dir_of(dy, dx):
    return DIRS.index((dy, dx))


# ---------------------------------------------------------------------------------------------- statistics
def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean paired difference a - b with a 95% percentile bootstrap CI and a sign-flip permutation p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    boots = d[idx].mean(1)
    flips = rng.choice([-1.0, 1.0], (n, len(d)))
    null = (flips * d).mean(1)
    p = (1 + int((np.abs(null) >= abs(d.mean())).sum())) / (n + 1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_signflip": p, "n": int(len(d))}
