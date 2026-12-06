"""Track D (scripted, privileged-design, honest-perception) episodes on the REFERENCE v3 transition, reproducing the
M3 prototypes (docs/research/M3_PROTOTYPES/asymmetry.py): scout / forager (private location), expert / novice
(private law knowledge, assay body), AND-gated pair (joint action through a v2 AND circuit). Communication is the
v3 parallel channel of ``ref.step`` (utterance cost after the action, range, line of sight, profiles) and delivery
is ``ref.step3.inbox`` of the end-of-tick state; scripts read ONLY ``perceive`` (their own profile) plus the
messages delivered to them. Conditions: intact, ablated (receivers get silence; senders still choose and pay).
Track D shows the world rewards communication; it is never evidence that a learner discovers it.
"""
from __future__ import annotations

import copy

import numpy as np

from .. import schema
from ..config import M2Config
from ..gen import schema3
from ..gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
from ..gen.schema3 import M3Config, SensorProfile
from ..schema import DIRS, TERRAIN_ROCK
from .invariants import invariants
from .step import step
from .step3 import inbox

N_, E_, S_, W_ = 0, 1, 2, 3
WAIT, MOVE = schema.A_WAIT, schema.A_MOVE


def assay(params, m) -> int:
    """v3 4.3: the best energy an agent REACT on this content could release (0 if none)."""
    best = 0
    for r in range(params["rx_reactants"].shape[0]):
        if np.all(m >= params["rx_reactants"][r]) and (params["rx_catalyst"][r] < 0 or m[params["rx_catalyst"][r]] >= 1):
            best = max(best, int(params["rx_delta_e"][r]))
    return best


class World3:
    """A reference-v3 run with per-tick invariants, an inbox per agent and a delivery condition: "intact",
    "ablated" (receivers get silence) or a receiver-side filter ``f(tick, sent[A, B]) -> [A, B] | [A, A, B]``
    (``ref.step3.inbox``; e.g. an evalx.comm.controls.OnlineControl bound to an episode)."""

    def __init__(self, cfg, params, state, condition="intact"):
        self.cfg, self.P, self.st = cfg, params, state
        self.s0 = copy.deepcopy(state)
        self.condition = condition
        self.inbox = {i: [] for i in range(cfg.n_agents)}
        self.inv_fail = 0
        self.comm_energy = np.zeros(cfg.n_agents, np.int64)
        self.sent = []

    def tick(self, actions, utter):
        cfg = self.cfg
        utter = np.asarray(utter, np.int64).reshape(cfg.n_agents, schema3.bandwidth(cfg))
        s1, ev = step(cfg, self.P, self.st, np.asarray(actions, np.int32), utter=utter)
        if not invariants(cfg, self.P, self.s0, s1)["ok"]:
            self.inv_fail += 1
        sent = np.asarray(ev["utter"])
        self.comm_energy += (sent > 0).sum(axis=1) * cfg.m3.utter_cost
        self.sent.append(sent.copy())
        self.st = s1
        t = int(s1["tick"]) - 1
        filt = (None if self.condition == "intact" else np.zeros_like if self.condition == "ablated" else
                (lambda sent: self.condition(t, sent)))
        box = inbox(cfg, self.P, s1, filt)                       # [receiver, sender, B]
        self.inbox = {j: [(i, tuple(int(v) for v in box[j, i])) for i in range(cfg.n_agents) if box[j, i].any()]
                      for j in range(cfg.n_agents)}
        return ev

    def perceive(self, i):
        """Only what agent i's profile senses (radius, visible species, compass, assay) plus delivered messages."""
        cfg, st, P = self.cfg, self.st, self.P
        prof = cfg.m3.profiles[int(P["agent_profile"][i])]
        r = schema3.profile_radius(cfg, int(P["agent_profile"][i]))
        vis = P["profile_species_mask"][int(P["agent_profile"][i])] > 0
        H, W = cfg.height, cfg.width
        y, x = (int(v) for v in st["agent_pos"][i])
        cells = {}
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                cy, cx = y + dy, x + dx
                if not (0 <= cy < H and 0 <= cx < W):
                    cells[(dy, dx)] = {"oob": True}
                    continue
                info = {"oob": False, "matter": np.where(vis, st["cell_matter"][cy, cx], 0),
                        "rock": bool(st["cell_terrain"][cy, cx] == TERRAIN_ROCK),
                        "excited": int(st["cell_excite"][cy, cx]) if "cell_excite" in st else 0}
                if prof.assay:
                    info["assay"] = assay(P, st["cell_matter"][cy, cx])
                cells[(dy, dx)] = info
        agents = []
        if prof.agents:
            for j in range(cfg.n_agents):
                if j != i and st["agent_alive"][j]:
                    rel = (int(st["agent_pos"][j][0]) - y, int(st["agent_pos"][j][1]) - x)
                    if max(abs(rel[0]), abs(rel[1])) <= r:
                        agents.append(rel)
        return {"cells": cells, "agents": agents, "dir": int(st["agent_dir"][i]) if prof.compass else None,
                "energy": int(st["agent_energy"][i]), "denergy": int(st["agent_last_denergy"][i]),
                "last_ok": int(st["agent_last_ok"][i]), "carry": st["agent_carry"][i].copy(),
                "inbox": list(self.inbox[i])}


# ---------------------------------------------------------------------------------------------- script helpers
def turn_to(dir_now, d):
    return schema.A_TURN_R if (d - dir_now) % 4 == 1 else schema.A_TURN_L


def step_towards(view, d):
    return MOVE if view["dir"] == d else turn_to(view["dir"], d)


def dir_of(dy, dx):
    return DIRS.index((dy, dx))


def approach(view, rel):
    """Action bringing the agent 4-adjacent to world offset rel and facing it; None when ready."""
    dy, dx = rel
    if abs(dy) + abs(dx) == 1:
        d = dir_of(dy, dx)
        return None if view["dir"] == d else turn_to(view["dir"], d)
    if dy == 0 and dx == 0:
        for d in range(4):
            c = view["cells"].get(DIRS[d])
            if c is not None and not c.get("oob"):
                return step_towards(view, d)
    if dx != 0 and abs(dx) >= abs(dy):
        return step_towards(view, E_ if dx > 0 else W_)
    return step_towards(view, S_ if dy > 0 else N_)


def _v2():
    return M2Config(law_conditions=False)


# =============================================================================================== scout / forager
F, A_, B_, D_, Q_ = range(5)


def build_scout_forager(seed):
    rng = np.random.default_rng(1000 + seed)
    H = W = 23
    m3 = M3Config(bandwidth=2, comm_range=-1, utter_cost=1, push_pool=False,
                  profiles=(SensorProfile(radius=11, compass=True), SensorProfile(radius=1, compass=True)),
                  agent_profile=(0, 1))
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=5, n_atoms=2, n_symbols=3, m2=_v2(), m3=m3, view=23,
                      rad_shift=6, agent_energy_cap=4000)
    P = tiny_params(cfg, [[1, 1], [1, 0], [0, 1], [2, 0], [0, 2]], mu=[60, 10, 10, 20, 20],
                    reactions=[{"reactants": {F: 1}, "products": {A_: 1, B_: 1}, "activation": 250}],
                    sun=np.ones((H, W)), terrain_cond=(8, 1, 12))
    matter = np.zeros((H, W, 5), np.int32)
    while True:
        food = tuple(int(v) for v in rng.integers(0, H, 2))
        start = tuple(int(v) for v in rng.integers(0, H, 2))
        if max(abs(food[0] - start[0]), abs(food[1] - start[1])) >= 7 and start != (11, 11) and food != (11, 11):
            break
    matter[food][F] = 10
    for _ in range(4):
        c = tuple(int(v) for v in rng.integers(0, H, 2))
        if c != food:
            matter[c][rng.choice([D_, Q_])] += 4
    st = tiny_state(cfg, matter=matter, heat=np.full((H, W), 64),
                    agents=[{"pos": (11, 11), "dir": 0, "energy": 1000},
                            {"pos": start, "dir": int(rng.integers(4)), "energy": 1000}])
    return cfg, P, st, {"food": food}


class Scout:
    """Says (vertical, horizontal) of the food relative to the forager (1 north|west, 2 south|east, 3 within 1)."""

    def act(self, view):
        food = [rel for rel, c in view["cells"].items() if not c.get("oob") and c["matter"][F] > 0]
        if not food or not view["agents"]:
            return WAIT, [0, 0]
        fy, fx = food[0]
        ay, ax = view["agents"][0]
        dy, dx = fy - ay, fx - ax
        if max(abs(dy), abs(dx)) <= 1:
            return WAIT, [0, 0]
        v = 1 if dy < -1 else (2 if dy > 1 else 3)
        h = 1 if dx < -1 else (2 if dx > 1 else 3)
        return WAIT, [v, h]


class Forager:
    """Eats visible food; else follows the latest message; else a boustrophedon sweep (row spacing 3)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.hdir, self.vdir, self.shift = E_, S_, 0

    def act(self, view):
        cfg = self.cfg
        if view["carry"][F] >= 1:
            return schema.a_react(cfg), [0, 0]
        food = [rel for rel, c in view["cells"].items() if not c.get("oob") and c["matter"][F] > 0]
        if food:
            rel = min(food, key=lambda r: abs(r[0]) + abs(r[1]))
            a = approach(view, rel)
            return (schema.a_grasp(cfg, F) if a is None else a), [0, 0]
        for _, sym in view["inbox"][-1:]:
            v, h = sym
            d = N_ if v == 1 else S_ if v == 2 else W_ if h == 1 else E_ if h == 2 else None
            if d is not None:
                return step_towards(view, d), [0, 0]
        return self.sweep(view), [0, 0]

    def sweep(self, view):
        def oob(d):
            return view["cells"][DIRS[d]].get("oob", False)
        if self.shift > 0:
            if oob(self.vdir):
                self.vdir = N_ if self.vdir == S_ else S_
                self.shift = 0
            else:
                a = step_towards(view, self.vdir)
                if a == MOVE:
                    self.shift -= 1
                return a
        if oob(self.hdir):
            self.hdir = W_ if self.hdir == E_ else E_
            self.shift = 3
            return self.sweep(view)
        return step_towards(view, self.hdir)


# =============================================================================================== expert / novice
SA, SB, C0, C1, C2, C3 = range(6)
CANDS = (C0, C1, C2, C3)


def build_expert_novice(seed):
    rng = np.random.default_rng(2000 + seed)
    H = W = 15
    m3 = M3Config(bandwidth=1, comm_range=-1, utter_cost=1, push_pool=False,
                  profiles=(SensorProfile(radius=14, compass=True, assay=True), SensorProfile(radius=3, compass=True)),
                  agent_profile=(0, 1))
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=6, n_atoms=2, n_symbols=6, m2=_v2(), m3=m3, view=29,
                      rad_shift=6, agent_energy_cap=4000)
    roles = rng.permutation(["exo", "endo", "inert", "inert"])
    role = dict(zip(CANDS, roles))
    base = {"exo": 60, "endo": 5, "inert": 20}
    mu = {SA: 10, SB: 10, C0: base[role[C0]], C1: base[role[C1]], C2: base[role[C2]]}
    delta = {"exo": 40, "endo": -15}
    mu[C3] = mu[C1] + 10 + delta.get(role[C3], 0) if role[C3] != "inert" else 20 + mu[C1]
    products = {C0: {SA: 1, SB: 1}, C1: {SA: 2}, C2: {SB: 2}, C3: {C1: 1, SB: 1}}
    reactions = [{"reactants": {k: 1}, "products": products[k], "activation": 250} for k in CANDS
                 if role[k] != "inert"]
    P = tiny_params(cfg, [[1, 0], [0, 1], [1, 1], [2, 0], [0, 2], [2, 1]], mu=[mu[k] for k in range(6)],
                    reactions=reactions, sun=np.ones((H, W)), terrain_cond=(8, 1, 12))
    novice = (7, 7)
    ring = [(novice[0] + dy, novice[1] + dx) for dy in range(-3, 4) for dx in range(-3, 4)
            if max(abs(dy), abs(dx)) in (2, 3)]
    cells = [ring[j] for j in rng.choice(len(ring), 4, replace=False)]
    matter = np.zeros((H, W, 6), np.int32)
    for k, c in zip(CANDS, cells):
        matter[c][k] = 20
    expert = (1, 1) if rng.random() < 0.5 else (13, 13)
    st = tiny_state(cfg, matter=matter, heat=np.full((H, W), 64),
                    agents=[{"pos": expert, "dir": 0, "energy": 1000},
                            {"pos": novice, "dir": int(rng.integers(4)), "energy": 1000}])
    fuel = [k for k in CANDS if role[k] == "exo"][0]
    return cfg, P, st, {"fuel": fuel}


class Expert:
    """Names (species + 1) the content with the highest positive assay, for its first 10 ticks."""

    def __init__(self):
        self.t = 0

    def act(self, view):
        self.t += 1
        if self.t > 10:
            return WAIT, [0]
        best = max(((c["assay"], rel) for rel, c in view["cells"].items() if not c.get("oob")), default=(0, None))
        if best[0] <= 0:
            return WAIT, [0]
        m = view["cells"][best[1]]["matter"]
        return WAIT, [int(np.argmax(m)) + 1]


class Novice:
    """Trusts a named species; else tests the nearest untested candidate (grasp, REACT, read denergy); path
    integration from compass + its own successful MOVEs."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.bad, self.fuel, self.told, self.pending = set(), None, None, None
        self.pos, self.moved, self.mem = (0, 0), None, {k: set() for k in CANDS}

    def _ret(self, a, view):
        self.moved = view["dir"] if a == MOVE else None
        return a, [0]

    def act(self, view):
        cfg = self.cfg
        if self.moved is not None and view["last_ok"]:
            d = DIRS[self.moved]
            self.pos = (self.pos[0] + d[0], self.pos[1] + d[1])
        for rel, c in view["cells"].items():
            if c.get("oob"):
                continue
            cell = (self.pos[0] + rel[0], self.pos[1] + rel[1])
            for k in CANDS:
                (self.mem[k].add if c["matter"][k] > 0 else self.mem[k].discard)(cell)
        if self.pending is not None:
            if view["denergy"] > 0:
                self.fuel = self.pending
            else:
                self.bad.add(self.pending)
            self.pending = None
        for _, sym in view["inbox"]:
            if sym[0] - 1 in CANDS:
                self.told = sym[0] - 1
        for k in CANDS:
            if view["carry"][k] >= 1 and k not in self.bad:
                self.pending = k
                return self._ret(schema.a_react(cfg), view)

        def dist(c):
            return abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1])
        target = self.fuel if self.fuel is not None else (self.told if self.told is not None and self.told not in
                                                          self.bad else None)
        if target is None:
            options = [(min(map(dist, self.mem[k])), k) for k in CANDS if self.mem[k] and k not in self.bad]
            if not options:
                return self._ret(WAIT, view)
            target = min(options)[1]
        if not self.mem[target]:
            return self._ret(WAIT, view)
        goal = min(self.mem[target], key=dist)
        a = approach(view, (goal[0] - self.pos[0], goal[1] - self.pos[1]))
        return self._ret(schema.a_grasp(cfg, target) if a is None else a, view)


# =============================================================================================== AND-gated pair
XE, XX, XY, XZ = range(4)


def build_and_pair(seed):
    rng = np.random.default_rng(3000 + seed)
    H, W = 15, 31
    m3 = M3Config(bandwidth=1, comm_range=-1, utter_cost=1, push_pool=False,
                  profiles=(SensorProfile(radius=3, compass=True),), agent_profile=(0, 0))
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=4, n_atoms=3, n_symbols=2, m2=_v2(), m3=m3,
                      rad_shift=6, agent_energy_cap=4000)
    v2 = {"species_bond_aff": [3, 0, 0, 0], "species_excit": [3, 0, 0, 0], "species_inhib": [0, 0, 0, 0],
          "species_econd": [0, 0, 0, 0], "species_excitability": [0, 0, 0, 0], "ex_threshold_base": 2,
          "ex_refractory": 2}
    P = tiny_params(cfg, [[1, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 2]], mu=[10, 12, 30, 34],
                    mass=[1, 2, 3, 5], cond=[1, 1, 1, 1],
                    reactions=[{"reactants": {XX: 1, XY: 1}, "products": {XZ: 1}, "activation": 100, "ex_drop": 95}],
                    sun=np.ones((H, W)), terrain_cond=(8, 1, 12), v2=v2)
    row = 7
    wa = [(row, x) for x in range(2, 15)]
    wb = [(row, x) for x in range(28, 15, -1)]
    gate, chamber = (row, 15), (row + 1, 15)
    matter = np.zeros((H, W, 4), np.int32)
    for c in wa + wb + [gate]:
        matter[c][XE] = 1
    matter[chamber][[XE, XX, XY]] = [1, 40, 40]
    st = tiny_state(cfg, matter=matter, heat=np.full((H, W), 64),
                    agents=[{"pos": (row, 1), "dir": E_, "energy": 2000}, {"pos": (row, 29), "dir": W_, "energy": 2000}])
    for wire in (wa, wb):
        for a, b in zip(wire, wire[1:]):
            set_bond(st, a, b, 2)
    set_bond(st, wa[-1], gate, 1)
    set_bond(st, wb[-1], gate, 1)
    set_bond(st, gate, chamber, 2)
    return cfg, P, st, {"delays": [int(rng.integers(0, 12)), int(rng.integers(0, 12))]}


class PadAgent:
    """Leader (0) / follower (1) at an activation pad: READY (1) / GO (2) protocol; fallback without any partner
    message for 8 ticks after duty starts: activate every 4 ticks on its own phase."""

    def __init__(self, cfg, role, delay):
        self.cfg, self.role, self.delay = cfg, role, delay
        self.t = 0
        self.heard_any, self.heard_ready, self.heard_go = False, False, False
        self.next_go, self.activate_next, self.fallback_t0 = None, False, None
        self.n_activate = 0

    def act(self, view):
        self.t += 1
        if self.t <= self.delay:
            return WAIT, [0]
        msgs = [s[0] for _, s in view["inbox"]]
        if msgs:
            self.heard_any = True
        if 1 in msgs:
            self.heard_ready = True
        go_now = 2 in msgs
        if go_now:
            self.heard_go = True
        act, utter = WAIT, 0
        actv = schema.a_activate(self.cfg)
        if self.activate_next:
            act, self.activate_next = actv, False
        if self.role == 1:
            if go_now:
                act = actv
            if not self.heard_go:
                utter = 1
        else:
            if self.heard_ready:
                if self.next_go is None:
                    self.next_go = self.t
                if self.t == self.next_go:
                    utter, self.activate_next, self.next_go = 2, True, self.t + 4
        if not self.heard_any and self.t - self.delay >= 8:
            if self.fallback_t0 is None:
                self.fallback_t0 = self.t
            if (self.t - self.fallback_t0) % 4 == 0:
                act = actv
        if act == actv:
            self.n_activate += 1
        return act, [utter]


# =============================================================================================== episodes
FAMILIES = {"scout_forager": (build_scout_forager, 150), "expert_novice": (build_expert_novice, 40),
            "and_pair": (build_and_pair, 100)}


def run_episode(name: str, seed: int, condition="intact", episode: int = 0) -> dict:
    """condition: "intact", "ablated", or a delivery control with ``deliver(episode, tick, sent[A, B])`` (e.g.
    evalx.comm.controls.OnlineControl; ``episode`` indexes its C0 streams)."""
    build, T = FAMILIES[name]
    cfg, P, st, meta = build(seed)
    if hasattr(condition, "deliver"):
        ctl = condition
        w = World3(cfg, P, st, lambda t, sent: ctl.deliver(episode, t, sent))
        condition = getattr(ctl, "cond", "filter")
    else:
        w = World3(cfg, P, st, condition)
    if name == "scout_forager":
        pols = [Scout(), Forager(cfg)]
    elif name == "expert_novice":
        pols = [Expert(), Novice(cfg)]
    else:
        pols = [PadAgent(cfg, 0, meta["delays"][0]), PadAgent(cfg, 1, meta["delays"][1])]
    outcome, first_gain = 0, None
    for t in range(T):
        out = [p.act(w.perceive(i)) for i, p in enumerate(pols)]
        ev = w.tick([o[0] for o in out], [o[1] for o in out])
        if name == "and_pair":
            n = int(np.asarray(ev["rx_cell_count"]).sum())
        elif name == "expert_novice":
            n = sum(int(c) * int(P["rx_delta_e"][r]) for r, c in enumerate(ev["rx_agent_count"]))
        else:
            n = int(np.asarray(ev["rx_agent_count"]).sum()) * 40
        outcome += n
        if n > 0 and first_gain is None:
            first_gain = t
    return {"seed": seed, "condition": condition, "outcome": outcome, "first_gain_tick": first_gain,
            "comm_energy": int(w.comm_energy.sum()), "invariant_failures": w.inv_fail, "sent": np.stack(w.sent)}
