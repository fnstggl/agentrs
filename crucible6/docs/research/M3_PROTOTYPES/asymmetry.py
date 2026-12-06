"""M3 prototype: information asymmetry makes communication INSTRUMENTALLY USEFUL in the proposed configurations.

Track D evidence only: scripted signalling policies vs the same scripts with the channel ablated (and shuffled /
random-message controls). It proves the WORLD rewards communication; it says nothing about whether any learner will
discover it. Scripts read only `M3World.perceive(i)` (their own sensor profile + delivered messages), never the
state, so the asymmetry is real. Physics is the real v2 reference transition (crucible6.ref.step).

Configurations (draft section 5):
  scout_forager  private resource location: a far-sighted scout (radius 11, sees species) cannot forage; a
                 short-sighted forager (radius 1) can. Food (10 units of an exothermic species) at a random place.
  expert_novice  hidden reaction knowledge: which of 4 candidate species is the fuel differs per world (laws are
                 per world); only the expert has the assay sensor; the novice sees all species but not their energy.
  and_pair       joint action from physics: an AND-gated excitation chamber (v2 circuit) converts X+Y->Z only when
                 two pads 26 cells apart are activated in the same tick; agents start their duty at random times.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M3_PROTOTYPES/asymmetry.py [--episodes 96]
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import m3proto as m3  # noqa: E402
from m3proto import Comm, M3World, Profile, dir_of, step_towards, turn_to  # noqa: E402
from crucible6 import schema  # noqa: E402
from crucible6.config import M2Config  # noqa: E402
from crucible6.gen.handmade import set_bond, tiny_config, tiny_params, tiny_state  # noqa: E402

N_, E_, S_, W_ = 0, 1, 2, 3
WAIT, MOVE = schema.A_WAIT, schema.A_MOVE


def approach(view, rel):
    """Action that brings the agent 4-adjacent to the cell at world offset rel and facing it; None when ready."""
    dy, dx = rel
    if abs(dy) + abs(dx) == 1:
        d = dir_of(dy, dx)
        return None if view["dir"] == d else turn_to(view["dir"], d)
    if dy == 0 and dx == 0:
        for d in range(4):
            c = view["cells"].get(schema.DIRS[d])
            if c is not None and not c.get("oob"):
                return step_towards(view, d)
    if dx != 0 and abs(dx) >= abs(dy):
        return step_towards(view, E_ if dx > 0 else W_)
    return step_towards(view, S_ if dy > 0 else N_)


# =============================================================================================== scout / forager
F, A_, B_, D_, Q_ = range(5)


def build_scout_forager(seed):
    rng = np.random.default_rng(1000 + seed)
    H = W = 23
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=5, n_atoms=2, n_symbols=2,
                      m2=M2Config(law_conditions=False), rad_shift=6, agent_energy_cap=4000)
    P = tiny_params(cfg, [[1, 1], [1, 0], [0, 1], [2, 0], [0, 2]], mu=[60, 10, 10, 20, 20],
                    reactions=[{"reactants": {F: 1}, "products": {A_: 1, B_: 1}, "activation": 250}],
                    sun=np.ones((H, W)), terrain_cond=(8, 1, 12))
    matter = np.zeros((H, W, 5), np.int32)
    while True:
        food = tuple(rng.integers(0, H, 2))
        start = tuple(rng.integers(0, H, 2))
        if max(abs(food[0] - start[0]), abs(food[1] - start[1])) >= 7 and start != (11, 11) and food != (11, 11):
            break
    matter[food][F] = 10
    for _ in range(4):                                     # inert distractor deposits
        c = tuple(rng.integers(0, H, 2))
        if c != food:
            matter[c][rng.choice([D_, Q_])] += 4
    st = tiny_state(cfg, matter=matter, heat=np.full((H, W), 64),
                    agents=[{"pos": (11, 11), "dir": 0, "energy": 1000},
                            {"pos": start, "dir": int(rng.integers(4)), "energy": 1000}])
    comm = Comm(bandwidth=2, alphabet=3, comm_range=-1, utter_cost=1)
    profiles = [Profile(radius=11, compass=True), Profile(radius=1, compass=True)]
    return cfg, P, st, comm, profiles, {"food": food}


class Scout:
    """Speaks (vertical, horizontal) of the food relative to the forager: 1/2/3 = north|west / south|east / within 1."""

    def act(self, view):
        food = [rel for rel, c in view["cells"].items() if not c.get("oob") and c["matter"][F] > 0]
        if not food or not view["agents"]:
            return WAIT, [0, 0]
        fy, fx = food[0]
        ay, ax = view["agents"][0]
        dy, dx = fy - ay, fx - ax
        if max(abs(dy), abs(dx)) <= 1:
            return WAIT, [0, 0]
        # deadband of 1 absorbs the one-tick delivery lag (the listener has moved once since this view)
        v = 1 if dy < -1 else (2 if dy > 1 else 3)
        h = 1 if dx < -1 else (2 if dx > 1 else 3)
        return WAIT, [v, h]


class Forager:
    """Eats visible food; otherwise follows the latest message; otherwise a boustrophedon sweep (row spacing 3)."""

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
            return view["cells"][schema.DIRS[d]].get("oob", False)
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


def meaning_scout_forager(world, meta):
    """Evaluator-side meaning at emission time: quantised (dy, dx) of the food relative to the forager."""
    st = world.st
    fy, fx = meta["food"]
    y, x = st["agent_pos"][1]
    q = lambda z: -1 if z < -1 else (1 if z > 1 else 0)     # noqa: E731  (deadband 1, as the task's resolution)
    return (q(int(fy - y)), q(int(fx - x)))


# =============================================================================================== expert / novice
SA, SB, C0, C1, C2, C3 = range(6)
CANDS = (C0, C1, C2, C3)


def build_expert_novice(seed):
    rng = np.random.default_rng(2000 + seed)
    H = W = 15
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=6, n_atoms=2, n_symbols=2,
                      m2=M2Config(law_conditions=False), rad_shift=6, agent_energy_cap=4000)
    roles = rng.permutation(["exo", "endo", "inert", "inert"])          # hidden law: differs per world
    role = dict(zip(CANDS, roles))
    base = {"exo": 60, "endo": 5, "inert": 20}                         # mu of a 2-atom candidate by role
    mu = {SA: 10, SB: 10, C0: base[role[C0]], C1: base[role[C1]], C2: base[role[C2]]}
    delta = {"exo": 40, "endo": -15}
    mu[C3] = mu[C1] + 10 + delta.get(role[C3], 0) if role[C3] != "inert" else 20 + mu[C1]
    products = {C0: {SA: 1, SB: 1}, C1: {SA: 2}, C2: {SB: 2}, C3: {C1: 1, SB: 1}}
    reactions = [{"reactants": {k: 1}, "products": products[k], "activation": 250} for k in CANDS
                 if role[k] != "inert"]          # activation 250 >> ambient heat: only agent REACT runs them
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
    comm = Comm(bandwidth=1, alphabet=6, comm_range=-1, utter_cost=1)
    profiles = [Profile(radius=14, compass=True, assay=True), Profile(radius=3, compass=True)]
    fuel = [k for k in CANDS if role[k] == "exo"][0]
    return cfg, P, st, comm, profiles, {"fuel": fuel, "roles": {int(k): str(v) for k, v in role.items()}}


class Expert:
    """Names (species index + 1) the cell content with the highest positive assay, for its first 10 ticks."""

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
    """Trusts a named species; otherwise tests the nearest untested candidate (grasp 1 unit, REACT, read denergy).
    Remembers deposits it has seen by path integration (compass + its own successful MOVEs)."""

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
            d = schema.DIRS[self.moved]
            self.pos = (self.pos[0] + d[0], self.pos[1] + d[1])
        for rel, c in view["cells"].items():
            if c.get("oob"):
                continue
            cell = (self.pos[0] + rel[0], self.pos[1] + rel[1])
            for k in CANDS:
                (self.mem[k].add if c["matter"][k] > 0 else self.mem[k].discard)(cell)
        if self.pending is not None:                       # outcome of the last REACT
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
        dist = lambda c: abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1])   # noqa: E731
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


def meaning_expert_novice(world, meta):
    return (int(meta["fuel"]),)


# =============================================================================================== AND-gated pair
XE, XX, XY, XZ = range(4)


def build_and_pair(seed):
    rng = np.random.default_rng(3000 + seed)
    H, W = 15, 31
    cfg = tiny_config(H=H, W=W, n_agents=2, n_species=4, n_atoms=3, n_symbols=2,
                      m2=M2Config(law_conditions=False), rad_shift=6, agent_energy_cap=4000)
    v2 = {"species_bond_aff": [3, 0, 0, 0], "species_excit": [3, 0, 0, 0], "species_inhib": [0, 0, 0, 0],
          "species_econd": [0, 0, 0, 0], "species_excitability": [0, 0, 0, 0], "ex_threshold_base": 2,
          "ex_refractory": 2}
    P = tiny_params(cfg, [[1, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 2]], mu=[10, 12, 30, 34],
                    mass=[1, 2, 3, 5], cond=[1, 1, 1, 1],
                    reactions=[{"reactants": {XX: 1, XY: 1}, "products": {XZ: 1}, "activation": 100, "ex_drop": 95}],
                    sun=np.ones((H, W)), terrain_cond=(8, 1, 12), v2=v2)
    row = 7
    wa = [(row, x) for x in range(2, 15)]                  # pad A = (7, 2) ... (7, 14)
    wb = [(row, x) for x in range(28, 15, -1)]             # pad B = (7, 28) ... (7, 16)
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
    comm = Comm(bandwidth=1, alphabet=2, comm_range=-1, utter_cost=1)
    profiles = [Profile(radius=3, compass=True), Profile(radius=3, compass=True)]
    return cfg, P, st, comm, profiles, {"delays": [int(rng.integers(0, 12)), int(rng.integers(0, 12))]}


class PadAgent:
    """Leader (role 0) / follower (role 1) at an activation pad. Protocol: the follower says READY (1) until it
    hears GO (2); the leader, once it heard READY, says GO every 4 ticks and activates on the next tick; the
    follower activates on the tick after hearing GO. Fallback when nothing is heard for 8 ticks after duty starts:
    activate every 4 ticks on its own phase (or every tick: max_rate)."""

    def __init__(self, cfg, role, delay, max_rate=False):
        self.cfg, self.role, self.delay, self.max_rate = cfg, role, delay, max_rate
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
        if self.activate_next:
            act, self.activate_next = schema.a_activate(self.cfg), False
        if self.role == 1:                                     # follower
            if go_now:
                act = schema.a_activate(self.cfg)
            if not self.heard_go:
                utter = 1
        else:                                                  # leader
            if self.heard_ready:
                if self.next_go is None:
                    self.next_go = self.t
                if self.t == self.next_go:
                    utter, self.activate_next, self.next_go = 2, True, self.t + 4
        if not self.heard_any and self.t - self.delay >= 8:   # no partner heard: no-communication strategy
            if self.fallback_t0 is None:
                self.fallback_t0 = self.t
            if self.max_rate or (self.t - self.fallback_t0) % 4 == 0:
                act = schema.a_activate(self.cfg)
        if act == schema.a_activate(self.cfg):
            self.n_activate += 1
        return act, [utter]


# =============================================================================================== episode runner
CONFIGS = {
    "scout_forager": {"build": build_scout_forager, "T": 150, "meaning": meaning_scout_forager, "speaker": 0},
    "expert_novice": {"build": build_expert_novice, "T": 40, "meaning": meaning_expert_novice, "speaker": 0},
    "and_pair": {"build": build_and_pair, "T": 100, "meaning": None, "speaker": None},
}


def make_policies(name, cfg, meta, variant):
    if name == "scout_forager":
        return [Scout(), Forager(cfg)]
    if name == "expert_novice":
        return [Expert(), Novice(cfg)]
    mr = variant == "max_rate"
    return [PadAgent(cfg, 0, meta["delays"][0], mr), PadAgent(cfg, 1, meta["delays"][1], mr)]


def run_episode(args):
    name, seed, condition, bank = args
    spec = CONFIGS[name]
    cfg, P, st, comm, profiles, meta = spec["build"](seed)
    cond = "ablated" if condition == "ablated_max_rate" else condition
    w = M3World(cfg, P, st, comm, profiles, condition=cond, bank=bank, rng_seed=seed)
    pols = make_policies(name, cfg, meta, "max_rate" if condition == "ablated_max_rate" else None)
    rx_agent = rx_cell = 0
    first_gain = None
    meanings, messages, flips = [], [], [0, 0]
    for t in range(spec["T"]):
        views = [w.perceive(i) for i in range(cfg.n_agents)]
        # causal influence (draft 8.2; deterministic listener: flip rate): the forager's action under a different
        # received message, computed on a copy of its internal state taken before it acts
        alt = None
        if name == "scout_forager" and condition == "intact" and views[1]["inbox"]:
            alt_view = dict(views[1])
            sym = views[1]["inbox"][-1][1]
            alts = [(v, h) for v in (1, 2, 3) for h in (1, 2, 3) if (v, h) != sym]
            alt_view["inbox"] = [(0, alts[(seed + t) % len(alts)])]
            alt = copy.deepcopy(pols[1]).act(alt_view)[0]
        out = [p.act(v) for p, v in zip(pols, views)]
        if alt is not None:
            flips[0] += int(alt != out[1][0])
            flips[1] += 1
        acts = [o[0] for o in out]
        utt = [o[1] for o in out]
        mean_t = spec["meaning"](w, meta) if spec["meaning"] is not None else None   # evaluator-side, pre-tick
        ev = w.tick(acts, utt)
        if mean_t is not None:
            s = w.log.sent[-1][spec["speaker"]]
            if (s > 0).any():
                meanings.append(mean_t)
                messages.append(tuple(int(v) for v in s))
        n_rx = int(ev["rx_agent_count"].sum()) if name != "and_pair" else 0
        if name == "expert_novice":
            gain = sum(int(c) * int(P["rx_delta_e"][r]) for r, c in enumerate(ev["rx_agent_count"]))
            rx_agent += gain
            if gain > 0 and first_gain is None:
                first_gain = t
        else:
            rx_agent += n_rx * (40 if name == "scout_forager" else 0)
            if n_rx and first_gain is None:
                first_gain = t
        rx_cell += int(ev["rx_cell_count"].sum())
    comm_e = int(w.comm_energy.sum())
    res = {"seed": seed, "condition": condition, "comm_energy": comm_e, "invariant_failures": w.inv_fail,
           "first_gain_tick": first_gain}
    if name == "and_pair":
        n_act = sum(p.n_activate for p in pols)
        act_e = n_act * (cfg.m2.spark_energy + cfg.m2.activate_cost)
        res.update({"outcome": rx_cell, "conversions": rx_cell, "activations": n_act, "activation_energy": act_e,
                    "team_energy_spent": act_e + comm_e})
    else:
        res.update({"outcome": rx_agent, "net_chem": rx_agent, "team_net": rx_agent - comm_e})
    res["sent"] = [s.tolist() for s in w.log.sent]
    res["meanings"], res["messages"], res["flips"] = meanings, messages, flips
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=96)
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    N = args.episodes
    out = {"episodes_per_condition": N, "configs": {}}
    logs = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(args.procs) as pool:
        for name in CONFIGS:
            intact = pool.map(run_episode, [(name, s, "intact", None) for s in range(N)])
            pooled = []                                    # channel marginal (all senders pooled), draft 8.3 C3
            for r in intact:
                for row in r["sent"]:
                    pooled += [u for u in row if any(u)]
            marg = {i: pooled for i in range(2)}
            tasks = []
            conds = ["ablated", "shuffled", "random"] + (["ablated_max_rate"] if name == "and_pair" else [])
            for c in conds:
                for s in range(N):
                    bank = None
                    if c == "shuffled":
                        bank = {"streams": [np.asarray(x) for x in intact[(s + 1) % N]["sent"]]}
                    elif c == "random":
                        bank = {"marginals": marg}
                    tasks.append((name, s, c, bank))
            rest = pool.map(run_episode, tasks)
            by = {"intact": intact}
            for r in rest:
                by.setdefault(r["condition"], []).append(r)
            cres = {}
            for c, rs in by.items():
                rs.sort(key=lambda r: r["seed"])
                o = np.array([r["outcome"] for r in rs], float)
                cres[c] = {"outcome_mean": float(o.mean()), "outcome_sd": float(o.std()),
                           "comm_energy_mean": float(np.mean([r["comm_energy"] for r in rs])),
                           "first_gain_tick_median": (float(np.median([r["first_gain_tick"] for r in rs
                                                                       if r["first_gain_tick"] is not None]))
                                                      if any(r["first_gain_tick"] is not None for r in rs) else None),
                           "episodes_with_gain": int(sum(r["first_gain_tick"] is not None for r in rs)),
                           "invariant_failures": int(sum(r["invariant_failures"] for r in rs))}
                if name == "and_pair":
                    cres[c]["activation_energy_mean"] = float(np.mean([r["activation_energy"] for r in rs]))
                    cres[c]["team_energy_spent_mean"] = float(np.mean([r["team_energy_spent"] for r in rs]))
                    cres[c]["episodes_with_any_conversion"] = int(sum(r["conversions"] > 0 for r in rs))
                else:
                    cres[c]["team_net_mean"] = float(np.mean([r["team_net"] for r in rs]))
            tests = {}
            for c in by:
                if c == "intact":
                    continue
                tests[f"intact_minus_{c}"] = m3.paired_bootstrap([r["outcome"] for r in by["intact"]],
                                                                 [r["outcome"] for r in by[c]], seed=1)
            fl = np.sum([r["flips"] for r in intact], axis=0)
            out["configs"][name] = {"T": CONFIGS[name]["T"], "conditions": cres, "tests": tests,
                                    "listener_flip_rate": (float(fl[0] / fl[1]) if fl[1] else None),
                                    "listener_flip_n": int(fl[1])}
            logs[name] = {c: [{"seed": r["seed"], "meanings": r["meanings"], "messages": r["messages"]}
                              for r in rs] for c, rs in by.items() if c in ("intact", "shuffled", "random")}
            print(name, json.dumps({c: v["outcome_mean"] for c, v in cres.items()}), flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(HERE, "asymmetry_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(HERE, "asymmetry_comm_logs.json"), "w") as f:
        json.dump(logs, f)
    print(json.dumps({k: {"tests": v["tests"], "flip": v["listener_flip_rate"]} for k, v in out["configs"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
