"""The contract v3 section 5 family admission check for GENERATED worlds (admission addition (b3)): a Track D pair
(scripted, privileged design, honest perception) with the channel must beat the same pair without it (same
controllers; receivers get silence; speakers still choose and pay) on team net chemical energy, per world, on the
F2 "L1i" validation worlds (gen.m3levels). Never gating individual worlds, only the family; never evidence that a
learner communicates.

Perception (``Perceiver``) is what ``env.observe`` gives a body, in script form: cells within the profile radius
(species masked by the profile, ROCK / blocked, the assay value for the assay body), agents within the radius, the
compass heading, energy, last energy change, last_ok, carry, and the delivered frames with their placement: at the
sender's cell when it is in the receiver's sensed window, else the quadrant (ahead / right / behind / left, as
observe's heard_{q}) turned into a world direction with the compass.

Controllers (the same code in both conditions):
* Expert (the assay body): its design knows the fuel species (privileged design; its body reads it with the assay)
  and the option's unit count; it names the fuel (symbol fuel + 1) on a fixed schedule, and eats: walks to the
  nearest remembered fuel cell, GRASPs the option's units, REACTs; explores when it knows no fuel.
* Novice: path integration (compass + own successful MOVEs) and a cell memory. A named species is trusted as fuel;
  it walks toward the speaker (to its cell when sensed, else in the heard direction) until fuel is in view, then
  eats. Without a name it tests the nearest unseen-to-fail species it has seen (GRASP up to 3 units, REACT, read
  the energy change) and otherwise explores.
Outcome: team net chemical energy = sum over agents and ticks of ``env.signals.intake_energy`` over one episode of
``cfg.horizon`` ticks (EL's Y).
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..env.signals import intake_energy
from ..schema import DIRS, TERRAIN_ROCK
from .invariants import invariants
from .step import step
from .step3 import inbox
from .trackd3 import assay

N_, E_, S_, W_ = 0, 1, 2, 3
WAIT, MOVE = schema.A_WAIT, schema.A_MOVE
SPEAK_EVERY = ((40, 1), (200, 4), (1 << 30, 8))        # (until tick, every k ticks) for the expert's naming


class Perceiver:
    def __init__(self, cfg, params):
        self.cfg, self.P = cfg, params
        self.prof = [cfg.m3.profiles[int(p)] for p in np.asarray(params["agent_profile"])]
        self.rad = [min(cfg.view // 2, p.radius if p.radius is not None else cfg.view // 2) for p in self.prof]
        self.mask = [np.asarray(params["profile_species_mask"])[int(p)] > 0 for p in np.asarray(params["agent_profile"])]
        self.mass = np.asarray(params["species_mass"]).astype(np.int64)

    def heard(self, state, box, j):
        """Delivered frames for receiver j with their placement (observe's rule)."""
        out = []
        pos = np.asarray(state["agent_pos"]).astype(int)
        d = int(state["agent_dir"][j])
        fwd, rgt = DIRS[d], DIRS[(d + 1) % 4]
        for i in range(self.cfg.n_agents):
            fr = tuple(int(v) for v in box[j, i])
            if i == j or not any(fr):
                continue
            dy, dx = int(pos[i, 0] - pos[j, 0]), int(pos[i, 1] - pos[j, 1])
            ahead, right = dy * fwd[0] + dx * fwd[1], dy * rgt[0] + dx * rgt[1]
            if max(abs(ahead), abs(right)) <= self.rad[j]:
                out.append((fr, ("cell", (dy, dx))))
            else:
                q = (0 if ahead > 0 else 2) if abs(ahead) >= abs(right) else (1 if right > 0 else 3)
                out.append((fr, ("far", (d + q) % 4)))
        return out

    def view(self, state, j, heard):
        cfg, H, W = self.cfg, self.cfg.height, self.cfg.width
        r = self.rad[j]
        y, x = (int(v) for v in state["agent_pos"][j])
        others = {(int(state["agent_pos"][i][0]), int(state["agent_pos"][i][1])) for i in range(cfg.n_agents)
                  if i != j and state["agent_alive"][i] == 1}
        cells = {}
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                cy, cx = y + dy, x + dx
                if not (0 <= cy < H and 0 <= cx < W):
                    cells[(dy, dx)] = {"oob": True, "blocked": True}
                    continue
                m = np.asarray(state["cell_matter"][cy, cx])
                rock = bool(state["cell_terrain"][cy, cx] == TERRAIN_ROCK)
                solid = rock or int(m.astype(np.int64) @ self.mass) >= cfg.solid_mass
                c = {"oob": False, "rock": rock, "matter": np.where(self.mask[j], m, 0),
                     "blocked": solid or (cy, cx) in others}
                if self.prof[j].assay:
                    c["assay"] = assay(self.P, m)
                cells[(dy, dx)] = c
        return {"cells": cells, "dir": int(state["agent_dir"][j]), "energy": int(state["agent_energy"][j]),
                "denergy": int(state["agent_last_denergy"][j]), "last_ok": int(state["agent_last_ok"][j]),
                "carry": np.asarray(state["agent_carry"][j]).copy(), "heard": heard,
                "alive": int(state["agent_alive"][j])}


# ---------------------------------------------------------------------------------------------- body helpers
def _turn(d_now, d):
    return schema.A_TURN_R if (d - d_now) % 4 == 1 else schema.A_TURN_L


class Body:
    """Path integration, cell memory and navigation shared by both scripts."""

    def __init__(self, cfg, seed: int):
        self.cfg = cfg
        self.pos, self.moved, self.mem = (0, 0), None, {}
        self.wander_dir, self.wander_left = 0, 0
        self.rng = np.random.default_rng(seed)

    def update(self, view):
        if self.moved is not None and view["last_ok"]:
            d = DIRS[self.moved]
            self.pos = (self.pos[0] + d[0], self.pos[1] + d[1])
        self.moved = None
        for rel, c in view["cells"].items():
            cell = (self.pos[0] + rel[0], self.pos[1] + rel[1])
            if c.get("oob"):
                self.mem[cell] = None
            else:
                self.mem[cell] = (c["matter"].copy(), c["blocked"])

    def ret(self, a, view):
        self.moved = view["dir"] if a == MOVE else None
        return a

    def blocked(self, view, d):
        c = view["cells"].get(DIRS[d])
        return c is None or c["blocked"]

    def step_dir(self, view, d):
        if view["dir"] != d:
            return self.ret(_turn(view["dir"], d), view)
        return self.ret(MOVE, view)

    def toward(self, view, rel):
        """A step toward world offset rel (greedy, the other axis when blocked); None when 4-adjacent and facing."""
        dy, dx = rel
        if abs(dy) + abs(dx) == 1:
            d = DIRS.index((dy, dx))
            return None if view["dir"] == d else self.ret(_turn(view["dir"], d), view)
        cands = []
        if dx:
            cands.append(E_ if dx > 0 else W_)
        if dy:
            cands.append(S_ if dy > 0 else N_)
        if abs(dy) > abs(dx):
            cands.reverse()
        if dy == 0 and dx == 0:
            cands = list(range(4))
        for d in cands:
            if not self.blocked(view, d):
                return self.step_dir(view, d)
        return self.explore(view)

    def explore(self, view):
        """Straight runs of 4-9 cells in a random free direction (seeded); turn when blocked."""
        if self.wander_left <= 0 or self.blocked(view, self.wander_dir):
            free = [d for d in range(4) if not self.blocked(view, d)]
            if not free:
                return self.ret(schema.A_TURN_R, view)
            self.wander_dir = free[int(self.rng.integers(len(free)))]
            self.wander_left = int(self.rng.integers(4, 10))
        a = self.step_dir(view, self.wander_dir)
        if a == MOVE:
            self.wander_left -= 1
        return a

    def nearest(self, k):
        cells = [c for c, v in self.mem.items() if v is not None and v[0][k] > 0]
        if not cells:
            return None
        return min(cells, key=lambda c: (abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]), c))

    def eat(self, view, k, units):
        """Toward the nearest remembered cell of species k, GRASP until carrying ``units``, REACT; None if none."""
        cfg = self.cfg
        if view["carry"][k] >= units:
            return self.ret(schema.a_react(cfg), view)
        goal = self.nearest(k)
        if goal is None:
            return None
        a = self.toward(view, (goal[0] - self.pos[0], goal[1] - self.pos[1]))
        return self.ret(schema.a_grasp(cfg, k), view) if a is None else a


class Expert(Body):
    def __init__(self, cfg, seed, fuel: int, units: int):
        super().__init__(cfg, seed)
        self.fuel, self.units, self.t = fuel, units, 0

    def act(self, view):
        self.update(view)
        t, self.t = self.t, self.t + 1
        every = next(k for until, k in SPEAK_EVERY if t < until)
        say = [self.fuel + 1] if t % every == 0 else [0]
        a = self.eat(view, self.fuel, self.units)
        return (self.explore(view) if a is None else a), say


class Novice(Body):
    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        self.told, self.fuel, self.units, self.bad = None, None, 1, set()
        self.pending, self.tested, self.goal = None, {}, None

    def _seek(self, view):
        if self.goal is not None and self.goal != self.pos:
            a = self.toward(view, (self.goal[0] - self.pos[0], self.goal[1] - self.pos[1]))
            if a is not None:
                return a
        self.goal = None
        return self.explore(view)

    def _candidate(self, K):
        if self.told is not None and self.told not in self.bad:
            return self.told
        best = None
        for sp in range(K):
            c = None if sp in self.bad else self.nearest(sp)
            if c is not None:
                d = abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1])
                if best is None or d < best[0]:
                    best = (d, sp)
        return None if best is None else best[1]

    def act(self, view):
        cfg, K = self.cfg, self.cfg.chemistry.n_species
        self.update(view)
        if self.pending is not None:                    # the result of last tick's REACT test
            k, n = self.pending
            self.pending = None
            if view["last_ok"] and view["denergy"] > 0:
                self.fuel, self.units = k, n
            elif n >= 3:
                self.bad.add(k)
        for fr, (kind, where) in view["heard"]:
            if 1 <= fr[0] <= K:
                self.told = fr[0] - 1
                if kind == "cell":
                    self.goal = (self.pos[0] + where[0], self.pos[1] + where[1])
                else:
                    dy, dx = DIRS[where]
                    self.goal = (self.pos[0] + 6 * dy, self.pos[1] + 6 * dx)
        if self.fuel is not None:                       # confirmed fuel: eat it
            a = self.eat(view, self.fuel, self.units)
            return (self._seek(view) if a is None else a), [0]
        cand = self._candidate(K)                       # the named species first, else the nearest untested one
        if cand is None:
            return self._seek(view), [0]
        carried = int(view["carry"][cand])
        if carried > self.tested.get(cand, 0):          # test with one more unit than last time
            self.tested[cand] = carried
            self.pending = (cand, carried)
            return self.ret(schema.a_react(cfg), view), [0]
        goal = self.nearest(cand)
        if goal is None:
            return self._seek(view), [0]
        a = self.toward(view, (goal[0] - self.pos[0], goal[1] - self.pos[1]))
        return (self.ret(schema.a_grasp(cfg, cand), view) if a is None else a), [0]


# ---------------------------------------------------------------------------------------------- episodes
def fuel_option(cfg, params, s0):
    from ..env import ladder
    o = ladder.best_option(cfg, params, s0, None)
    return int(o["species"][0]), int(o["units"])


def run_pair(cfg, params, s0, condition: str = "intact", ticks: int | None = None, seed: int = 0) -> dict:
    """One Track D episode of the expert / novice pair on a generated world."""
    from ..gen import m3levels
    a_slot, _, n_slot, _ = m3levels.bodies(cfg, params)
    fuel, units = fuel_option(cfg, params, s0)
    per = Perceiver(cfg, params)
    pols = {a_slot: Expert(cfg, seed * 2 + 1, fuel, units), n_slot: Novice(cfg, seed * 2 + 2)}
    A, B = cfg.n_agents, cfg.m3.bandwidth if cfg.m3.channel == "parallel" else 0
    T = int(cfg.horizon if ticks is None else ticks)
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    box = np.zeros((A, A, max(B, 1)), np.int32)
    chem = np.zeros(A, np.int64)
    fails, first_novice = 0, None
    for t in range(T):
        acts = np.full(A, WAIT, np.int32)
        utter = np.zeros((A, B), np.int32)
        for i, pol in pols.items():
            if s["agent_alive"][i] != 1:
                continue
            a, u = pol.act(per.view(s, i, per.heard(s, box, i)))
            acts[i] = a
            utter[i, :len(u)] = u[:B]
        s1, _ = step(cfg, params, s, acts, utter=utter)
        if not invariants(cfg, params, s0, s1)["ok"]:
            fails += 1
        gain = intake_energy(np, cfg, s, s1).astype(np.int64)
        chem += gain
        if first_novice is None and gain[n_slot] > 0:
            first_novice = t
        box = inbox(cfg, params, s1, None if condition == "intact" else np.zeros_like)
        s = s1
        if not s["agent_alive"].any():
            break
    return {"condition": condition, "team_chem": int(chem.sum()), "expert_chem": int(chem[a_slot]),
            "novice_chem": int(chem[n_slot]), "novice_first_intake_tick": first_novice, "ticks": t + 1,
            "invariant_failures": fails, "fuel": fuel, "units": units}


def _pair(args):
    cfg_json, params, s0, ticks = args
    from ..config import WorldConfig
    cfg = WorldConfig.from_json(cfg_json)
    return run_pair(cfg, params, s0, "intact", ticks), run_pair(cfg, params, s0, "ablated", ticks)


def family_check(cfg, worlds, ticks: int | None = None, workers: int = 1, seeds=None) -> dict:
    """Per-world gap (with channel - without) in team net chemical energy over ``worlds`` [(params, state0)], with
    the paired-bootstrap CI and the sign-flip p of the mean gap (evalx.stats)."""
    from ..evalx import stats
    jobs = [(cfg.to_json(), p, s0, ticks) for p, s0 in worlds]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            res = pool.map(_pair, jobs, chunksize=1)
    else:
        res = [_pair(j) for j in jobs]
    gaps = [a["team_chem"] - b["team_chem"] for a, b in res]
    nov = [a["novice_chem"] - b["novice_chem"] for a, b in res]
    boot = stats.paired_bootstrap(gaps)
    return {"n_worlds": len(gaps), "gap_per_world": gaps, "novice_gap_per_world": nov,
            "team_chem_intact": [a["team_chem"] for a, _ in res], "team_chem_ablated": [b["team_chem"] for _, b in res],
            "mean_gap": boot["mean"], "ci95": boot["ci"], "p_one_sided": boot["p_one_sided"],
            "sign_flip_p": stats.sign_flip_p(gaps), "worlds_gap_positive": int(sum(g > 0 for g in gaps)),
            "worlds_gap_negative": int(sum(g < 0 for g in gaps)),
            "invariant_failures": int(sum(a["invariant_failures"] + b["invariant_failures"] for a, b in res)),
            "seeds": None if seeds is None else [int(x) for x in seeds], "runs": res}


def main(argv=None) -> dict:
    """python -m crucible6.ref.trackd_l1i --n 64 [--hide best|all_single] [--workers 8] [--out file.json]:
    build the first n L1i VALIDATION worlds (normal admission) and run the family check on them."""
    import argparse
    import json
    from ..gen import m3levels
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--hide", default="best", choices=m3levels.HIDE)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overrides", default="{}", help="declared WorldConfig overrides (JSON) for a variant")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg = m3levels.l1i_cfg(**json.loads(a.overrides))
    pool = m3levels.build_pool(m3levels.validation_seeds(60 * a.n), a.n, cfg, workers=a.workers, hide=a.hide)
    res = family_check(cfg, pool["worlds"], workers=a.workers, seeds=pool["seeds"])
    out = {k: v for k, v in res.items() if k != "runs"}
    out.update({"hide": a.hide, "overrides": json.loads(a.overrides), "config": m3levels.config_record(cfg),
                "pool": {"tried": pool["tried"], "rejections": pool["rejections"]},
                "novice_chem_intact": [r[0]["novice_chem"] for r in res["runs"]],
                "novice_chem_ablated": [r[1]["novice_chem"] for r in res["runs"]]})
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("n_worlds", "mean_gap", "ci95", "p_one_sided", "sign_flip_p",
                                          "worlds_gap_positive", "worlds_gap_negative", "invariant_failures")}))
    return out


if __name__ == "__main__":
    main()
