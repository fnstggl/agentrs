"""L2 development-gate diagnosis (WS-CD; development data only; no gate or code change).

Q1 environment validity: from the REAL episode start (state0: the agent's own position, empty carry, 300 energy) of
M4-thermal-L2 development worlds, can a scripted agent obtain positive credited intake from a reaction of G?
  Privileged feasibility witness (map, species and hidden program known), learner action ids and costs, no
  utterances: gather the target's reactants (+ catalyst) and the gated reaction's other needs itself (grasp from
  deposits / wait at sources), walk to a lab cell, RELEASE, optionally WAIT for the ambient warm-up, APPLY_HEAT every
  tick until the target's cell reaction has made fuel in the lab cell (privileged peek), GRASP the fuel, REACT.
  The credit is evalx.l2.intake.tick_credit's "counted" (signed credit over G and the target). The other agent
  WAITs. Variants: each agent slot x lab cell (the D2 witness site and the hottest near cells) x wait-until tick.
  The same plans are re-run with 2,000 starting energy (the cap) to measure what the chain NEEDS.
Q2 survival gap: the untrained learner (A1 init.msgpack = l2_train predictive seed 0, the evaluator's "frozen_s0")
  and evalx.l2's RandomActor, one 512-tick episode per world: action-type frequencies and energy spent per agent-tick
  by category (basal, action costs, heat moved, utterances), plus the learner's actions with silenced utterances.

    PYTHONPATH=src python scripts/l2_diag.py q1|q2 --out DIR [--workers 4] [--val START:STOP|none] [--train START:STOP]
"""
from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

POOL_DIR = Path("/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777")
EL_RUNS = Path("/workspace/crucible6-runs/l2-el-dev")
N_TRAIN = 16
WAITS = (0, 96, 160, 224, 288)
N_LABS = 5
E_CAP = 2000


def parse_range(text: str | None, n: int) -> range:
    """"start:stop" (either side may be empty) over [0, n); "" or "none" selects no world; None selects all."""
    if text is None:
        return range(n)
    if text.strip().lower() in ("", "none"):
        return range(0)
    a, _, b = text.partition(":")
    return range(int(a) if a else 0, min(int(b) if b else n, n))


def worlds(val_range: str | None = None, train_range: str | None = f"0:{N_TRAIN}"):
    """The covered worlds: by default all validation worlds and training worlds 0..N_TRAIN-1 (the diagnosis set);
    the ranges only change WHICH worlds are covered (C6-GEN-1 filter, EL_L2v2_proposal section 2)."""
    from crucible6.gen.l2 import family_config_l2
    from crucible6.gen.l2.pools import load
    cfg = family_config_l2("M4-thermal-L2")
    out = []
    for name, rng in (("M4-thermal-L2-val", val_range), ("M4-thermal-L2-train", train_range)):
        pool, rec = load(POOL_DIR, name, cfg)
        for i in parse_range(rng, len(pool)):
            out.append((name.split("-")[-1], i, rec["summaries"][i]))
    return cfg, out


def load_world(cfg, split, i):
    from crucible6.gen.l2.pools import load
    pool, rec = load(POOL_DIR, f"M4-thermal-L2-{split}", cfg)
    return pool.params[i], pool.states[i], rec["summaries"][i]


# ---------------------------------------------------------------- planning on (y, x, dir) poses
def passable(cfg, params, s, other):
    from crucible6.schema import TERRAIN_ROCK
    m = np.minimum(np.asarray(s["cell_matter"]), cfg.solid_mass).astype(np.int64)
    mass = m @ np.asarray(params["species_mass"]).astype(np.int64)
    ok = (np.asarray(s["cell_terrain"]) != TERRAIN_ROCK) & (mass < cfg.solid_mass)
    for (y, x) in other:
        ok[y, x] = False
    return ok


def plan_to(cfg, params, s, slot, goals: set, others):
    """Cheapest (energy) action list from the slot's pose to any pose in goals (set of (y, x, d)); None if
    unreachable. MOVE costs move_cost + basal, a turn turn_cost + basal."""
    from crucible6.schema import A_MOVE, A_TURN_L, A_TURN_R, DIRS
    ok = passable(cfg, params, s, others)
    H, W = ok.shape
    y0, x0 = (int(v) for v in s["agent_pos"][slot])
    d0 = int(s["agent_dir"][slot])
    start = (y0, x0, d0)
    dist, prev = {start: 0}, {}
    pq = [(0, start)]
    while pq:
        c, u = heapq.heappop(pq)
        if c > dist.get(u, 1 << 30):
            continue
        if u in goals:
            acts = []
            while u != start:
                u, a = prev[u]
                acts.append(a)
            return acts[::-1], c
        y, x, d = u
        nbrs = [((y, x, (d + 3) % 4), A_TURN_L, cfg.turn_cost), ((y, x, (d + 1) % 4), A_TURN_R, cfg.turn_cost)]
        ny, nx = y + DIRS[d][0], x + DIRS[d][1]
        if 0 <= ny < H and 0 <= nx < W and ok[ny, nx]:
            nbrs.append(((ny, nx, d), A_MOVE, cfg.move_cost))
        for v, a, cost in nbrs:
            nc = c + cost + cfg.basal_cost
            if nc < dist.get(v, 1 << 30):
                dist[v], prev[v] = nc, (u, a)
                heapq.heappush(pq, (nc, v))
    return None, None


def facing_poses(cfg, params, s, cell, others):
    """Poses (standing cell passable or own position, facing ``cell``)."""
    from crucible6.schema import DIRS
    ok = passable(cfg, params, s, others)
    H, W = ok.shape
    y, x = cell
    out = set()
    for d, (dy, dx) in enumerate(DIRS):
        py, px = y - dy, x - dx
        if 0 <= py < H and 0 <= px < W and ok[py, px]:
            out.add((py, px, d))
    return out


class Run:
    """Closed-loop scripted episode for one slot (the other slot WAITs); privileged state peeks."""

    def __init__(self, cfg, params, state0, slot, r, q, gated, e0):
        from crucible6 import schema
        self.cfg, self.p, self.slot, self.r, self.q, self.gated = cfg, params, slot, r, q, gated
        self.s = {k: np.array(v, copy=True) for k, v in state0.items()}
        self.s["agent_energy"][slot] = int(e0)
        self.e0 = int(e0)
        self.t = 0
        self.A = cfg.n_agents
        self.Bw = schema.utter_bandwidth(cfg)
        self.credit = None
        self.log = {}

    def alive(self):
        return int(self.s["agent_alive"][self.slot]) > 0

    def others(self):
        return [tuple(int(v) for v in self.s["agent_pos"][j]) for j in range(self.A)
                if j != self.slot and int(self.s["agent_alive"][j]) > 0]

    def step(self, a0):
        from crucible6 import schema
        from crucible6.evalx.l2 import intake as IN
        from crucible6.evalx.l2 import rollout as RO
        a = np.full(self.A, schema.A_WAIT, np.int32)
        a[self.slot] = a0
        prev = self.s
        self.s, ev = RO.step(self.cfg, self.p, prev, a, np.zeros((self.A, self.Bw), np.int32) if self.Bw else None)
        self.t += 1
        c = IN.tick_credit(self.cfg, self.p, [self.r], prev, self.s, ev, self.gated)
        if a0 == schema.a_react(self.cfg) and int(c["counted"][self.slot]) > 0 and self.credit is None:
            self.credit = {"tick": self.t, "credited": int(c["counted"][self.slot]),
                           "energy_after": int(self.s["agent_energy"][self.slot]),
                           "reaction_in_G": bool(int(c["is_gated"][self.slot]))}
        return ev

    def go(self, cell, horizon):
        """Walk to a pose facing cell (replanning when blocked). True when facing it."""
        for _ in range(64):
            goals = facing_poses(self.cfg, self.p, self.s, cell, self.others())
            pose = (int(self.s["agent_pos"][self.slot][0]), int(self.s["agent_pos"][self.slot][1]),
                    int(self.s["agent_dir"][self.slot]))
            if pose in goals:
                return True
            acts, _ = plan_to(self.cfg, self.p, self.s, self.slot, goals, self.others())
            if acts is None:
                return False
            for a in acts:
                if self.t >= horizon or not self.alive():
                    return False
                before = (tuple(self.s["agent_pos"][self.slot]), int(self.s["agent_dir"][self.slot]))
                self.step(a)
                after = (tuple(self.s["agent_pos"][self.slot]), int(self.s["agent_dir"][self.slot]))
                if before == after:
                    break                                   # blocked or failed: replan
        return False


def needs(cfg, params, r, q):
    """(kit for the lab cell {species: n}, carried needs of q other than fuel {species: n}, fuel {species: n})."""
    reac = np.asarray(params["rx_reactants"]).astype(int)
    prod = np.asarray(params["rx_products"]).astype(int)
    cat = np.asarray(params["rx_catalyst"]).astype(int)
    K = reac.shape[1]
    need_q = reac[q].copy()
    if cat[q] >= 0:
        need_q[cat[q]] = max(need_q[cat[q]], 1)
    fuel = {k: int(need_q[k]) for k in range(K) if need_q[k] and prod[r, k]}
    sets = max([int(np.ceil(n / prod[r, k])) for k, n in fuel.items()] + [1])
    kit = {k: int(reac[r, k]) * sets for k in range(K) if reac[r, k]}
    if cat[r] >= 0:
        kit[int(cat[r])] = kit.get(int(cat[r]), 0) + 1
    other = {k: int(need_q[k]) for k in range(K) if need_q[k] and not prod[r, k]}
    return kit, other, fuel


def gather(run: Run, want: dict, params, horizon=512):
    """Collect `want` {species: n} into the carry: nearest cell holding the species (deposit or source cell), facing
    it, GRASP until enough or empty; at an empty source, WAIT for emission. Returns (ok, reason)."""
    from crucible6 import schema
    cfg, s = run.cfg, run.s
    src = [(int(y), int(x), int(k)) for y, x, k in zip(params["src_y"], params["src_x"], params["src_species"])]
    for k, n in want.items():
        tries = 0
        while int(run.s["agent_carry"][run.slot][k]) < n:
            tries += 1
            if tries > 40 or run.t >= horizon or not run.alive():
                return False, "gathering"
            m = np.asarray(run.s["cell_matter"])[:, :, k]
            cells = [(int(y), int(x)) for y, x in zip(*np.nonzero(m > 0))]
            cells += [(y, x) for y, x, kk in src if kk == k and (y, x) not in cells]
            if not cells:
                return False, "gathering:species_unavailable"
            best, bc = None, None
            for c in cells:
                goals = facing_poses(cfg, params, run.s, c, run.others())
                acts, cost = plan_to(cfg, params, run.s, run.slot, goals, run.others())
                if acts is not None and (bc is None or cost < bc):
                    best, bc = c, cost
            if best is None:
                return False, "gathering:unreachable"
            if not run.go(best, horizon):
                return False, "gathering:travel"
            waited = 0
            while int(run.s["agent_carry"][run.slot][k]) < n and run.alive() and run.t < horizon:
                if int(np.asarray(run.s["cell_matter"])[best][k]) > 0:
                    run.step(schema.a_grasp(cfg, k))
                elif any((y, x) == best for y, x, kk in src if kk == k) and waited < 30:
                    run.step(schema.A_WAIT)
                    waited += 1
                else:
                    break
    return True, None


def lab_cells(cfg, params, state0, summary):
    """Candidate lab cells: the D2 witness site's lab cell, then the hottest near empty non-source cells (no-agent
    world, max heat over ticks 0..512)."""
    from crucible6.gen import identify
    from crucible6.gen.l2 import family as F
    near = F.near_cells(cfg, state0)
    warm = identify.warm_state(cfg, params, state0)
    out = []
    w = summary["l2"]["program"]["witness"]
    sites = F.witness_sites(cfg, params, warm, near)
    out.append(tuple(int(v) for v in sites[int(w["site"])][2]))
    s = F.no_agent_start(state0)
    from crucible6 import ref, schema
    A = cfg.n_agents
    B = schema.utter_bandwidth(cfg)
    hmax = np.zeros(np.asarray(s["cell_heat"]).shape, np.int64)
    for _ in range(512):
        s, _ = ref.step(cfg, params, s, np.zeros(A, np.int32), np.zeros((A, B), np.int32) if B else None)
        hmax = np.maximum(hmax, np.asarray(s["cell_heat"]))
    srcs = {(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])}
    m0 = np.asarray(state0["cell_matter"]).sum(-1)
    order = np.lexsort((np.arange(hmax.size), -hmax.reshape(-1)))
    W = hmax.shape[1]
    for c in order:
        y, x = divmod(int(c), W)
        if len(out) >= N_LABS + 1:
            break
        if near[y, x] and (y, x) not in srcs and m0[y, x] == 0 and (y, x) not in out:
            out.append((y, x))
    return out


def attempt(cfg, params, state0, summary, slot, e0, lab, wait_until):
    from crucible6 import schema
    from crucible6.gen.l2 import gated_reactions
    r = int(summary["target"])
    gated = gated_reactions(cfg, params, state0, r)
    q = int(summary["l2"]["program"]["witness"]["reaction"])
    kit, other, fuel = needs(cfg, params, r, q)
    run = Run(cfg, params, state0, slot, r, q, gated, e0)
    res = {"slot": slot, "e0": e0, "lab": list(lab), "wait_until": wait_until, "stage": None}
    want = dict(kit)
    for k, n in other.items():
        want[k] = want.get(k, 0) + n
    if sum(want.values()) > cfg.carry_cap:
        res["stage"] = "gathering:carry_cap"
        return res
    ok, why = gather(run, want, params)
    res["gathered_tick"], res["energy_after_gather"] = run.t, int(run.s["agent_energy"][slot])
    if not ok:
        res["stage"] = why if run.alive() else "death:" + why
        return res
    if not run.go(tuple(lab), 512):
        res["stage"] = "travel" if run.alive() else "death:travel"
        return res
    res["at_lab_tick"], res["energy_at_lab"] = run.t, int(run.s["agent_energy"][slot])
    for k, n in kit.items():
        for _ in range(n):
            run.step(schema.a_release(cfg, k))
    fk = list(fuel)
    heat_actions, fuel_seen = 0, False
    while run.alive() and run.t < 512 and run.credit is None:
        carry = np.asarray(run.s["agent_carry"][slot])
        lack = [k for k in fk if carry[k] < fuel[k]]
        lab_m = np.asarray(run.s["cell_matter"])[tuple(lab)]
        if not lack:
            run.step(schema.a_react(cfg))
            if run.credit is None:
                res["stage"] = "react"
                break
        elif lab_m[lack[0]] > 0:
            fuel_seen = True
            run.step(schema.a_grasp(cfg, lack[0]))
        elif run.t < wait_until:
            run.step(schema.A_WAIT)
        else:
            run.step(schema.a_heat(cfg))
            heat_actions += 1
    res["heat_actions"], res["fuel_seen"] = heat_actions, fuel_seen
    if run.credit is not None:
        res.update(stage="success", **run.credit)
        res["energy_spent_before_credit"] = e0 - (run.credit["energy_after"] - run.credit["credited"])
    elif res["stage"] is None:
        res["stage"] = ("harvest" if fuel_seen else "heating_short") + ("" if run.alive() else ":death") + \
            ("" if run.t < 512 else ":horizon")
    res["end_tick"], res["energy_end"] = run.t, int(run.s["agent_energy"][slot])
    return res


def q1_world(args):
    split, i = args
    from crucible6.gen.l2 import family_config_l2
    cfg = family_config_l2("M4-thermal-L2")
    params, state0, summary = load_world(cfg, split, i)
    t0 = time.process_time()
    labs = lab_cells(cfg, params, state0, summary)
    rows = []
    for e0 in (int(cfg.agent_energy_init), E_CAP):
        for slot in range(cfg.n_agents):
            for lab in labs:
                for w in WAITS:
                    rows.append(attempt(cfg, params, state0, summary, slot, e0, lab, w))
    real = [x for x in rows if x["e0"] == cfg.agent_energy_init]
    cap = [x for x in rows if x["e0"] == E_CAP]
    ok = [x for x in real if x["stage"] == "success"]
    best = min(ok, key=lambda x: x["tick"]) if ok else None
    need = [x["energy_spent_before_credit"] for x in cap if x["stage"] == "success"]
    stages = {}
    for x in real:
        stages[x["stage"]] = stages.get(x["stage"], 0) + 1
    return {"split": split, "index": i, "seed_used": int(summary["seed_used"]), "success": bool(ok),
            "best": best, "n_variants": len(real), "n_success": len(ok), "stages_real": stages,
            "min_energy_needed": (min(need) if need else None), "cap_success": len(need),
            "cpu_seconds": time.process_time() - t0, "variants": rows}


# ---------------------------------------------------------------- Q2
class SilencedActor:
    def __init__(self, inner):
        self.inner = inner

    def act(self, t, obs, first):
        a, u = self.inner.act(t, obs, first)
        return a, (None if u is None else np.zeros_like(u))


def q2_world(args):
    split, i, which = args
    import sys
    from crucible6 import schema
    from crucible6.evalx.l2 import rollout as RO
    from crucible6.gen.l2 import family_config_l2
    cfg = family_config_l2("M4-thermal-L2")
    params, state0, summary = load_world(cfg, split, i)
    if which == "random":
        actor = RO.RandomActor(cfg, 0)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import l2_train
        PL = l2_train.make_learner(cfg, "predictive", 0, 1220, "shared", {}, pred_stride=4)
        ls = PL.load((EL_RUNS / "A1" / "init.msgpack").read_bytes())
        actor = RO.LearnerActor(PL, ls, 0)
        if which == "learner_silenced":
            actor = SilencedActor(actor)
    table = np.asarray(schema.action_cost_table(cfg))
    kinds = [schema.decode_action(cfg, a)[0] for a in range(schema.n_actions(cfg))]
    heat = schema.a_heat(cfg)
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    o = RO.learner_obs(cfg, params, s)
    A = cfg.n_agents
    acc = {"ticks": np.zeros(A), "basal": np.zeros(A), "action_cost": np.zeros(A), "heat_moved": np.zeros(A),
           "utter": np.zeros(A), "credited": np.zeros(A), "other": np.zeros(A)}
    kind_counts: dict = {}
    for t in range(512):
        if not np.any(np.asarray(s["agent_alive"]) > 0):
            break
        a, u = actor.act(t, o, t == 0)
        s2, ev = RO.step(cfg, params, s, a, u)
        for j in range(A):
            if int(s["agent_alive"][j]) == 0:
                continue
            e_prev = int(s["agent_energy"][j])
            basal = min(cfg.basal_cost, e_prev)
            c = int(table[int(a[j])])
            cost = c if e_prev - basal >= c else 0
            hm = 0
            if int(a[j]) == heat and int(s2["agent_last_ok"][j]):
                hm = min(cfg.heat_units, e_prev - basal - cfg.heat_cost)
            ut = int((np.asarray(s2["agent_utter"][j]) > 0).sum()) * cfg.m3.utter_cost
            from crucible6.env.signals import intake_energy
            cred = int(intake_energy(np, cfg, s, s2)[j])
            de = int(s2["agent_energy"][j]) - e_prev
            acc["ticks"][j] += 1
            acc["basal"][j] += basal
            acc["action_cost"][j] += cost
            acc["heat_moved"][j] += hm
            acc["utter"][j] += ut
            acc["credited"][j] += cred
            acc["other"][j] += de - (cred - basal - cost - hm - ut)   # residual (transfers, cap spill, ...)
            kd = kinds[int(a[j])]
            kind_counts[kd] = kind_counts.get(kd, 0) + 1
        s = s2
        o = RO.learner_obs(cfg, params, s)
    return {"split": split, "index": i, "which": which, "acc": {k: v.tolist() for k, v in acc.items()},
            "kinds": kind_counts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("q1", "q2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val", default=None, help='validation worlds "start:stop" (default all; "none" for none)')
    ap.add_argument("--train", default=f"0:{N_TRAIN}", help=f'training worlds "start:stop" (default 0:{N_TRAIN})')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, ws = worlds(a.val, a.train)
    t0 = time.time()
    if a.part == "q1":
        with mp.get_context("spawn").Pool(a.workers) as p:
            rows = p.map(q1_world, [(sp, i) for sp, i, _ in ws], chunksize=1)
        (out / "q1_worlds.json").write_text(json.dumps(rows, indent=1, default=int))
        summ = {"worlds": len(rows), "success": sum(r["success"] for r in rows),
                "cap_success_worlds": sum(r["cap_success"] > 0 for r in rows),
                "min_energy_needed": [r["min_energy_needed"] for r in rows],
                "best_tick": [r["best"]["tick"] if r["best"] else None for r in rows],
                "wall_seconds": time.time() - t0, "cpu_seconds": sum(r["cpu_seconds"] for r in rows)}
        (out / "q1_summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps({k: v for k, v in summ.items()}, default=int))
    else:
        jobs = [(sp, i, w) for sp, i, _ in ws for w in ("random", "learner", "learner_silenced")]
        with mp.get_context("spawn").Pool(a.workers) as p:
            rows = p.map(q2_world, jobs, chunksize=1)
        (out / "q2_worlds.json").write_text(json.dumps(rows, indent=1, default=int))
        summ = {}
        for w in ("random", "learner", "learner_silenced"):
            rs = [r for r in rows if r["which"] == w]
            tot = {k: float(sum(sum(r["acc"][k]) for r in rs)) for k in rs[0]["acc"]}
            n_ep = sum(len(r["acc"]["ticks"]) for r in rs)
            kinds: dict = {}
            for r in rs:
                for k, v in r["kinds"].items():
                    kinds[k] = kinds.get(k, 0) + v
            nk = sum(kinds.values())
            summ[w] = {"agent_episodes": n_ep, "ticks_alive_per_agent_episode": tot["ticks"] / n_ep,
                       "per_agent_tick": {k: tot[k] / tot["ticks"] for k in tot if k != "ticks"},
                       "action_type_freq": {k: v / nk for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])}}
        summ["wall_seconds"] = time.time() - t0
        (out / "q2_summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1)[:4000])


if __name__ == "__main__":
    main()
