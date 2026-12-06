#!/usr/bin/env python
"""Track D diagnostics for L1 (scripted / privileged; NEVER evidence that a learner discovered anything).

    python crucible6/scripts/l1_world_diagnostics.py [--n-worlds 16] [--ticks 512] [--out file.json]

1. Law statistics of training-pool worlds: agent-feasible exothermic reactions (no activation inside an agent; reactant
   species present in deposits or sources; catalyst present or none) and the best per-cycle gain
   delta_e - react_cost - grasp_cost * (reactant units).
2. A privileged scripted controller run on the reference backend (VecEnv backend="ref"): it reads the hidden reaction
   table and the full state, walks greedily to the nearest cell holding a needed reactant, grasps it, REACTs when
   the reaction that would fire is exothermic, and releases unneeded matter when full. Compared with WAIT-only and
   random on the same worlds, it shows how much energy acquisition the worlds allow an informed agent.
"""
from __future__ import annotations

import argparse
import json

import l1_common as C
import numpy as np

from crucible6 import schema
from crucible6.env import VecEnv
from crucible6.env.pool import WorldPool


def feasible_reactions(cfg, p, s0):
    K = cfg.chemistry.n_species
    present = s0["cell_matter"].reshape(-1, K).sum(0) > 0
    for i in range(p["src_species"].shape[0]):
        if s0["cell_terrain"][p["src_y"][i], p["src_x"][i]] != schema.TERRAIN_ROCK:
            present[p["src_species"][i]] = True
    out = []
    for r in range(p["rx_reactants"].shape[0]):
        reac = p["rx_reactants"][r]
        cat = int(p["rx_catalyst"][r])
        ok = bool(np.all(present[reac > 0])) and (cat == -1 or present[cat])
        units = int(reac.sum()) + (1 if cat >= 0 else 0)
        gain = int(p["rx_delta_e"][r]) - cfg.react_cost - cfg.grasp_cost * units
        if ok and p["rx_delta_e"][r] > cfg.react_cost:
            out.append({"r": r, "delta_e": int(p["rx_delta_e"][r]), "reactant_units": units, "catalyst": cat,
                        "gain_per_cycle": gain})
    return out


def first_firing(p, carry, energy):
    for r in range(p["rx_reactants"].shape[0]):
        c = int(p["rx_catalyst"][r])
        if np.all(carry >= p["rx_reactants"][r]) and (c == -1 or carry[c] >= 1) and energy + p["rx_delta_e"][r] >= 0:
            return r
    return None


def oracle_actions(cfg, p, s, target, g):
    """Privileged scripted policy for every agent slot of one world."""
    A, K, H, W = cfg.n_agents, cfg.chemistry.n_species, cfg.height, cfg.width
    acts = np.zeros(A, np.int32)
    if target is None:
        return acts
    reac = p["rx_reactants"][target["r"]].copy()
    if target["catalyst"] >= 0:
        reac[target["catalyst"]] = max(reac[target["catalyst"]], 1)
    occupied = {tuple(s["agent_pos"][j]) for j in range(A) if s["agent_alive"][j]}
    for i in range(A):
        if not s["agent_alive"][i]:
            continue
        carry, e = s["agent_carry"][i], int(s["agent_energy"][i])
        y, x = map(int, s["agent_pos"][i])
        d = int(s["agent_dir"][i])
        r = first_firing(p, carry, e)
        if r is not None and p["rx_delta_e"][r] > cfg.react_cost:
            acts[i] = schema.a_react(cfg)
            continue
        need = np.maximum(reac - carry, 0)
        fy, fx = y + schema.DIRS[d][0], x + schema.DIRS[d][1]
        inb = 0 <= fy < H and 0 <= fx < W and s["cell_terrain"][fy, fx] != schema.TERRAIN_ROCK
        if carry.sum() >= cfg.carry_cap or (r is not None and p["rx_delta_e"][r] <= cfg.react_cost):
            extra = np.flatnonzero(carry > reac)
            if inb and (fy, fx) not in occupied and len(extra):
                acts[i] = schema.a_release(cfg, int(extra[0]))
            else:
                acts[i] = schema.A_TURN_R
            continue
        if inb:
            ks = [k for k in np.flatnonzero(need) if s["cell_matter"][fy, fx, k] > 0]
            if ks:
                acts[i] = schema.a_grasp(cfg, int(ks[0]))
                continue
        # walk towards the nearest cell holding a needed species (greedy, with a little noise)
        cells = np.argwhere((s["cell_matter"][:, :, need > 0] > 0).any(-1)) if need.any() else np.zeros((0, 2), int)
        if len(cells) == 0 or g.random() < 0.1:
            acts[i] = g.choice([schema.A_MOVE, schema.A_TURN_L, schema.A_TURN_R])
            continue
        dist = np.abs(cells[:, 0] - y) + np.abs(cells[:, 1] - x)
        ty, tx = cells[int(np.argmin(dist))]
        want = [k for k, (dy, dx) in enumerate(schema.DIRS) if (dy and np.sign(ty - y) == dy) or (dx and np.sign(tx - x) == dx)]
        if d in want:
            acts[i] = schema.A_MOVE
        elif want:
            acts[i] = schema.A_TURN_R if (want[0] - d) % 4 == 1 else schema.A_TURN_L
        else:
            acts[i] = schema.A_TURN_R
    return acts


def run_policy(cfg, pool, policy, ticks, seed=0, level=None):
    E = VecEnv(cfg, "ref", n_worlds=len(pool), mode=C.MODE, pool=pool, horizon=ticks, order="sequential")
    E.reset(None)
    g = np.random.default_rng(seed)
    targets = []
    for p, s0 in zip(pool.params, pool.states):
        if level is not None:                     # the ladder's most accessible option
            from crucible6.env import ladder
            targets.append(ladder.best_option(cfg, p, s0, level))
            continue
        fr = feasible_reactions(cfg, p, s0)
        targets.append(max(fr, key=lambda t: t["gain_per_cycle"]) if fr else None)
    rec = {k: np.zeros((len(pool), cfg.n_agents)) for k in ("ep_len", "ep_energy_in", "ep_react_ok", "ep_energy_net",
                                                            "ep_chem_net")}
    got = np.zeros((len(pool), cfg.n_agents), bool)
    for _ in range(ticks):
        if policy == "oracle":
            a = np.stack([oracle_actions(cfg, E._impl.params[b], E._impl.state[b], targets[b], g) for b in range(len(pool))])
        elif policy == "random":
            a = g.integers(0, cfg.n_actions, (len(pool), cfg.n_agents)).astype(np.int32)
        else:
            a = np.zeros((len(pool), cfg.n_agents), np.int32)
        _, _, _, info = E.step(a)
        new = info["ep_done"] & ~got
        for k in rec:
            rec[k][new] = info[k][new]
        got |= new
    return {k: float(v.mean()) for k, v in rec.items()}


def ladder_main(level: int, n_worlds: int, ticks: int, out: str | None):
    import ladder_pools
    _, val = ladder_pools.pools(level)
    sub = WorldPool(val.cfg, val.seeds[:n_worlds], val.params[:n_worlds], val.states[:n_worlds], val.summaries[:n_worlds])
    res = {"track": "D (diagnostic, privileged; never evidence of learning)", "level": level,
           "worlds": f"first {n_worlds} of the level-{level} pilot validation pool", "ticks": ticks}
    for pol in ("wait_only", "random", "oracle"):
        res[pol] = run_policy(val.cfg, sub, pol, ticks, level=level)
        print(level, pol, res[pol], flush=True)
    if out:
        open(out, "w").write(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=None, help="ladder level: run the controllers on its validation pool")
    ap.add_argument("--n-worlds", type=int, default=16)
    ap.add_argument("--ticks", type=int, default=C.HORIZON)
    ap.add_argument("--stats-worlds", type=int, default=C.N_TRAIN_WORLDS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.level is not None:
        ladder_main(a.level, a.n_worlds, a.ticks, a.out)
        return
    cfg = C.CFG
    pool = WorldPool.build(cfg, C.train_seeds(), workers=8, cache_dir="/workspace/crucible6-runs/pools")
    stats = []
    for p, s0 in list(zip(pool.params, pool.states))[: a.stats_worlds]:
        fr = feasible_reactions(cfg, p, s0)
        stats.append({"n_feasible_exo": len(fr), "best_gain": max([t["gain_per_cycle"] for t in fr], default=None),
                      "best_delta_e": max([t["delta_e"] for t in fr], default=None),
                      "single_species_loop": any(np.count_nonzero(p["rx_reactants"][t["r"]]) == 1 and t["catalyst"] == -1
                                                 and t["gain_per_cycle"] > 0 for t in fr)})
    bg = np.array([s["best_gain"] for s in stats if s["best_gain"] is not None])
    law = {"worlds": len(stats), "with_feasible_exothermic": int(sum(s["n_feasible_exo"] > 0 for s in stats)),
           "best_gain_per_cycle_quantiles": np.percentile(bg, [0, 25, 50, 75, 100]).tolist() if len(bg) else None,
           "frac_positive_gain": float(np.mean(bg > 0)) if len(bg) else 0.0,
           "frac_single_species_loop": float(np.mean([s["single_species_loop"] for s in stats]))}
    sub = WorldPool(cfg, pool.seeds[: a.n_worlds], pool.params[: a.n_worlds], pool.states[: a.n_worlds],
                    pool.summaries[: a.n_worlds])
    res = {"track": "D (diagnostic, privileged; never evidence of learning)", "law_statistics": law,
           "policies_on_first_training_worlds": {"n_worlds": a.n_worlds, "ticks": a.ticks}}
    for pol in ("wait_only", "random", "oracle"):
        res["policies_on_first_training_worlds"][pol] = run_policy(cfg, sub, pol, a.ticks)
        print(pol, res["policies_on_first_training_worlds"][pol], flush=True)
    txt = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
