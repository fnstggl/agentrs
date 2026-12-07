#!/usr/bin/env python
"""Positive control and evaluation power for M3 levels (VALIDATION worlds; evaluator side; never a learner input).

    m3_positive_control.py --variant L1i|df3|df3x2 --n-worlds 128 --episodes 2 --workers 16 --out DIR

For every world of the level's validation pool (selection on generated + admitted worlds, world side):
* POSITIVE CONTROL: a privileged scripted policy that knows F2's chemistry (l1_world_diagnostics.oracle_actions:
  reads the hidden reaction table and the full state, walks greedily to the nearest needed reactant, grasps, REACTs),
  run by the evaluator on the reference transition. It is never a learner input.
* RANDOM: uniform actions and uniform utterances (the random control of the pilots).
Outcome Y = team net chemical energy over the world's first episode (sum over agents of env.signals.intake_energy until
every agent is dead or the horizon), per policy-sampling repeat. Reported: the fraction of non-zero world-episodes, the
mean with a world-level bootstrap CI, the paired oracle - random difference with its CI, and the number of evaluation
worlds needed to detect HALF the oracle - random gap at 80% power (two-sided alpha 0.05; per-world SD of the paired
difference).

Variants (dense-fuel drafts of L1i for WS-CD; defined here only to size the evaluation):
* L1i    : gen.m3levels L1i (family densities; fuel outside the novice's radius 3, at least 1 fuel cell within the
           assay body's radius 5).
* df3    : L1i plus at least 3 fuel cells within the assay body's radius 5.
* df3x2  : df3 on a denser config (deposit_fraction 0.20).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

L0_DENS = {"deposit_fraction": 0.35, "deposit_max": 24}
VARIANTS = {"L1i": {"min_fuel_near_assay": 1, "overrides": {}},
            "df3": {"min_fuel_near_assay": 3, "overrides": {}},
            "df3x2": {"min_fuel_near_assay": 3, "overrides": {"deposit_fraction": 0.20}},
            # L1i-r candidates (G1/G2): the L1i predicate + abundant fuel near the assay start + a far novice
            "rA": {"min_fuel_near_assay": 4, "min_sep": 6, "overrides": L0_DENS},
            "rB": {"min_fuel_near_assay": 2, "min_sep": 6, "overrides": L0_DENS},
            "rC": {"min_fuel_near_assay": 2, "min_sep": 6, "overrides": {}}}


def variant_cfg(name):
    from crucible6.gen import m3levels
    return m3levels.l1i_cfg(**VARIANTS[name]["overrides"])


def _select(args):
    name, seed = args
    from crucible6.gen import admission, m3levels, world
    cfg = variant_cfg(name)
    try:
        p = world.generate(cfg, int(seed))
        s0 = world.initial_state(cfg, p, int(seed))
    except ValueError:
        return None
    rep = m3levels.l1i_report(cfg, p, s0)
    if not rep["ok"]:
        return None
    k, a = rep["fuel"], rep["assay_slot"]
    cells = np.argwhere(np.asarray(s0["cell_matter"])[:, :, k] > 0)
    ay, ax = (int(v) for v in s0["agent_pos"][a])
    near = int((np.abs(cells - [ay, ax]).max(1) <= rep["assay_radius"]).sum()) if len(cells) else 0
    if near < VARIANTS[name]["min_fuel_near_assay"]:
        return None
    ny, nx = (int(v) for v in s0["agent_pos"][rep["novice_slot"]])
    if max(abs(ay - ny), abs(ax - nx)) < VARIANTS[name].get("min_sep", 0):
        return None
    if not admission.admit(cfg, p, s0)["admitted"]:
        return None
    return int(seed), p, s0, near


def build(name, n, workers, log=print):
    from crucible6.gen import m3levels
    cands = m3levels.hashed_seeds(f"crucible6/m3/F2_assay_novice/{name}/validation", 60 * n)
    got, tried = [], 0
    with mp.get_context("spawn").Pool(workers) as pool:
        i = 0
        while len(got) < n and i < len(cands):
            batch = cands[i:i + 8 * workers]
            i += len(batch)
            for r in pool.map(_select, [(name, s) for s in batch], chunksize=1):
                tried += 1
                if r is not None and len(got) < n:
                    got.append(r)
            log(f"{name}: {len(got)}/{n} after {tried} candidates")
    return got, tried


def _episode(args):
    name, seed, p, s0, policy, rep = args
    from crucible6 import ref, schema
    from crucible6.env import ladder
    from crucible6.env.signals import intake_energy
    from l1_world_diagnostics import oracle_actions
    cfg = variant_cfg(name)
    g = np.random.default_rng([int(seed) & 0xFFFFFFFF, rep, 7 if policy == "oracle" else 11])
    Bw = schema.utter_bandwidth(cfg)
    target = ladder.best_option(cfg, p, s0, None)
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    total = 0
    for _ in range(cfg.horizon):
        if not np.asarray(s["agent_alive"]).any():
            break
        if policy == "oracle":
            a = oracle_actions(cfg, p, s, target, g)
            u = np.zeros((cfg.n_agents, Bw), np.int32)
        else:
            a = g.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)
            u = g.integers(0, cfg.n_symbols + 1, (cfg.n_agents, Bw)).astype(np.int32)
        s1, _ = ref.step(cfg, p, s, a, u if Bw else None)
        total += int(np.asarray(intake_energy(np, cfg, s, s1)).sum())
        s = s1
    return total


def boot(x, n=10000, seed=0):
    x = np.asarray(x, np.float64)
    g = np.random.default_rng(seed)
    m = x[g.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--random-only", action="store_true")
    ap.add_argument("--n-worlds", type=int, default=128)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    worlds, tried = build(a.variant, a.n_worlds, a.workers)
    jobs = [(a.variant, sd, p, s0, pol, e) for sd, p, s0, _ in worlds for pol in ("oracle", "random")
            for e in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_episode, jobs, chunksize=1)
    Y = {"oracle": np.zeros((a.episodes, len(worlds))), "random": np.zeros((a.episodes, len(worlds)))}
    for (_, sd, _, _, pol, e), y in zip(jobs, res):
        Y[pol][e, [w[0] for w in worlds].index(sd)] = y
    out = {"variant": a.variant, "definition": VARIANTS[a.variant], "n_worlds": len(worlds), "episodes": a.episodes,
           "candidates_tried": tried, "acceptance": len(worlds) / max(tried, 1),
           "fuel_cells_near_assay": [w[3] for w in worlds], "wall_s": time.time() - t0}
    for pol, M in Y.items():
        out[pol] = {"nonzero_fraction": float((M != 0).mean()), "mean": boot(M.mean(0))[0],
                    "ci95_worlds": boot(M.mean(0))[1], "Y": M.tolist()}
    d = Y["oracle"].mean(0) - Y["random"].mean(0)
    gap, ci = boot(d, seed=1)
    sd = float(d.std(ddof=1))
    half = gap / 2
    out["oracle_minus_random"] = {"mean": gap, "ci95_worlds": ci, "sd_per_world": sd,
                                  "worlds_needed_80pct_power_half_gap": (int(np.ceil(((1.96 + 0.84) * sd / half) ** 2))
                                                                          if half > 0 else None)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"positive_control_{a.variant}.json").write_text(json.dumps(out, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("fuel_cells_near_assay",)}, default=float)[:1500])


if __name__ == "__main__":
    main()
