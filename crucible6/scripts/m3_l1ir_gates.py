#!/usr/bin/env python
"""Gates G2 and G3 of the F2 L1i-r variant (D6-51) on its recorded 128-world VALIDATION pool (evaluator side; never a
learner input; no training).

* G2: the random policy's (uniform actions and utterances) fraction of non-zero world-episodes (team net chemical
  energy != 0 over the world's first episode), 2 repeats per world; the privileged chemistry oracle for scale.
* G3: the communication positive control - WS-CD's Track D expert / novice pair (crucible6.ref.trackd_l1i: the assay
  body names the fuel, the novice acts on it; honest perception) with the channel vs the same scripts with the channel
  cut (receivers get silence; speakers still choose and pay): team net chem per condition with world-level CIs, the
  paired gap with its CI, and the worlds needed for 80% power on HALF that gap (two-sided alpha 0.05).

    m3_l1ir_gates.py --workers 16 --out DIR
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


def _ep(args):
    seed, p, s0, policy, rep = args
    from crucible6 import ref, schema
    from crucible6.env import ladder
    from crucible6.env.signals import intake_energy
    from crucible6.gen import m3levels
    from l1_world_diagnostics import oracle_actions
    cfg = m3levels.level_cfg("L1i-r")
    g = np.random.default_rng([int(seed) & 0xFFFFFFFF, rep, 7 if policy == "oracle" else 11])
    Bw = schema.utter_bandwidth(cfg)
    target = ladder.best_option(cfg, p, s0, None)
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    total = 0
    for _ in range(cfg.horizon):
        if not np.asarray(s["agent_alive"]).any():
            break
        if policy == "oracle":
            a, u = oracle_actions(cfg, p, s, target, g), np.zeros((cfg.n_agents, Bw), np.int32)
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


def n_for_half(d):
    d = np.asarray(d, np.float64)
    half = d.mean() / 2
    return int(np.ceil(((1.96 + 0.84) * d.std(ddof=1) / half) ** 2)) if half > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import m3_pilot as MP
    from crucible6.gen import m3levels
    from crucible6.ref import trackd_l1i
    t0 = time.time()
    _, va = MP.pools("F2_assay_novice", "L1i-r", train=False)
    cfg = m3levels.level_cfg("L1i-r")
    W = len(va)
    jobs = [(va.seeds[w], va.params[w], va.states[w], pol, e) for w in range(W) for pol in ("random", "oracle")
            for e in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(_ep, jobs, chunksize=1)
    Y = {"random": np.zeros((a.episodes, W)), "oracle": np.zeros((a.episodes, W))}
    for (sd, _, _, pol, e), y in zip(jobs, res):
        Y[pol][e, va.seeds.index(sd)] = y
    out = {"level": "L1i-r", "config_sha256": m3levels.config_record(cfg)["config_sha256"], "n_worlds": W,
           "validation_seeds_sha256": __import__("hashlib").sha256(json.dumps([int(s) for s in va.seeds]).encode()).hexdigest()}
    for pol, M in Y.items():
        m, ci = boot(M.mean(0))
        out["G2_" + pol] = {"nonzero_fraction": float((M != 0).mean()), "mean": m, "ci95_worlds": ci,
                            "n_nonzero": int((M != 0).sum()), "n_world_episodes": int(M.size)}
    fc = trackd_l1i.family_check(cfg, list(zip(va.params, va.states)), workers=a.workers, seeds=va.seeds)
    ti, ta = np.asarray(fc["team_chem_intact"], np.float64), np.asarray(fc["team_chem_ablated"], np.float64)
    gap = ti - ta
    out["G3_comm_positive_control"] = {
        "with_channel": dict(zip(("mean", "ci95_worlds"), boot(ti, seed=1))),
        "channel_cut": dict(zip(("mean", "ci95_worlds"), boot(ta, seed=2))),
        "paired_gap": dict(zip(("mean", "ci95_worlds"), boot(gap, seed=3))),
        "gap_sd_per_world": float(gap.std(ddof=1)), "worlds_needed_80pct_power_half_gap": n_for_half(gap),
        "worlds_gap_positive": int((gap > 0).sum()), "worlds_gap_negative": int((gap < 0).sum()),
        "sign_flip_p": fc["sign_flip_p"], "invariant_failures": fc["invariant_failures"],
        "novice_gap_mean": float(np.mean(fc["novice_gap_per_world"])),
        "nonzero_fraction_with_channel": float((ti != 0).mean()), "nonzero_fraction_cut": float((ta != 0).mean())}
    out["wall_s"] = time.time() - t0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "l1ir_gates.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
