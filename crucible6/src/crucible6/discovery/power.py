"""Power of the D3 decision rule (protocol section 8.4): the probability that `verifier.compare` (the exact
reproducibility rule: hierarchical bootstrap, one-sided test against the margin, Holm over the controls, CI95 lower
bound above the margin, >= 80% of seeds and >= 50% of worlds positive) passes, for a learner whose true reproduction
rate exceeds every chance control by k x margin, at W fresh worlds.

    python -m crucible6.discovery.power --out DIR [--reps 200]

MODEL-BASED (a simulation of the decision rule, not of any learner). Per replicate:
* base rate b of the chance controls (per agent-episode); per world either b (homogeneous) or
  b_w ~ Beta with mean b and concentration 20 (heterogeneous worlds);
* candidate rate p_sw = clip(b_w + delta x m_s x h_w), delta = k x margin, with seed multipliers
  m_s = exp(N(0, sigma_s) - sigma_s^2 / 2) and world multipliers h_w ~ Gamma(kappa, 1 / kappa) (mean 1), or 1 for the
  homogeneous setting;
* observed per-(seed, world) rates: Binomial(n, p) / n with n = agents per world x episodes per world;
* controls as the verifier has them: random and frozen (S seeds each, rate b_w), the contingency-shuffled replay
  (S seeds, rate b_w), WAIT-only (0).
Each cell is estimated from `reps` replicates; the detection probability comes with its Clopper-Pearson interval.
k = 1 sits on the margin, so its detection probability is the rule's size there (about alpha or less).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

GRID = {"n_worlds": (32, 64, 128), "k_margin": (1, 2, 4), "base_rate": (0.01, 0.10), "episodes": (1, 4),
        "heterogeneity": ("homogeneous", "heterogeneous")}
SEEDS, AGENTS = 5, 2                       # learner seeds; agents per Family A world


def simulate_cell(n_worlds: int, k: float, base: float, episodes: int, hetero: str, reps: int, proto, tag: str,
                  seed: int = 0) -> dict:
    from ..benchmarks.statistical_analysis import rate_with_ci
    from . import levels as LV
    from .verifier import compare
    m = LV.margin("D3")
    delta = k * m
    n = AGENTS * episodes
    rng = np.random.default_rng(seed)
    hits = 0
    for rep in range(reps):
        if hetero == "heterogeneous":
            conc = 20.0
            bw = rng.beta(base * conc, (1 - base) * conc, n_worlds)
            ms = np.exp(rng.normal(0, 0.25, SEEDS) - 0.25 ** 2 / 2)
            hw = rng.gamma(2.0, 0.5, n_worlds)
        else:
            bw = np.full(n_worlds, base)
            ms = np.ones(SEEDS)
            hw = np.ones(n_worlds)
        p = np.clip(bw[None, :] + delta * ms[:, None] * hw[None, :], 0, 1)
        cand = rng.binomial(n, p) / n
        ctl = lambda: rng.binomial(n, np.broadcast_to(bw, (SEEDS, n_worlds))) / n          # noqa: E731
        res = compare(cand, {"random": ctl(), "frozen": ctl(), "contingency_shuffled_replay": ctl(),
                             "wait_only": np.zeros((1, n_worlds))}, m, f"power/{tag}/{rep}",
                      paired=("frozen", "contingency_shuffled_replay"), proto=proto)
        hits += int(res["status"] == "PASS")
    r = rate_with_ci(hits, reps)
    return {"n_worlds": n_worlds, "k_margin": k, "effect": delta, "base_rate": base, "episodes_per_world": episodes,
            "agent_episodes_per_world": n, "heterogeneity": hetero, "reps": reps, "detected": hits,
            "detection_probability": r["rate"], "ci95": r["ci95"]}


def run(out_dir, reps: int = 200, bootstrap: int = 1000, grid=GRID, log=print) -> dict:
    from . import levels as LV
    t0, cpu0 = time.time(), time.process_time()
    proto = dict(LV.VERIFIER, bootstrap_resamples=int(bootstrap))
    cells = []
    for i, (W, k, b, E, h) in enumerate(itertools.product(grid["n_worlds"], grid["k_margin"], grid["base_rate"],
                                                          grid["episodes"], grid["heterogeneity"])):
        c = simulate_cell(W, k, b, E, h, reps, proto, f"{W}/{k}/{b}/{E}/{h}", seed=1000 + i)
        cells.append(c)
        log(f"W={W:3d} k={k} b={b:.2f} E={E} {h:13s} P(detect)={c['detection_probability']:.3f} {c['ci95']}")
    out = {"schema": "crucible6/discovery-power/v1", "model": __doc__, "grid": {k: list(v) for k, v in grid.items()},
           "seeds": SEEDS, "agents_per_world": AGENTS, "bootstrap_resamples": int(bootstrap),
           "protocol_sha256": LV.protocol_sha256(), "cells": cells,
           "cost": {"wall_s": time.time() - t0, "cpu_s": time.process_time() - cpu0}}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "power.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    run(a.out, a.reps, a.bootstrap)


if __name__ == "__main__":
    main()
