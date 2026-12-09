"""WS-REV2 (REV_PHASE3_FINAL): two generic properties of the registered seed-level rule at S = 6 that the round-5
table does not show (synthetic per-seed values; NOT the Family A v2 banks; no floor, no Holm: one contrast).

(1) Size of the exact two-sided permutation test (all 924 splits, ties within 1e-12, alpha 0.05) at EQUAL means as the
    two arms' per-seed spread ratio grows beyond round 5's measured ~1.6 (normal seeds), and under skewed seed
    distributions (a zero-inflated arm: most seeds near 0, a few seeds large, vs a symmetric arm with the same mean).
(2) The shape-sensitive LABEL (sample per-seed SD ratio, larger / smaller, > 1.4): how often it fires on a directional
    rejection when the true spread ratio is 1 (equal shape) and when it is 1.6 / 3, i.e. its false-alarm and hit rates.

usage: python shape_label_sim.py <out json> [reps]"""
import itertools
import json
import sys

import numpy as np

S = 6
TOL = 1e-12


def splits():
    rows = []
    for comb in itertools.combinations(range(2 * S), S):
        r = np.zeros(2 * S)
        r[list(comb)] = 1.0
        rows.append(r)
    return np.asarray(rows)


M = splits()                       # [924, 12]; row 0 is the identity split (CAM = first S)
W1 = M / S - (1 - M) / S           # T = z @ W1.T


def p_two(z):
    T = z @ W1.T                   # [R, 924]
    t = T[:, :1]
    return np.mean(np.abs(T) >= np.abs(t) - TOL, axis=1)


def sd_ratio(a, b):
    sa, sb = a.std(axis=1, ddof=1), b.std(axis=1, ddof=1)
    hi, lo = np.maximum(sa, sb), np.minimum(sa, sb)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(hi == 0, 1.0, np.where(lo == 0, np.inf, hi / lo))


def run(gen_a, gen_b, reps, rng, chunk=10000):
    rej = lab = lab_all = 0
    n = 0
    while n < reps:
        m = min(chunk, reps - n)
        a, b = gen_a(rng, m), gen_b(rng, m)
        p = p_two(np.concatenate([a, b], axis=1))
        r = sd_ratio(a, b)
        rj = p < 0.05
        rej += int(rj.sum())
        lab += int((rj & (r > 1.4)).sum())
        lab_all += int((r > 1.4).sum())
        n += m
    return {"reps": reps, "size_pct": round(100 * rej / reps, 2),
            "label_rate_among_rejections_pct": round(100 * lab / max(rej, 1), 1),
            "label_rate_all_pct": round(100 * lab_all / reps, 1)}


def normal(sd):
    return lambda rng, m: rng.normal(0.0, sd, size=(m, S))


def zero_inflated(p_big, big):
    """each seed is `big` with probability p_big, else 0; centred to mean 0 in expectation (mean p_big * big)."""
    return lambda rng, m: (rng.random((m, S)) < p_big) * big - p_big * big


def main():
    out_p = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    rng = np.random.default_rng(20261209)
    res = {"S": S, "splits": int(M.shape[0]), "alpha": 0.05, "note": __doc__.split("\n\n")[0], "cells": {}}
    cells = {
        "normal ratio 1 (equal shape)": (normal(0.1), normal(0.1)),
        "normal ratio 1.6 (round 5 a9/a10 regime)": (normal(0.16), normal(0.1)),
        "normal ratio 2": (normal(0.2), normal(0.1)),
        "normal ratio 3": (normal(0.3), normal(0.1)),
        "normal ratio 10": (normal(1.0), normal(0.1)),
        "zero-inflated 1-in-6 seeds (0.6) vs normal sd 0.1": (zero_inflated(1 / 6, 0.6), normal(0.1)),
        "zero-inflated 1-in-6 seeds (0.6) vs normal sd 0.25": (zero_inflated(1 / 6, 0.6), normal(0.25)),
        "zero-inflated 2-in-6 seeds (0.3) vs normal sd 0.1": (zero_inflated(1 / 3, 0.3), normal(0.1)),
    }
    for name, (ga, gb) in cells.items():
        res["cells"][name] = run(ga, gb, reps, rng)
        print(f"{name:55s} {res['cells'][name]}", flush=True)
    with open(out_p, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
