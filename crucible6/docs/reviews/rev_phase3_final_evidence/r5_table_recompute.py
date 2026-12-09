"""WS-REV2 (REV_PHASE3_FINAL): independent recomputation of STAT_PHASE3_R5 section 9.4 (the registration-cited table)
from the committed compact evidence (evidence/raw/STAT-P3-R5-20261209/records_contrast.npz), written from the draft's
rule text (1.4.4-1.4.5), not from p4_rule / p5_report.

Decoding (p5_report.export_evidence docstring): p counts over C(12, 6) = 924; bits 0..3 = d > 0, ci_lo > 0, ci_hi < 0,
covered; <arm>_gmax_flip_num = the largest per-checkpoint mean gain (numerator over 8 S W = 3072) among checkpoints
whose sign-flip test passes, or -32768 if none passes. Rows: replicate-major, F contrasts per replicate (F1: 3; F2: 12
= 4 types x 3 competitors, types thermal, ignition, mixing, catalysis).

Two m* readings: (1) the values round 5 used (unrounded, p5_results.json m_star_for_floor); (2) the REGISTERED
3-decimal values (protocol.M_STAR_BY_TYPE / the draft). Standard library + numpy only.

usage: python r5_table_recompute.py <evidence dir> <out json>"""
import json
import math
import sys
from pathlib import Path

import numpy as np

NO_FLIP = -32768
SCALE = 8 * 6 * 64
N = 924
OTHER = ("thermal", "ignition", "mixing", "catalysis")
REGISTERED = {"intake": 0.233, "thermal": 0.162, "ignition": 0.165, "mixing": 0.225, "catalysis": 0.216}


def holm_adj(p):
    """Holm step-down adjusted p-values (monotone)."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    m, run, out = len(p), 0.0, [0.0] * len(p)
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def cp(k, n, a=0.05):
    """Clopper-Pearson by bisection on the binomial tail (no scipy)."""
    def pmf(j, p):
        if p <= 0.0 or p >= 1.0:
            return float((j == 0 and p <= 0.0) or (j == n and p >= 1.0))
        return math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                        + j * math.log(p) + (n - j) * math.log1p(-p))

    def tail_ge(p):   # P(X >= k)
        return 1.0 - math.fsum(pmf(j, p) for j in range(k))

    def tail_le(p):   # P(X <= k)
        return math.fsum(pmf(j, p) for j in range(k + 1))

    def solve(f, target, inc):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if (f(mid) < target) == inc:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lo = 0.0 if k == 0 else solve(tail_ge, a / 2, True)
    hi = 1.0 if k == n else solve(tail_le, a / 2, False)
    return lo, hi


def verdicts(z, cell, mstar):
    n, F, _ = (int(x) for x in z["shape"])
    pd = z["p_dir_count"].astype(float).reshape(n, F) / N
    pn = z["p_nd_count"].astype(float).reshape(n, F) / N
    b = z["bits"].astype(int).reshape(n, F)
    lo_pos, hi_neg = (b >> 1) & 1, (b >> 2) & 1
    types = OTHER if cell.startswith("f2/") else ("intake",)
    m = np.asarray([mstar[types[j // 3]] if len(types) > 1 else mstar[types[0]] for j in range(F)])
    learn = {}
    for arm in ("cam", "x"):
        g = z[f"{arm}_gmax_flip_num"].astype(int).reshape(n, F)
        learn[arm] = (g != NO_FLIP) & (g / SCALE >= m[None, :])
    floor = ~(learn["cam"] | learn["x"])
    out = np.empty((n, F), object)
    for e in range(n):
        h2, hn = holm_adj(list(pd[e])), holm_adj(list(pn[e]))
        for j in range(F):
            fa = h2[j] < 0.05 and lo_pos[e, j] == 1
            sl = h2[j] < 0.05 and hi_neg[e, j] == 1
            nd = hn[j] < 0.05
            if floor[e, j]:
                v = "NA"
            elif fa:
                v = "F"
            elif sl:
                v = "S"
            elif nd:
                v = "ND"
            else:
                v = "INC"
            out[e, j] = v
    return out


def summary(v):
    n = v.shape[0]
    x0 = v[:, 0]
    d = np.isin(v, ("F", "S")).any(1)
    k = int(d.sum())
    lo, hi = cp(k, n)
    return {"n": n, "x0": {c: round(100 * float(np.mean(x0 == c)), 2) for c in ("F", "S", "ND", "NA", "INC")},
            "family_dir": round(100 * k / n, 2), "family_dir_cp95": [round(100 * lo, 2), round(100 * hi, 2)],
            "family_nd": round(100 * float(np.isin(v, ("ND",)).any(1).mean()), 2)}


def main():
    ev, outp = Path(sys.argv[1]), Path(sys.argv[2])
    res = json.loads((ev / "p5_results.json").read_text())
    used = {t: v["m_star_for_floor"] for t, v in res["m_star_S6"].items()}
    z = np.load(ev / "records_contrast.npz")
    cells = sorted({k.split("|")[0] for k in z.files})
    out = {"m_star_used_by_round5": used, "m_star_registered": REGISTERED, "cells": {}}
    for c in cells:
        zc = {f: z[f"{c}|{f}"] for f in ("bits", "p_dir_count", "p_nd_count", "shape", "cam_gmax_flip_num",
                                         "x_gmax_flip_num")}
        a = summary(verdicts(zc, c, used))
        b = summary(verdicts(zc, c, REGISTERED))
        out["cells"][c] = {"round5_mstar": a, "registered_mstar": b}
        print(f"{c:22s} r5-m*: x0 {a['x0']} fam_dir {a['family_dir']} {a['family_dir_cp95']} fam_nd {a['family_nd']}"
              f" | registered m*: fam_dir {b['family_dir']} x0F {b['x0']['F']} x0NA {b['x0']['NA']}")
    outp.write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
