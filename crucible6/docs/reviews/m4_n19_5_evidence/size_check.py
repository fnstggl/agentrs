"""Reviewer: size of the IMPLEMENTED T5c (evalx/science/t5c.py: t5c) on natural-bank-like null cells, with the
reviewer's own world generator and fresh seeds (base 7_700_000; the simulation used 1001 / 2002 / 3003).
Size = P(calibration rejects); INCONCLUSIVE counts as non-rejection. 95% Clopper-Pearson CIs.

Families (each cell: L layouts, imbalance, persistence r, between-layout tau, population rate p0; null p = the
population mean of expit(logit p0 + tau Z), by Gauss-Hermite quadrature):
  fixed   - the simulation's model (case counts n_j, episodes of exactly r cases, iid outcomes given the layout);
  geom    - episode lengths geometric with mean r (outcome independent of length);
  clump-m - every outcome is shared by m consecutive episodes of a layout (a persistent run split m times by an agent
            passing within rho, a hash-filtered tick or an oscillating precondition; or m adjacent cells of one
            structure). Episode counts are m times larger; outcomes are not independent within a layout;
  onset-d - the first case of an episode hits with probability q_j + d (clipped), later cases with q_j; the claim's
            p is the CASE-level population rate (the contract's "for a cell at time t0 where pre holds").
Usage: python size_check.py R out.json [workers]"""
import hashlib, itertools, json, math, sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import beta

from crucible6.evalx.science import t5c as T5

NTOT = 600
BASE = 7_700_000
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def pop_rate(p0, tau):
    return float(np.sum(GH_W * expit(math.log(p0 / (1 - p0)) + tau * GH_X)) / np.sum(GH_W))


def weights(g, L, imb):
    if imb == "ln1":
        return g.lognormal(0.0, 1.0, L)
    s = float(imb)
    rest = g.dirichlet(np.full(L - 1, 4.0)) * (1 - s)
    return np.r_[s, rest]


def one_world(g, L, imb, r, tau, p0, fam):
    w = weights(g, L, imb)
    n = np.maximum(1, np.round(NTOT * w / w.sum()).astype(int))
    q = expit(math.log(p0 / (1 - p0)) + tau * g.standard_normal(L))
    e, k, cases_hit, cases = [], [], 0, 0
    for nj, qj in zip(n, q):
        if fam == "fixed" or fam.startswith("onset"):
            lens = [r] * (nj // r) + ([nj % r] if nj % r else [])
        else:
            lens, left = [], nj
            while left > 0:
                ln = min(left, int(g.geometric(1.0 / r)))
                lens.append(ln)
                left -= ln
        if fam.startswith("clump"):
            m = int(fam.split("-")[1])
            lens = [x for x in lens for _ in range(m)]          # each run split into m episodes
            out = np.repeat(g.random((len(lens) + m - 1) // m) < qj, m)[:len(lens)]
        elif fam.startswith("onset"):
            d = float(fam.split("-")[1])
            first = g.random(len(lens)) < min(1.0, max(0.0, qj + d))
            later = g.random(len(lens)) < qj                    # persistent outcome of the rest of the run
            out = first
            cases_hit += int(first.sum()) + int(sum((ln - 1) * int(x) for ln, x in zip(lens, later)))
            cases += int(sum(lens))
        else:
            out = g.random(len(lens)) < qj
        e.append(len(lens))
        k.append(int(out.sum()))
    return e, k


def onset_case_rate(p0, tau, r, d):
    """Case-level population rate of the onset model: (q + d clipped + (r - 1) q) / r averaged over layouts."""
    q = expit(math.log(p0 / (1 - p0)) + tau * GH_X)
    v = (np.clip(q + d, 0, 1) + (r - 1) * q) / r
    return float(np.sum(GH_W * v) / np.sum(GH_W))


def run_cell(args):
    fam, L, imb, r, tau, p0, R = args
    key = hashlib.sha256(repr((fam, L, str(imb), r, tau, p0)).encode()).digest()
    g = np.random.default_rng([BASE, int.from_bytes(key[:4], "little")])
    if fam.startswith("onset"):
        p = onset_case_rate(p0, tau, r, float(fam.split("-")[1]))
    else:
        p = pop_rate(p0, tau)
    p = min(max(p, 1 / 1024), 1023 / 1024)
    rej = inc = 0
    reasons = {}
    for _ in range(R):
        e, k = one_world(g, L, imb, r, tau, p0, fam)
        o = T5.t5c(e, k, p, 0.01)
        if o["status"] != "OK":
            inc += 1
            reasons[o["reason"]] = reasons.get(o["reason"], 0) + 1
        elif o["calibration_rejects"]:
            rej += 1
    lo = 0.0 if rej == 0 else float(beta.ppf(0.025, rej, R - rej + 1))
    hi = 1.0 if rej == R else float(beta.ppf(0.975, rej + 1, R - rej))
    return {"family": fam, "L": L, "imbalance": imb, "r": r, "tau": tau, "p0": p0, "p": p, "R": R,
            "rejections": rej, "size": rej / R, "ci95": [lo, hi], "abstain": inc / R, "reasons": reasons}


def cells(R):
    nb = list(itertools.product((12, 24), ("ln1", 0.3, 0.6), (8, 32, 128), (0.5, 1.0), (0.1, 0.5, 0.9)))
    out = [("fixed",) + c + (R,) for c in nb]
    out += [("geom",) + c + (R,) for c in nb]
    for m in (2, 4, 8):
        out += [(f"clump-{m}", L, imb, r, tau, p0, R) for (L, imb, r, tau, p0) in nb if r in (8, 32)]
    for d in (0.1, 0.3):
        out += [(f"onset-{d}", L, imb, r, tau, p0, R) for (L, imb, r, tau, p0) in nb if r in (8, 32)]
    # beyond the simulated grid: rates near 0 and 1
    out += [("fixed", L, imb, r, tau, p0, R) for L in (12, 24) for imb in ("ln1", 0.3) for r in (8, 32)
            for tau in (0.5, 1.0) for p0 in (0.01, 0.03, 0.97, 0.99)]
    return out


if __name__ == "__main__":
    R, outp = int(sys.argv[1]), sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    cs = cells(R)
    with Pool(nw) as pool:
        res = pool.map(run_cell, cs, chunksize=1)
    json.dump(res, open(outp, "w"), indent=0)
    for fam in sorted({x["family"] for x in res}):
        rs = [x for x in res if x["family"] == fam]
        w = max(rs, key=lambda x: x["size"])
        print(f"{fam:10s} cells {len(rs):3d}  worst size {w['size']:.4f} CI {w['ci95'][0]:.4f}-{w['ci95'][1]:.4f} "
              f"at L {w['L']} imb {w['imbalance']} r {w['r']} tau {w['tau']} p0 {w['p0']}; mean size "
              f"{np.mean([x['size'] for x in rs]):.4f}; cells > 1.5%: {sum(x['size'] > 0.015 for x in rs)}; "
              f"mean abstention {np.mean([x['abstain'] for x in rs]):.3f}")
