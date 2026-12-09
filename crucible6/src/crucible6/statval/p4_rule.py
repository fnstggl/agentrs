"""WS-STAT round 4 (docs/STAT_PHASE3_R4.md): the seed-level redesign of the Phase 3 primary contrast (D6-108).
EVALUATOR-SIDE, DEVELOPMENT DATA.

Per arm a and seed s, with the worlds as fixed design points:
    v[a, s]    = mean over worlds of A[a, s, w]            (A = sum_k lambda_k gain_k, fsum, exact lambda)
    g[a, s, k] = mean over worlds of gain[a, s, w, k]      (gain over the arm's own initial weights)

Seed-level inference (S seeds per arm, the 2S pooled seed values, PI = every split into two groups of S, |PI| =
C(2S, S); D_pi = mean(group 1) - mean(group 2); ties counted with the 1e-12 tolerance of the lead's tie ruling):
* directional: two-sided exact permutation p = #{pi: |D_pi| >= |d| - tol} / |PI| (D6-108 item 1);
* CI95 (pre-declared: permutation inversion under the shift model): {delta: p(delta) >= 0.05}, p(delta) the
  two-sided permutation p of (cam - delta) vs X; found by bisection outward from d on each side;
* equivalence (TOST +-0.05 at seed level, permutation of shifted data): p_up = #{pi: D_pi(+Delta) <= d - Delta + tol}
  / |PI|, p_lo = #{pi: D_pi(-Delta) >= d + Delta - tol} / |PI|, p_TOST = max; p_ND = max over the AUC and every claim
  checkpoint;
* floor, "learns detectably" at some claim checkpoint k:
  (i)  "d3": the one-sided sign-flip p of g[a, ., k] < 0.05 AND mean_s g[a, s, k] >= m*(type) (the measured D3 MDE);
  (ii) "seed": the one-sided sign-flip p of g[a, ., k] < 0.05 (no magnitude threshold);
  sign-flip p = #{eps in {+-1}^S: sum_s eps_s |g_s| >= sum_s g_s - tol} / 2^S (minimum 1/32 at S = 5).
"""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np

from . import p3_contrast as P

DELTA = 0.05
ALPHA = 0.05
TOL = 1e-12
QUANT = ("auc", "k1", "k2", "k3", "k4")
M_STAR_D3 = {"intake": 0.243, "thermal": 0.183, "ignition": 0.184, "mixing": 0.247, "catalysis": 0.228}  # round 3


@lru_cache(maxsize=None)
def splits(S: int):
    """(M [N, 2S] bool: membership of group 1; c [N] = (2 m - S) / S with m = #first-arm seeds in group 1)."""
    M = np.zeros((math.comb(2 * S, S), 2 * S), bool)
    for r, comb in enumerate(itertools.combinations(range(2 * S), S)):
        M[r, list(comb)] = True
    c = (2 * M[:, :S].sum(1) - S) / S
    return M, c


@lru_cache(maxsize=None)
def signs(S: int) -> np.ndarray:
    return np.asarray(list(itertools.product((1.0, -1.0), repeat=S)))


def perm_dist(a: np.ndarray, b: np.ndarray):
    """D_pi for every split of the pooled values (a first), the observed difference d, and c."""
    S = len(a)
    M, c = splits(S)
    v = np.concatenate([a, b]).astype(np.float64)
    D = (2.0 * (M @ v) - v.sum()) / S
    return D, float(a.mean() - b.mean()), c


def p_two(D, d) -> float:
    return float(np.mean(np.abs(D) >= abs(d) - TOL))


def p_shift(D, c, d, delta) -> float:
    """Two-sided permutation p of the shifted data (first arm - delta) vs the second."""
    return float(np.mean(np.abs(D - delta * c) >= abs(d - delta) - TOL))


def ci95(D, c, d, alpha: float = ALPHA, iters: int = 60) -> tuple:
    """Permutation-inverted interval {delta: p(delta) >= alpha}, bisection outward from d on each side."""
    span = float(np.max(np.abs(D))) + abs(d) + 1.0
    out = []
    for sgn in (-1.0, 1.0):
        inside, outside = 0.0, span
        if p_shift(D, c, d, d + sgn * outside) >= alpha:          # no rejection even far out: unbounded
            out.append(-math.inf if sgn < 0 else math.inf)
            continue
        for _ in range(iters):
            mid = 0.5 * (inside + outside)
            if p_shift(D, c, d, d + sgn * mid) >= alpha:
                inside = mid
            else:
                outside = mid
        out.append(d + sgn * inside)
    return out[0], out[1]


def p_tost(D, c, d, delta: float = DELTA) -> float:
    p_up = float(np.mean(D - delta * c <= d - delta + TOL))
    p_lo = float(np.mean(D + delta * c >= d + delta - TOL))
    return max(p_up, p_lo)


def p_signflip(g: np.ndarray) -> float:
    """One-sided exact sign-flip p of H0 'no gain' against 'gain > 0'."""
    e = signs(len(g))
    return float(np.mean(e @ np.abs(g) >= g.sum() - TOL))


def seed_values(y: np.ndarray) -> dict:
    """y [S, W, 5] -> per-seed v (AUC) and g_k (k = 1..4), means over the shared worlds."""
    gn = P.gains(y)
    return {"auc": P.auc(gn).mean(1), **{f"k{k + 1}": gn[..., k].mean(1) for k in range(4)}}


def learns(sv: dict, floor: str, m_star: float | None) -> bool:
    if floor == "none":
        return True
    for k in range(1, 5):
        g = sv[f"k{k}"]
        if p_signflip(g) < ALPHA and (floor == "seed" or g.mean() >= m_star):
            return True
    return False


def contrast(sv_cam: dict, sv_x: dict, with_ci: bool = True) -> dict:
    D, d, c = perm_dist(sv_cam["auc"], sv_x["auc"])
    out = {"d": d, "p_dir": p_two(D, d)}
    if with_ci:
        out["ci_lo"], out["ci_hi"] = ci95(D, c, d)
    pt = {"auc": p_tost(D, c, d)}
    for q in QUANT[1:]:
        Dq, dq, cq = perm_dist(sv_cam[q], sv_x[q])
        pt[q] = p_tost(Dq, cq, dq)
        out[f"{q}:d"] = dq
    out.update({f"{q}:p_tost": v for q, v in pt.items()})
    out["p_nd"] = max(pt.values())
    return out


FLOORS = ("none", "d3", "seed")


def decide(stats: dict, learn: dict, alpha: float = ALPHA) -> dict:
    """D6-108 decision over one family: stats {key: contrast(...)}; learn {key: (cam_learns, x_learns)} for one floor.
    Holm over the family's p_dir and, separately, its p_nd. No seed rule (dropped as redundant)."""
    from ..evalx.l1a2 import holm
    h2 = holm({k: s["p_dir"] for k, s in stats.items()}, alpha)
    hn = holm({k: s["p_nd"] for k, s in stats.items()}, alpha)
    out = {}
    for k, s in stats.items():
        floor = not (learn[k][0] or learn[k][1])
        faster = bool(h2[k][1] and s["d"] > 0 and s.get("ci_lo", math.inf) > 0)     # CI side agreement (b)
        slower = bool(h2[k][1] and s["d"] < 0 and s.get("ci_hi", -math.inf) < 0)
        nd = bool(hn[k][1])
        if floor:
            v = "NOT_ANSWERED"
        elif faster:
            v = "FASTER_WITHIN" if nd else "FASTER"
        elif slower:
            v = "SLOWER_WITHIN" if nd else "SLOWER"
        elif nd:
            v = "NO_DIFFERENT"
        else:
            v = "INCONCLUSIVE"
        out[k] = v
    return out
