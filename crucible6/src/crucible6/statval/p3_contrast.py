"""WS-STAT round 3 (docs/STAT_PHASE3_CONTRASTS.md): the Phase 3 primary contrast of PHASE3_PREREG_DRAFT revision 2
(2bc80ab76) section 1.4; its size, false-equivalence rate and power on the Family A v2 banks; and the per-type
confirmation power at larger W. EVALUATOR-SIDE, DEVELOPMENT DATA.

STABLE ENTRY POINT (the lead's cross-test with WS-P3B's independent implementation):

    evaluate_family(y, m_star, *, resamples=10_000, suffix="", alpha=0.05) -> {"<type>/cam-vs-<X>": record}

with record["verdict"] in VERDICTS. The shared fixtures are tests/data/statval_p3_contrast_fixtures.json.gz, written by
`python -m crucible6.statval.p3_contrast fixtures --out <file>` and checked by tests/test_statval_p3.py.

The decision (draft 1.4.2-1.4.4) is transcribed here. The bootstrap is `evalx.l1a2.hierarchical_replicates` and Holm is
`evalx.l1a2.holm`, both imported. Intervals are `numpy.percentile` with its default (linear) interpolation; the draft
does not name a method.

The lead's tie ruling (after WS-STAT found the transcription-order dependence) is applied:
1. every weighted sum over checkpoints (the AUC sum_k lambda_k gain_k) uses correctly rounded summation
   (`math.fsum`, k ascending), which is exactly order-independent;
2. bootstrap p-values count ties inclusively with an absolute tolerance of 1e-12: q* <= c + 1e-12 for p_le and
   q* >= c - 1e-12 for p_ge.

    python -m crucible6.statval.p3_contrast run --out DIR --bank-dir DIR [--cells type/name ...] [--ext]
    python -m crucible6.statval.p3_contrast dpower --out DIR --bank-dir DIR --v3-sha SHA [--types ...]
    python -m crucible6.statval.p3_contrast fixtures --out FILE
    python -m crucible6.statval.p3_contrast report --out DIR [--r2 DIR] [--evidence DIR]
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import os
import time
from pathlib import Path

import numpy as np

API_VERSION = "statval-p3-contrast/v3"                         # v3: the final rule (D6-108 + D6-109)
API_VERSION_V2 = "statval-p3-contrast/v2"                      # the bootstrap rule of rounds 3 (exact lambda)
DRAFT = "PHASE3_PREREG_DRAFT revision 2 (2bc80ab76), sections 1.4.2-1.4.4"
CHECKPOINTS = (1e5, 3e5, 1e6, 3e6)


def trapezoid_lambda(checkpoints=CHECKPOINTS) -> np.ndarray:
    """The draft's DEFINITION (the lead's ruling: the definition governs, not the printed 4-decimal values): the
    trapezoid rule on log10(n) over the claim checkpoints, normalised to sum 1, in double precision:
    w_i = log10 n_{i+1} - log10 n_i; raw = (w_1 / 2, (w_1 + w_2) / 2, ..., w_last / 2); lambda = raw / fsum(raw).
    = (0.16150375373557727, 0.3384962462644227, 0.3384962462644227, 0.16150375373557727)."""
    g = [math.log10(x) for x in checkpoints]
    w = [g[i + 1] - g[i] for i in range(len(g) - 1)]
    raw = [w[0] / 2] + [(w[i] + w[i + 1]) / 2 for i in range(len(w) - 1)] + [w[-1] / 2]
    s = math.fsum(raw)
    return np.asarray([v / s for v in raw])


LAMBDA = trapezoid_lambda()
LAMBDA_PRINTED_R3 = (0.1615, 0.3385, 0.3385, 0.1615)           # used by the round-3 runs (code e43ed56cc, 59b39cce5)
DELTA = 0.05                                                   # equivalence margin = one D3 margin (caused rate)
ALPHA = 0.05
B = 10_000
S_REQUIRED, SEEDS_NEEDED = 5, 4                                # "at least 4 of 5 seeds"
STREAM = "crucible6/G3-P3-A2-elementary-discovery-v1/contrast/v1/{t}/cam-vs-{x}"
QUANT = ("auc", "k1", "k2", "k3", "k4")
VERDICTS = ("NOT_ANSWERED", "FASTER", "SLOWER", "FASTER_WITHIN", "SLOWER_WITHIN", "NO_DIFFERENT", "INCONCLUSIVE")
CHUNK = 100
M_STAR_PROVISIONAL = 0.15
TIE_TOL = 1e-12                                                # the lead's tie ruling


# ------------------------------------------------------------------------------------------------ the decision
def p_le(q: np.ndarray, c: float) -> float:
    """(1 + #{q* <= c + 1e-12}) / (B + 1)."""
    return float((1 + np.sum(q <= c + TIE_TOL)) / (len(q) + 1))


def p_ge(q: np.ndarray, c: float) -> float:
    """(1 + #{q* >= c - 1e-12}) / (B + 1)."""
    return float((1 + np.sum(q >= c - TIE_TOL)) / (len(q) + 1))


def p_tost(q: np.ndarray) -> float:
    """max(p_le(q, -Delta), p_ge(q, +Delta))."""
    return max(p_le(q, -DELTA), p_ge(q, +DELTA))


def gains(y) -> np.ndarray:
    """y [S, W, 5] (checkpoint 0 = initial weights, then 1e5, 3e5, 1e6, 3e6) -> gain [S, W, 4] = y_k - y_0."""
    y = np.asarray(y, np.float64)
    if y.ndim != 3 or y.shape[2] != 5:
        raise ValueError(f"y must be [S, W, 5]; got {y.shape}")
    return y[..., 1:] - y[..., :1]


def auc(g: np.ndarray) -> np.ndarray:
    """A = sum_k lambda_k gain_k with correctly rounded summation (math.fsum over k ascending): exactly
    order-independent (the lead's tie ruling)."""
    g = np.asarray(g, np.float64)
    lam = [float(v) for v in LAMBDA]
    flat = g.reshape(-1, 4)
    out = np.fromiter((math.fsum([lam[0] * r[0], lam[1] * r[1], lam[2] * r[2], lam[3] * r[3]])
                       for r in flat.tolist()), np.float64, count=len(flat))
    return out.reshape(g.shape[:-1])


def contrast_stats(y_cam, y_x, t: str, x: str, *, resamples: int = B, suffix: str = "") -> dict:
    """One contrast (draft 1.4.2). Each quantity (the AUC A = gain @ lambda, and gain_1..gain_4) is one
    hierarchical_replicates({"cam": M_cam, "x": M_x}, resamples, stream) call on the SAME stream, so the quantities
    share world and seed draws. Numeric fields only (the simulation stores them)."""
    from ..evalx.l1a2 import hierarchical_replicates
    gc, gx = gains(y_cam), gains(y_x)
    if gc.shape[0] != S_REQUIRED or gx.shape[0] != S_REQUIRED:
        raise ValueError(f"the rule is defined for {S_REQUIRED} seeds per arm")
    if gc.shape[1] != gx.shape[1]:
        raise ValueError("arms disagree on the number of worlds")
    stream = STREAM.format(t=t, x=x) + suffix
    mats = {"auc": (auc(gc), auc(gx))}
    for k in range(4):
        mats[f"k{k + 1}"] = (gc[..., k], gx[..., k])
    out = {}
    for q, (mc, mx) in mats.items():
        rep = hierarchical_replicates({"cam": mc, "x": mx}, resamples, stream)
        d = rep["cam"] - rep["x"]
        out[f"{q}:est"] = float(mc.mean() - mx.mean())
        out[f"{q}:p_tost"] = p_tost(d)
        if q == "auc":
            out["p_two"] = min(1.0, 2 * min(p_le(d, 0.0), p_ge(d, 0.0)))
            lo, hi = np.percentile(d, [2.5, 97.5])
            out["ci95_lo"], out["ci95_hi"] = float(lo), float(hi)
            a_cam, a_x = float(mc.mean()), float(mx.mean())
            out["seeds_cam_above"] = int(np.sum(mc.mean(axis=1) > a_x))    # mean_w A[CAM, s, w] > A_hat[X]
            out["seeds_x_above"] = int(np.sum(mx.mean(axis=1) > a_cam))
        else:                                                               # each arm's own gain (the floor)
            out[f"{q}:cam_g"], out[f"{q}:x_g"] = float(mc.mean()), float(mx.mean())
            out[f"{q}:cam_lo"] = float(np.percentile(rep["cam"], 2.5))
            out[f"{q}:x_lo"] = float(np.percentile(rep["x"], 2.5))
    out["p_nd"] = max(out[f"{q}:p_tost"] for q in QUANT)
    return out


def learns(st: dict, arm: str, m_star: float) -> bool:
    """Draft 1.4.3: at some claim checkpoint k, CI95 lo of G_hat[a, k] > 0 AND G_hat[a, k] >= m*."""
    return any(st[f"k{k}:{arm}_lo"] > 0 and st[f"k{k}:{arm}_g"] >= m_star for k in range(1, 5))


def _m_star_for(m_star, key: str) -> float:
    return float(m_star[key.split("/")[0]]) if isinstance(m_star, dict) else float(m_star)


def decide_family(stats: dict, m_star, alpha: float = ALPHA) -> dict:
    """Draft 1.4.4 over one contrast family: stats {"<type>/cam-vs-<X>": contrast_stats(...)}. Holm over the family's
    p_two and, separately, over its p_nd. Returns key -> decision fields."""
    from ..evalx.l1a2 import holm
    h2 = holm({k: s["p_two"] for k, s in stats.items()}, alpha)
    hn = holm({k: s["p_nd"] for k, s in stats.items()}, alpha)
    out = {}
    for k, s in stats.items():
        ms = _m_star_for(m_star, k)
        lc, lx = learns(s, "cam", ms), learns(s, "x", ms)
        floor = not (lc or lx)
        faster = bool(h2[k][1] and s["ci95_lo"] > 0 and s["seeds_cam_above"] >= SEEDS_NEEDED)
        slower = bool(h2[k][1] and s["ci95_hi"] < 0 and s["seeds_x_above"] >= SEEDS_NEEDED)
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
        out[k] = {"verdict": v, "p_two_holm": float(h2[k][0]), "p_nd_holm": float(hn[k][0]), "floor": floor,
                  "learns_cam": lc, "learns_x": lx, "directional_pass": faster or slower, "nd_pass": nd}
    return out


def evaluate_family_bootstrap_v2(y: dict, m_star, *, resamples: int = B, suffix: str = "", alpha: float = ALPHA) -> dict:
    """API v2 (round 3; superseded by `evaluate_family`, the final rule). Kept for round 3's reproducibility.

    y:       {type: {arm: array [5, W, 5]}}. Per (seed, world), the caused rate (fraction of agent-episodes in which
             the agent caused the primary manifestation) at checkpoint 0 (the arm's initial weights, the D3
             frozen-control table) and at the claim checkpoints 1e5, 3e5, 1e6, 3e6. Arm "cam" plus the competitors.
             Every arm of a type shares one world order.
    m_star:  the floor threshold, a float or {type: float}.
    The family is every (type, competitor) pair (F1: {"intake": {cam, ppo, wm_dreamer, ppo_icm}}; F2: the four other
    types). Bootstrap stream per pair: STREAM.format(t=type, x=competitor) + suffix (registered use: suffix "").
    Returns {"<type>/cam-vs-<X>": contrast_stats(...) | decide_family(...)}."""
    stats = {}
    for t in sorted(y):
        if "cam" not in y[t]:
            raise ValueError(f"type {t}: no 'cam' arm")
        for x in sorted(a for a in y[t] if a != "cam"):
            stats[f"{t}/cam-vs-{x}"] = contrast_stats(y[t]["cam"], y[t][x], t, x, resamples=resamples, suffix=suffix)
    dec = decide_family(stats, m_star, alpha)
    return {k: {**stats[k], **dec[k]} for k in stats}


# ------------------------------------------------------------------------------------------------ the final rule (v3)
def evaluate_family(y: dict, m_star, *, alpha: float = ALPHA) -> dict:
    """THE STABLE ENTRY POINT, API v3: the final Phase 3 contrast rule (D6-108 + D6-109).

    y:       {type: {arm: array [S, W, 5]}}; caused rates at the initial weights and the 4 claim checkpoints; arm "cam"
             plus the competitors; every arm of a type has the same S and the same world order. Any S >= 2.
    m_star:  the d3 floor's threshold (the D3 MDE at the design's S), a float or {type: float}.
    The family is every (type, competitor) pair given: F1 = one call with A2-intake (Holm over 3); F2 = one call with
    the 4 other types (Holm over 12).

    Per pair (statval.p4_rule):
    * per-seed values over the shared worlds (AUC by fsum, exact lambda; gains at k = 1..4);
    * directional: exact two-sided permutation p over C(2S, S) splits; Holm within the family;
    * CI95: permutation-inverted, the agreement condition only (never a 95% interval for delta, D6-109 item 4);
    * NO DIFFERENT: permutation TOST +-0.05 at the AUC and every checkpoint (intersection-union); Holm;
    * floor d3: an arm learns detectably iff at some checkpoint its one-sided sign-flip p < 0.05 AND mean gain >= m*;
    * every record carries each arm's per-seed AUC spread (SD, ddof 1; D6-109 item 3).
    Ties use the 1e-12 tolerance; verdicts are VERDICTS."""
    from ..evalx.l1a2 import holm
    from . import p4_rule as R4
    stats, learn, extra = {}, {}, {}
    for t in sorted(y):
        if "cam" not in y[t]:
            raise ValueError(f"type {t}: no 'cam' arm")
        ms = _m_star_for(m_star, f"{t}/")
        sv_cam = R4.seed_values(np.asarray(y[t]["cam"], np.float64))
        l_cam = R4.learns(sv_cam, "d3", ms)
        for x in sorted(a for a in y[t] if a != "cam"):
            yx = np.asarray(y[t][x], np.float64)
            if yx.shape[:2] != np.asarray(y[t]["cam"]).shape[:2]:
                raise ValueError(f"{t}/{x}: arms must share S and W")
            sv_x = R4.seed_values(yx)
            k = f"{t}/cam-vs-{x}"
            stats[k] = R4.contrast(sv_cam, sv_x, with_ci=True)
            learn[k] = (l_cam, R4.learns(sv_x, "d3", ms))
            extra[k] = {"cam_seed_sd": float(np.std(sv_cam["auc"], ddof=1)),
                        "x_seed_sd": float(np.std(sv_x["auc"], ddof=1)), "S": int(len(sv_cam["auc"])), "m_star": ms}
    verdicts = R4.decide(stats, learn, alpha)
    h2 = holm({k: s["p_dir"] for k, s in stats.items()}, alpha)
    hn = holm({k: s["p_nd"] for k, s in stats.items()}, alpha)
    return {k: {**stats[k], **extra[k], "verdict": verdicts[k], "p_dir_holm": float(h2[k][0]),
                "p_nd_holm": float(hn[k][0]), "learns_cam": bool(learn[k][0]), "learns_x": bool(learn[k][1]),
                "floor": not (learn[k][0] or learn[k][1])} for k in stats}


def _fixture_cases_v3() -> list:
    """Families covering every verdict at S 6 (one at S 5), integer counts out of 8, W 32, seeded."""
    rs = np.random.default_rng(20261210)
    W = 32

    def arm(gk, S=6, base=0.0, noise=True, shift=None):
        g = np.concatenate([[0.0], np.asarray(gk, float)])
        sh = np.zeros(S) if shift is None else np.asarray(shift, float)
        p = np.clip(base + g[None, None, :] + sh[:, None, None] * (g[None, None, :] > 0), 0, 1)
        p = np.broadcast_to(p, (S, W, 5))
        return rs.binomial(FIXTURE_SCALE, p) if noise else np.rint(p * FIXTURE_SCALE).astype(int)

    def rotating(gk, ahead, S=6):
        y = arm(gk, S=S, noise=False).copy()
        for w in range(W):
            y[w % S, w, 1:] += ahead
        return y

    z = (0, 0, 0, 0)
    strong = (0.25, 0.375, 0.5, 0.5)
    eq = (0.25, 0.25, 0.375, 0.375)
    return [
        ("floor", "nobody learns: NOT ANSWERED", 0.20,
         {"intake": {"cam": arm(z, base=0.05), "ppo": arm(z, base=0.05), "wm_dreamer": arm(z, base=0.05),
                     "ppo_icm": arm(z, base=0.05)}}),
        ("mixed_f1", "CAM learns strongly: FASTER vs a non-learner, SLOWER vs a stronger learner, INCONCLUSIVE vs an "
                     "equal one", 0.20,
         {"intake": {"cam": arm(strong), "ppo": arm(z, base=0.0), "wm_dreamer": arm(strong),
                     "ppo_icm": arm((0.5, 0.625, 0.75, 0.875))}}),
        ("equivalent", "equal learning curves, little noise: NO DIFFERENT", 0.20,
         {"intake": {a: arm(eq, noise=False) + (rs.random((6, W, 5)) < 0.05) for a in
                     ("cam", "ppo", "wm_dreamer", "ppo_icm")}}),
        ("within_margin", "a resolved difference of 1/48 at every checkpoint: FASTER / SLOWER within the margin", 0.20,
         {"intake": {"cam": rotating(eq, 1), "ppo": rotating(eq, 0), "wm_dreamer": rotating(eq, 2)}}),
        ("floor_decides", "CAM ahead of a non-learner by 0.125 but below m* 0.20: NOT ANSWERED although the "
                          "directional test passes", 0.20,
         {"intake": {"cam": arm((0.125, 0.125, 0.125, 0.125), noise=False), "ppo": arm(z, noise=False)}}),
        ("late_only", "CAM ahead only at 3e6 (by 0.25, little noise): FASTER, never NO DIFFERENT", 0.20,
         {"intake": {"cam": arm((0.25, 0.375, 0.375, 0.625)), "ppo": arm((0.25, 0.375, 0.375, 0.375)),
                     "ppo_icm": arm((0.25, 0.375, 0.375, 0.375))}}),
        ("f2_holm12", "F2: 4 types x 3 competitors, Holm over 12, m* per type",
         {"thermal": 0.18, "ignition": 0.18, "mixing": 0.25, "catalysis": 0.23},
         {t: {"cam": arm(strong), "ppo": arm(z), "wm_dreamer": arm(strong), "ppo_icm": arm(z)}
          for t in ("thermal", "ignition", "mixing", "catalysis")}),
        ("s5_generic", "S 5 (the rule is S-generic): FASTER vs a non-learner", 0.20,
         {"intake": {"cam": arm(strong, S=5), "ppo": arm(z, S=5)}}),
    ]


def make_fixtures() -> dict:
    """Fixtures API v3 (the final rule) for WS-P3B's cross-test."""
    out = {"api": "crucible6.statval.p3_contrast.evaluate_family", "api_version": API_VERSION,
           "rule": "D6-108 + D6-109: exact seed-level permutation test (Holm in the family), permutation-inverted CI "
                   "as the agreement condition, permutation TOST +-0.05 at the AUC and every checkpoint, floor d3 "
                   "(sign-flip p < 0.05 and mean gain >= m*)", "scale": FIXTURE_SCALE,
           "input": "y[type][arm] = y_counts / scale: [S seeds, W worlds, 5 checkpoints (init, 1e5, 3e5, 1e6, 3e6)]",
           "lambda": [repr(float(v)) for v in LAMBDA], "tie_tolerance": 1e-12,
           "compare": "verdict, flags, S exactly; p-values exactly (counts over C(2S, S), 2^S); estimates, CI bounds "
                      "and spreads within 1e-9",
           "cases": []}
    for name, desc, m_star, y in _fixture_cases_v3():
        res = evaluate_family({t: {a: np.asarray(v) / FIXTURE_SCALE for a, v in arms.items()} for t, arms in y.items()},
                              m_star)
        out["cases"].append({"name": name, "description": desc, "m_star": m_star,
                             "y_counts": {t: {a: np.asarray(v).tolist() for a, v in arms.items()}
                                          for t, arms in y.items()},
                             "expected": res})
    return out


# ------------------------------------------------------------------------------------------------ fixtures
FIXTURE_SCALE = 8                    # values are integer counts out of 8 agent-episodes (E 4 x 2 agents)


def _fixture_cases() -> list:
    """Hand-designed families covering every verdict, built from a seeded generator (integer counts out of 8)."""
    rs = np.random.default_rng(20261209)

    def arm(gk, base=0.05, W=32, seed_shift=None, noise=1.0):
        """counts [5, W, 5]: Binomial(8, p) with p = base + gain_k (+ a per-seed shift once learning starts)."""
        g = np.concatenate([[0.0], np.asarray(gk, float)])
        sh = np.zeros(5) if seed_shift is None else np.asarray(seed_shift, float)
        p = np.clip(base + g[None, None, :] + sh[:, None, None] * (g[None, None, :] > 0), 0, 1)
        p = np.broadcast_to(p, (5, W, 5))
        if noise == 0:
            return np.rint(p * FIXTURE_SCALE).astype(int)
        return rs.binomial(FIXTURE_SCALE, p)

    def rotating(gk, ahead: int, W=40, base=0.05):
        """Deterministic counts; in world w, seed (w mod 5) gets `ahead` extra counts at every claim checkpoint.
        Every seed mean and every world mean then shift by ahead/8/5 exactly; only the seed x world interaction of
        a replicate varies (sd about 0.004), so no replicate comes near a threshold."""
        y = arm(gk, base=base, W=W, noise=0).copy()
        for w in range(W):
            y[w % 5, w, 1:] += ahead
        return y

    def flipped(gk, W=64, frac=0.1):
        """Deterministic counts with +-1 count flips in a random `frac` of the (seed, world, checkpoint) cells."""
        y = arm(gk, W=W, noise=0).copy()
        m = rs.random(y.shape) < frac
        return np.clip(y + m * rs.choice((-1, 1), y.shape), 0, FIXTURE_SCALE)

    def shifted(shifts, W=32, gk=(1, 2, 2, 3)):
        """Deterministic counts, identical over worlds: y_0 = 0, y_k = gk[k] + shifts[s]. The bootstrap of a pair
        against a flat competitor then depends on the seed draws only, and P(delta* <= 0) is a multinomial
        probability: (1, 1, 3, 5, -1) gives 0.01792, (5, 5, 5, -1, -1) gives 0.01024; neither has a draw summing to 0
        (no tie)."""
        y = np.zeros((5, W, 5), int)
        y[..., 1:] = np.asarray(gk)[None, None, :] + np.asarray(shifts)[:, None, None]
        return y

    z = (0, 0, 0, 0)
    eq = (0.125, 0.25, 0.25, 0.375)
    return [
        ("floor", "no arm learns: NOT ANSWERED for every pair", 0.15,
         {"intake": {"cam": arm(z), "ppo": arm(z), "wm_dreamer": arm(z), "ppo_icm": arm(z)}}),
        ("mixed_f1", "CAM learns strongly; one competitor flat (FASTER), one equal, one stronger (SLOWER)", 0.15,
         {"intake": {"cam": arm((0.1, 0.2, 0.3, 0.35)), "ppo": arm(z), "wm_dreamer": arm((0.1, 0.2, 0.3, 0.35)),
                     "ppo_icm": arm((0.3, 0.45, 0.6, 0.65))}}),
        ("seed_rule", "one pair; CAM ahead on 3 of 5 seeds: p_two about 0.02 and CI95 lo > 0, but the 4-of-5 rule "
                      "fails: INCONCLUSIVE (FASTER without the seed rule)", 0.15,
         {"intake": {"cam": shifted((5, 5, 5, -1, -1)), "ppo": shifted((0, 0, 0, 0, 0))}}),
        ("holm_decides", "two pairs; unadjusted p_two about 0.036 with CI95 lo > 0 and 4 of 5 seeds: Holm over 2 "
                         "gives about 0.072: INCONCLUSIVE (FASTER without Holm)", 0.15,
         {"intake": {"cam": shifted((1, 1, 3, 5, -1)), "ppo": shifted((0, 0, 0, 0, 0)),
                     "ppo_icm": shifted((0, 0, 0, 0, 0))}}),
        ("equivalent", "equal curves with independent +-1 count flips in 10% of cells: NO DIFFERENT", 0.15,
         {"intake": {a: flipped(eq) for a in ("cam", "ppo", "wm_dreamer", "ppo_icm")}}),
        ("within_margin", "resolved differences of 0.025 at every checkpoint, almost no bootstrap variance: FASTER and "
                          "SLOWER within the margin", 0.15,
         {"intake": {"cam": rotating(eq, 1), "ppo": rotating(eq, 0), "wm_dreamer": rotating(eq, 2)}}),
        ("late_only", "CAM differs only at 3e6 by 0.15: the checkpoint TOST blocks NO DIFFERENT", 0.15,
         {"intake": {"cam": arm((0.2, 0.3, 0.3, 0.45)),
                     **{a: arm((0.2, 0.3, 0.3, 0.3)) for a in ("ppo", "wm_dreamer", "ppo_icm")}}}),
        ("f2_multi_type", "an F2-shaped family over two types and two competitors (Holm over 4), m* per type",
         {"thermal": 0.15, "mixing": 0.30},
         {"thermal": {"cam": arm((0.05, 0.1, 0.2, 0.3)), "ppo": arm(z), "ppo_icm": arm((0.05, 0.1, 0.2, 0.3))},
          "mixing": {"cam": arm((0.05, 0.1, 0.2, 0.2), base=0.0), "ppo": arm(z, base=0.0),
                     "ppo_icm": arm((0.05, 0.1, 0.2, 0.2), base=0.0)}}),
    ]


def make_fixtures_v2(resamples: int = B) -> dict:
    out = {"api": "crucible6.statval.p3_contrast.evaluate_family_bootstrap_v2", "api_version": API_VERSION_V2, "draft": DRAFT,
           "resamples": resamples, "suffix": "", "scale": FIXTURE_SCALE,
           "input": "y[type][arm] = y_counts / scale: [5 seeds, W worlds, 5 checkpoints (init, 1e5, 3e5, 1e6, 3e6)]",
           "percentile": "numpy.percentile default (linear interpolation)",
           "tie_rule": "the lead's ruling: AUC by math.fsum over k ascending; p_le counts q* <= c + 1e-12, p_ge counts "
                       "q* >= c - 1e-12",
           "lambda": [repr(float(v)) for v in LAMBDA],
           "lambda_rule": "the lead's ruling: the exact trapezoid on log10(n) over (1e5, 3e5, 1e6, 3e6), normalised "
                          "to 1 in double precision (trapezoid_lambda); not the printed 4-decimal values",
           "compare": "verdict, floor, learns_*, *_pass and seed counts exactly; p-values within 5 / (B + 1) "
                      "(exact agreement expected under the tie rule); estimates and CI bounds within 1e-9.",
           "cases": []}
    for name, desc, m_star, y in _fixture_cases():
        res = evaluate_family_bootstrap_v2({t: {a: np.asarray(v) / FIXTURE_SCALE for a, v in arms.items()}
                                            for t, arms in y.items()}, m_star, resamples=resamples)
        out["cases"].append({"name": name, "description": desc, "m_star": m_star,
                             "y_counts": {t: {a: np.asarray(v).tolist() for a, v in arms.items()}
                                          for t, arms in y.items()},
                             "expected": res})
    return out


def load_fixtures(path) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ the model
PROFILES = {"F0": (0, 0, 0, 0), "P1": (0, 0, 0.05, 0.10), "P2": (0.05, 0.10, 0.20, 0.20)}


def profile(name: str) -> np.ndarray:
    """F0, P1, P2, L3:d (late-only at 3e6), L2:d (from 1e6), C:d (constant); "+" adds profiles."""
    g = np.zeros(4)
    for part in name.split("+"):
        if part in PROFILES:
            g = g + np.asarray(PROFILES[part], float)
            continue
        kind, d = part.split(":")
        d = float(d)
        g = g + {"L3": np.asarray([0, 0, 0, d]), "L2": np.asarray([0, 0, d, d]), "C": np.full(4, d)}[kind]
    return g


@dataclasses.dataclass(frozen=True)
class Arm:
    profile: str = "F0"
    kappa: float = math.inf
    x_f: float = 0.0
    kappa_f: float = math.inf


@dataclasses.dataclass(frozen=True)
class CCell:
    name: str
    type: str
    cam: Arm
    competitors: tuple                        # 3 Arms (an F1 family) or 1 Arm (a pair)
    n: int = 1000
    W: int = 64
    S: int = 5
    E: int = 4
    role: str = "primary"                     # primary | late | power
    bar_on: str = ""                          # "directional" | "nd" | ""

    def spec(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self), default=str).replace("Infinity", '"inf"'))


def bank_means(b) -> tuple:
    return float(np.mean(b.o)), float(np.mean(b.r))


def competences(b, arm: Arm) -> np.ndarray:
    """x_k, k = 0..4: x_0 = x_f; x_k = x_f + g_k / (o - r), so E y_k - E y_0 = g_k exactly under uniform worlds."""
    o, r = bank_means(b)
    return np.concatenate([[arm.x_f], arm.x_f + profile(arm.profile) / (o - r)])


def truth(cell: CCell) -> dict:
    """Exact delta and delta_k of every pair (CAM minus competitor j)."""
    gc = profile(cell.cam.profile)
    out = {}
    for j, a in enumerate(cell.competitors):
        d = gc - profile(a.profile)
        out[f"x{j}"] = {"auc": float(d @ LAMBDA), "k": d.tolist()}
    return out


def feasible(b, cell: CCell) -> tuple:
    for a in (cell.cam,) + tuple(cell.competitors):
        x = competences(b, a)
        if np.any(x < 0) or np.any(x > 1):
            return False, f"profile {a.profile} needs competence {x.round(3).tolist()} outside [0, 1]"
    return True, ""


def _seed_comp(rng, x: np.ndarray, arm: Arm, S: int) -> np.ndarray:
    """[S, 5] per-seed competence: k = 0 the initial weights (independent draw), k >= 1 comonotone Beta quantiles
    at one U per seed (a good seed stays good)."""
    from scipy.stats import beta
    out = np.zeros((S, 5))
    if arm.x_f > 0 and not math.isinf(arm.kappa_f):
        out[:, 0] = rng.beta(arm.x_f * arm.kappa_f, (1 - arm.x_f) * arm.kappa_f, S)
    else:
        out[:, 0] = arm.x_f
    u = rng.random(S)
    for k in range(1, 5):
        xk = float(x[k])
        if math.isinf(arm.kappa) or xk <= 0 or xk >= 1:
            out[:, k] = xk
        else:
            out[:, k] = beta.ppf(u, xk * arm.kappa, (1 - xk) * arm.kappa)
    return out


def arm_levels(b, arm: Arm, idx: np.ndarray, S: int, E: int, rng) -> np.ndarray:
    """[S, W, 5] caused rates. Every (seed, checkpoint) evaluation draws its own E x 2 agent-episodes: competent with
    probability pi[s, k] (a uniformly drawn reference-v2 episode outcome of that world and slot), otherwise the
    agent's outcome in a uniformly drawn random-pool episode of that world. No CRN across checkpoints or arms."""
    comp = _seed_comp(rng, competences(b, arm), arm, S)
    W, Er, K = len(idx), b.O2.shape[2], b.R.shape[1]
    aa = np.arange(2)[None, None, None, :]
    y = np.zeros((S, W, 5))
    for k in range(5):
        c = rng.random((S, W, E, 2)) < comp[:, k][:, None, None, None]
        er = rng.integers(0, Er, (S, W, E, 2))
        kr = rng.integers(0, K, (S, W, E))
        o = b.O2[idx[None, :, None, None], aa, er].astype(np.float64)
        r = b.R[idx[None, :, None], kr].astype(np.float64)
        y[..., k] = np.where(c, o, r).mean((2, 3))
    return y


def experiment(b, cell: CCell, i: int) -> list:
    """One simulated Phase 3 evaluation of the cell's family; worlds shared by every arm and checkpoint."""
    from .models import rng_for
    rng = rng_for(f"crucible6/statval/p3/v1/{cell.type}/{cell.name}/{i}")
    idx = np.asarray(rng.choice(b.N, cell.W, replace=True), np.int64)
    y_cam = arm_levels(b, cell.cam, idx, cell.S, cell.E, rng)
    rows = []
    for j, a in enumerate(cell.competitors):
        y_x = arm_levels(b, a, idx, cell.S, cell.E, rng)
        st = contrast_stats(y_cam, y_x, cell.type, f"x{j}", suffix=f"/statval-p3-{cell.name}-{i}")
        st.update({"i": i, "j": j})
        rows.append(st)
    return rows


def run_cell(out: Path, b, cell: CCell, log=print) -> int:
    ok, why = feasible(b, cell)
    d = out / "contrast" / cell.type / cell.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "cell.json").write_text(json.dumps({"cell": cell.spec(), "feasible": ok, "reason": why,
                                             "bank_means": bank_means(b), "truth": truth(cell),
                                             "competence": {"cam": competences(b, cell.cam).tolist(),
                                                            "x": [competences(b, a).tolist()
                                                                  for a in cell.competitors]}}, indent=1))
    if not ok:
        log(f"[p3 {cell.type} {cell.name}] INFEASIBLE: {why}")
        return 0
    done = 0
    for ch in range(math.ceil(cell.n / CHUNK)):
        dest = d / f"chunk_{ch:03d}.npz"
        if dest.exists():
            continue
        t0, c0 = time.time(), time.process_time()
        rows = [r for i in range(ch * CHUNK, min((ch + 1) * CHUNK, cell.n)) for r in experiment(b, cell, i)]
        keys = sorted({k for r in rows for k in r})
        meta = {"cpu_s": time.process_time() - c0, "wall_s": time.time() - t0, "api_version": API_VERSION,
                "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded"),
                "affinity": sorted(os.sched_getaffinity(0))}
        tmp = dest.with_name(dest.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.asarray(json.dumps(meta)),
                                **{k: np.asarray([r[k] for r in rows], np.float64) for k in keys})
        os.replace(tmp, dest)
        done += 1
        log(f"[p3 {cell.type} {cell.name} chunk {ch}] cpu {meta['cpu_s']:.0f}s")
    return done


# ------------------------------------------------------------------------------------------------ the cells
OTHER = ("thermal", "ignition", "mixing", "catalysis")


def cells() -> list:
    inf = math.inf
    k4 = dict(kappa=4.0)
    fam = lambda a: (a, a, a)                                                # noqa: E731
    fh = Arm("P2", 4.0, 0.05, 4.0)
    out = [
        CCell("a1", "intake", Arm("P1", inf), fam(Arm("P1", inf)), bar_on="directional"),
        CCell("a2", "intake", Arm("P1", **k4), fam(Arm("P1", **k4)), bar_on="directional"),
        CCell("a3", "intake", Arm("P2", **k4), fam(Arm("P2", **k4)), bar_on="directional"),
        CCell("a4", "intake", fh, fam(fh), bar_on="directional"),
        CCell("a5", "intake", fh, fam(Arm("P2", **k4)), bar_on="directional"),
        CCell("a6", "intake", Arm("F0", **k4), fam(Arm("F0", **k4)), bar_on="directional"),
        CCell("a7", "intake", Arm("P2+C:0.05", **k4), fam(Arm("P2", **k4)), bar_on="nd"),
        CCell("a8", "intake", Arm("P2+C:0.05", inf), fam(Arm("P2", inf)), bar_on="nd"),
    ]
    for t in OTHER:
        out += [CCell("a3p", t, Arm("P2", **k4), (Arm("P2", **k4),), bar_on="directional"),
                CCell("a6p", t, Arm("F0", **k4), (Arm("F0", **k4),), bar_on="directional"),
                CCell("a7p", t, Arm("P2+C:0.05", **k4), (Arm("P2", **k4),), bar_on="nd")]
    for d in (0.05, 0.10, 0.15, 0.20):
        out.append(CCell(f"b-L3-{d:.2f}", "intake", Arm(f"L3:{d}", **k4), (Arm("F0", **k4),), role="late",
                         bar_on="nd"))
    out.append(CCell("b-L2-0.10", "intake", Arm("L2:0.1", **k4), (Arm("F0", **k4),), role="late", bar_on="nd"))
    for d in (0.05, 0.10, 0.20):
        out.append(CCell(f"b-P1L3-{d:.2f}", "intake", Arm(f"P1+L3:{d}", **k4), (Arm("P1", **k4),), role="late",
                         bar_on="nd"))
    for kap, kt in ((inf, "inf"), (4.0, "4")):
        for d in (0.10, 0.20):
            out.append(CCell(f"c-C{d:.2f}-k{kt}", "intake", Arm(f"C:{d}", kap), (Arm("F0", kap),), n=500,
                             role="power"))
            out.append(CCell(f"c-P1C{d:.2f}-k{kt}", "intake", Arm(f"P1+C:{d}", kap), (Arm("P1", kap),), n=500,
                             role="power"))
    for t in OTHER:
        for d in (0.10, 0.20):
            out.append(CCell(f"c-C{d:.2f}-k4", t, Arm(f"C:{d}", 4.0), (Arm("F0", 4.0),), n=500, role="power"))
    return out


def extension(cell: CCell) -> CCell:
    """Section 4: the single extension of an UNRESOLVED primary cell (n 3,000, independent stream via the name)."""
    return dataclasses.replace(cell, name=cell.name + "+ext", n=3000)


def dpower_cells(mtype: str) -> list:
    """(d): D3 per-claim power of round 2's A4 model at larger W and further along k (round-2 code path)."""
    from .a2_eval import cell_by_name
    base = cell_by_name(mtype, "A4_k1")
    out = []
    for W in (96, 128):
        for k in (2, 4):
            out.append(dataclasses.replace(base, name=f"A4W{W}_k{k}", W=W, k=float(k), n=600, role="power"))
    for k in (5, 6):
        out.append(dataclasses.replace(base, name=f"A4W64_k{k}", k=float(k), n=600, role="power"))
    return out


def run_dpower(out: Path, bank_dir: Path, types, v3_sha: str, cells_sel=None, log=print) -> int:
    from . import a2_eval as AE
    dproto, dsha = AE.disc_d3_v3(v3_sha)
    done = 0
    for t in types:
        b = AE.A2Bank(bank_dir / f"bank_{t}.npz")
        for cell in dpower_cells(t):
            if cells_sel and cell.name not in cells_sel:
                continue
            sol, q, qv = AE.solution(out, b, cell)
            if not sol.get("feasible"):
                log(f"[p3 dpower {t} {cell.name}] INFEASIBLE")
                continue
            for ch in range(math.ceil(cell.n / AE.CHUNK)):
                if (out / "eval" / t / cell.name / f"chunk_{ch:03d}.npz").exists():
                    continue
                t0 = time.time()
                AE.run_unit(out, b, cell, ch, sol, q, qv, dproto, dsha)
                done += 1
                log(f"[p3 dpower {t} {cell.name} chunk {ch}] x={sol['x']:.4f} ({time.time() - t0:.0f}s)")
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p3_contrast")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--cells", nargs="*", default=None, help="type/name pairs")
    r.add_argument("--ext", action="store_true", help="run the section-4 extension of the named cells")
    d = sub.add_parser("dpower")
    d.add_argument("--out", required=True)
    d.add_argument("--bank-dir", required=True)
    d.add_argument("--types", nargs="+", default=["intake", "thermal", "ignition", "mixing", "catalysis"])
    d.add_argument("--cells", nargs="*", default=None)
    d.add_argument("--v3-sha", required=True)
    fx = sub.add_parser("fixtures")
    fx.add_argument("--out", required=True)
    fx.add_argument("--v2", action="store_true", help="the superseded bootstrap fixtures (round 3)")
    rp = sub.add_parser("report")
    rp.add_argument("--out", required=True)
    rp.add_argument("--r2", default="/workspace/crucible6-runs/stat/r2")
    rp.add_argument("--evidence", default=None)
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    if a.cmd == "run":
        from .a2_eval import A2Bank
        banks = {}
        sel = [tuple(x.split("/")) for x in a.cells] if a.cells else None
        for c in cells():
            if sel is not None and (c.type, c.name) not in sel:
                continue
            if a.ext:
                c = extension(c)
            if c.type not in banks:
                banks[c.type] = A2Bank(Path(a.bank_dir) / f"bank_{c.type}.npz")
            run_cell(Path(a.out), banks[c.type], c, log)
    elif a.cmd == "dpower":
        print(run_dpower(Path(a.out), Path(a.bank_dir), tuple(a.types), a.v3_sha, a.cells, log))
    elif a.cmd == "fixtures":
        fx = make_fixtures_v2() if a.v2 else make_fixtures()
        with gzip.GzipFile(Path(a.out), "wb", mtime=0) as f:
            f.write(json.dumps(fx, sort_keys=True).encode())
        for c in fx["cases"]:
            print(c["name"], {k: v["verdict"] for k, v in c["expected"].items()})
    else:
        from .p3_report import report
        print(json.dumps(report(Path(a.out), Path(a.r2), a.evidence)["overall"]))


if __name__ == "__main__":
    main()
