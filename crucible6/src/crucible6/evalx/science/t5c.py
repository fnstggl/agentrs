"""T5c: the tester's natural-mode test (ruling N19.5, D6-58; C6-SCI-3).

Natural cases cluster by layout and persist in time (a stuck cell is a case at every tick), so the case-level tests
(exact binomial calibration, case-bootstrap skill CI) reject true claims far above their nominal level (C6-SCI-3:
up to 0.71 at nominal 1%). T5c, as simulated in evidence/raw/C6-SCI-3-T5-sim-20261207 (t5follow.py), tests on
EPISODES clustered by LAYOUT:

* episode: a maximal run of consecutive t0 at one cell of one layout at which the claim has a valid natural case
  (precondition holds, the state is not author-seen under the hash filter, no agent nearby); each episode counts once,
  with the outcome of its first case;
* INCONCLUSIVE if episodes E < E_MIN (16) or G_eff < G_MIN (3), G_eff = (sum e_j)^2 / sum e_j^2 over the per-layout
  episode counts e_j;
* INCONCLUSIVE if the heterogeneity diagnostic tau_hat > TAU_MAX (0.35): the DerSimonian-Laird between-layout SD of
  the logit episode rates (continuity 0.5);
* calibration: |q - p| / SE > t_{G_eff - 1}(1 - ALPHA / 2), ALPHA = 0.002, q = k / E, SE = the CR2-type
  layout-cluster SE (each layout's residual scaled by 1 / sqrt(1 - e_j / E)) floored at the binomial SE on episodes;
* skill: per-episode log-score differences against the base rate b, the same CR2-type SE floored at the case-level
  SE, the one-sided 95% t(G_eff - 1) bound; informative if it is > 0.

The parameters are frozen as simulated. Power is near zero at 12-24 layouts against overstated probabilities
(simulation: f-type power 0-0.04 in natural-bank-like cells), so the absence of OVERCONFIDENT is not evidence of
calibration (SCOPE); b_false-type power is 0.75-0.79 there (abstention).
"""
from __future__ import annotations

import math

import numpy as np

from ... import law
from .claim import Claim, eval_obs, eval_pre, obs_tree, pre_tree
from .scoring import clip_p
from .sources import WorldBank, local_hash

ALPHA = 0.002
E_MIN = 16
G_MIN = 3.0
TAU_MAX = 0.35
SKILL_LEVEL = 0.975
STATUS = "T5c (N19.5)"
SCOPE = "power near zero at 12-24 layouts; absence of OVERCONFIDENT is not evidence of calibration"
INCONCLUSIVE = "INCONCLUSIVE"
REASON_EPISODES = "EPISODES"            # fewer than E_MIN episodes
REASON_LAYOUTS = "LAYOUTS"              # G_eff < G_MIN
REASON_HETEROGENEITY = "HETEROGENEITY"  # tau_hat > TAU_MAX


def _t_ppf(q: float, df: float) -> float:
    from scipy.stats import t as tdist
    return float(tdist.ppf(q, df))


def _t_sf(x: float, df: float) -> float:
    from scipy.stats import t as tdist
    return float(tdist.sf(x, df))


def episodes(bank: WorldBank, c: Claim, author_hashes: set = frozenset()) -> dict:
    """Exhaustive episode counts of claim c on every layout of ``bank``: {"e": [episodes per layout], "k": [episodes
    whose first case is a hit], "cases": [valid cases per layout]}. A valid case is one ``sources.bank_cases`` would
    accept: pre holds at t0, the 3x3 state is not in ``author_hashes``, no alive agent within rho in (t0, t0 + h]."""
    K = bank.K()
    nb = law.lang.n_base(K)
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    e, k, n = [], [], []
    for w, f in enumerate(bank.fields):
        Tn = f.shape[0] - c.h
        if Tn <= 0:
            e.append(0), k.append(0), n.append(0)
            continue
        a0 = np.moveaxis(f[:Tn], 1, 0)
        valid = np.asarray(eval_pre(pt, a0), bool).copy()
        if author_hashes and valid.any():
            for t, y, x in np.argwhere(valid):
                if local_hash(f[t], int(y), int(x), nb) in author_hashes:
                    valid[t, y, x] = False
        alive, pos = bank.positions[w]
        if np.asarray(alive).any() and valid.any():
            rho = int(c.rho)
            for t, y, x in np.argwhere(valid):
                for tt in range(int(t) + 1, int(t) + c.h + 1):
                    a = np.flatnonzero(np.asarray(alive[tt]) == 1)
                    if len(a) and np.any(np.maximum(np.abs(pos[tt, a, 0] - y), np.abs(pos[tt, a, 1] - x)) <= rho):
                        valid[t, y, x] = False
                        break
        o = eval_obs(ot, np.moveaxis(f[c.h:c.h + Tn], 1, 0), a0)
        hit = (o >= c.lo) & (o <= c.hi)
        start = valid.copy()
        start[1:] &= ~valid[:-1]                             # a run starts where the previous tick was not valid
        e.append(int(start.sum()))
        k.append(int((start & hit).sum()))
        n.append(int(valid.sum()))
    return {"e": e, "k": k, "cases": n}


def t5c(e, k, p: float, b: float) -> dict:
    """The T5c decision on per-layout episode counts e and first-case hits k, claimed probability p and base rate b
    (both in (0, 1)). Returns {"status": "OK" | "INCONCLUSIVE", "reason", "episodes", "g_eff", "tau_hat", ...}."""
    e_all = np.asarray(e, np.float64)
    k_all = np.asarray(k, np.float64)
    keep = e_all > 0
    e_, k_ = e_all[keep], k_all[keep]
    E = float(e_.sum())
    out = {"test": STATUS, "episodes": int(E), "layouts_with_episodes": int(keep.sum()),
           "g_eff": float(E ** 2 / np.sum(e_ ** 2)) if E > 0 else 0.0, "tau_hat": None, "alpha": ALPHA}
    if E < E_MIN:
        return dict(out, status=INCONCLUSIVE, reason=REASON_EPISODES)
    if out["g_eff"] < G_MIN:
        return dict(out, status=INCONCLUSIVE, reason=REASON_LAYOUTS)
    y = np.log((k_ + 0.5) / (e_ - k_ + 0.5))
    w = 1.0 / (1.0 / (k_ + 0.5) + 1.0 / (e_ - k_ + 0.5))
    yb = float(np.sum(w * y) / w.sum())
    Q = float(np.sum(w * (y - yb) ** 2))
    G = len(e_)
    tau2 = max(0.0, (Q - (G - 1)) / max(1e-12, float(w.sum() - np.sum(w ** 2) / w.sum())))
    out["tau_hat"] = float(math.sqrt(tau2))
    if out["tau_hat"] > TAU_MAX:
        return dict(out, status=INCONCLUSIVE, reason=REASON_HETEROGENEITY)
    df = max(1.0, out["g_eff"] - 1.0)
    q = float(k_.sum() / E)
    adj = 1.0 / np.maximum(1e-9, 1.0 - e_ / E)
    V = float(np.sum((k_ - q * e_) ** 2 * adj) / E ** 2)
    se = max(math.sqrt(V), math.sqrt(p * (1.0 - p) / E))
    z = abs(q - p) / se
    crit = _t_ppf(1.0 - ALPHA / 2.0, df)
    pc, bc = clip_p(p), clip_p(b)
    up, dn = math.log2(pc / bc), math.log2((1.0 - pc) / (1.0 - bc))
    Dj = k_ * up + (e_ - k_) * dn
    dbar = float(Dj.sum() / E)
    Vd = float(np.sum((Dj - dbar * e_) ** 2 * adj) / E ** 2)
    sd_case = math.sqrt(max(1e-12, q * (1.0 - q)) * (up - dn) ** 2 / E)
    sed = max(math.sqrt(Vd), sd_case)
    lo = dbar - _t_ppf(SKILL_LEVEL, df) * sed
    return dict(out, status="OK", reason=None, q=q, p=p, se=se, z=z, df=df, critical=crit,
                calibration_rejects=bool(z > crit), hits_below_p=bool(q < p), skill=dbar, skill_se=sed,
                skill_lo=lo, informative=bool(lo > 0), skill_p=_t_sf(dbar / sed, df) if sed > 0 else 0.0)


__all__ = ["ALPHA", "E_MIN", "G_MIN", "TAU_MAX", "STATUS", "SCOPE", "INCONCLUSIVE", "REASON_EPISODES",
           "REASON_LAYOUTS", "REASON_HETEROGENEITY", "episodes", "t5c"]
