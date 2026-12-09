"""Change monitors used by clr.mech (RES-E): GLR / exact change point, BOCPD run-length posterior, CUSUM, posterior
predictive monitoring (PPC). They all read per-row quantities computed by the learner from the ACTIVE mechanism
version (log predictive, standardised residual, PIT) and from a FreshTracker (fresh models since every start tau).

A monitor only raises an ALARM ("the active version may no longer explain the data"); what the alarm means (noise
change, existing version, new version, revision of the old one) is decided by the six-step protocol in
clr.mech.learner (DIRECTIVE Part 5 §15). Alarm rates under no change and alarm delays after a change are reported per
monitor by experiments/RES-E-CAL.

Definitions (per output variable, rows i = 1..n of the current uncommitted window):
  GLR (clipped):  G = max_tau sum_{i >= tau} min(c, l_new,tau(i) - l_act(i)),  tau with n - tau >= m_min.
                  l_new,tau(i) = prequential log predictive of a fresh model fitted on rows [tau, i). Without the clip
                  this is the log of a mixture likelihood ratio, a nonnegative martingale under a Bayesian-well-specified
                  null (Ville: P(sup >= tau) <= e^-tau); clipping from ABOVE keeps a supermartingale (E[min(c, L)] <=
                  E[L] = 1 in the ratio scale), so the bound still holds and no single row can contribute more than c
                  nats ("repeated evidence"). Outside the null (heavy tails, misspecification) neither bound holds;
                  that is measured, not assumed.
  BOCPD:          posterior probability that a change occurred inside the window with a constant hazard H per row:
                  w_tau ∝ H (1-H)^(n-1) exp(sum_{i<tau} l_act(i) + sum_{i>=tau} l_new,tau(i)),  w_none ∝ (1-H)^n
                  exp(sum_i l_act(i)); alarm if P(change) > p_alarm (no clipping: the textbook detector).
  CUSUM:          on the standardised residual z of the active version: two-sided mean CUSUM
                  g± = max(0, g± ± z - k) and a variance CUSUM g_v = max(0, g_v + z^2 - 1 - k_v); alarm if any > h.
  PPC:            posterior predictive check on the last m PIT values: alarm if the number outside [a/2, 1-a/2] has a
                  binomial tail probability < p_alarm.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sst
from scipy.special import logsumexp


class Cusum:
    def __init__(self, k: float = 0.5, h: float = 8.0, kv: float = 1.0, hv: float = 12.0):
        self.k, self.h, self.kv, self.hv = k, h, kv, hv
        self.reset()

    def reset(self):
        self.gp = self.gm = self.gv = 0.0

    def update(self, z) -> bool:
        alarm = False
        for zi in np.atleast_1d(z):
            zi = float(np.clip(zi, -20, 20))
            self.gp = max(0.0, self.gp + zi - self.k)
            self.gm = max(0.0, self.gm - zi - self.k)
            self.gv = max(0.0, self.gv + zi * zi - 1.0 - self.kv)
            if self.gp > self.h or self.gm > self.h or self.gv > self.hv:
                alarm = True
        return alarm


class PPC:
    def __init__(self, m: int = 24, a: float = 0.02, p_alarm: float = 1e-3):
        self.m, self.a, self.p_alarm = m, a, p_alarm
        self.buf: list = []

    def reset(self):
        self.buf = []

    def update(self, pit) -> bool:
        alarm = False
        for u in np.atleast_1d(pit):
            self.buf.append(bool(u < self.a / 2 or u > 1 - self.a / 2))
            if len(self.buf) > self.m:
                self.buf.pop(0)
            if len(self.buf) == self.m:
                k = sum(self.buf)
                if k > 0 and sst.binom.sf(k - 1, self.m, self.a) < self.p_alarm:
                    alarm = True
        return alarm


def glr_stat(cs_clip: np.ndarray, n: int, m_min: int) -> tuple[float, int]:
    """max over admissible tau of the clipped cumulative evidence; returns (value, tau) (tau = run index)."""
    if len(cs_clip) == 0:
        return -np.inf, -1
    R = len(cs_clip)
    # run r covers rows r..n-1 (runs aligned with the window); admissible if n - r >= m_min
    hi = max(0, R - m_min + 1)
    if hi <= 0:
        return -np.inf, -1
    r = int(np.argmax(cs_clip[:hi]))
    return float(cs_clip[r]), r


def bocpd_change_prob(ll_act: np.ndarray, cs_raw: np.ndarray, hazard: float) -> tuple[float, int]:
    """P(change inside the window) and its MAP start, from per-row active log predictives (n,) and unclipped run sums
    cs_raw[r] = sum_{i >= r} (l_new,r(i) - l_act(i)) (runs aligned with rows)."""
    n = len(ll_act)
    if n == 0 or len(cs_raw) == 0:
        return 0.0, -1
    tot = float(ll_act.sum())
    lw_none = n * np.log1p(-hazard) + tot
    lw = np.log(hazard) + (n - 1) * np.log1p(-hazard) + tot + cs_raw[:n]
    allw = np.concatenate([[lw_none], lw])
    lz = logsumexp(allw)
    p_change = float(1.0 - np.exp(lw_none - lz))
    return p_change, int(np.argmax(lw))
