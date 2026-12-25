"""How evidence changes beliefs. Fixed rules (ridge, evidence maximisation) and two trained ones (recurrent strengths, local plasticity).

Everything is computed from second moments, in standardised units: each group of columns has unit RMS, the target has unit RMS. A strength ``lam`` then counts
"rows of contrary evidence" and means the same in every domain. Coefficients start at zero, so every rule makes the same prediction before the first observation.
"""
from __future__ import annotations

import numpy as np

from . import dsl

N_STAT, N_DESC = 9, 9
N_TOK = N_STAT + N_DESC
H = 20
LAM0 = 4.0                                                                      # log strength; the best single value on the first 540 training histories
INNER = 24


def descriptors(feats: list[dict]) -> np.ndarray:
    """What kind of term a group is, in words that exist in every domain."""
    D = np.zeros((len(feats), N_DESC))
    for g, f in enumerate(feats):
        o, l = dsl.ops(f["term"]), dsl.leaves(f["term"])
        D[g] = [f["share"] == "recv", f["share"] == "src", f["share"] == "pair", dsl.typ(f["term"]) == "W", bool(o & dsl.STATEFUL),
                bool(l & {"u", "ub", "gu", "au"}), bool(o & {"rbf", "inv", "sat", "sq"}) or f["term"][0] == "mul", dsl.size(f["term"]) / 10,
                f.get("origin", "E") != "E"]
    return D


# ---- shared arithmetic -------------------------------------------------------------------------------------------------------------
def scales(G, n, yy, group, ng):
    d2 = np.bincount(group, np.diag(G), ng) / np.maximum(np.bincount(group, minlength=ng), 1) / max(n, 1e-9)
    return np.sqrt(d2)[group] + 1e-9, np.sqrt(yy / max(n, 1e-9)) + 1e-9


def solve(A, b, lam):
    M = A + np.diag(lam)
    return np.linalg.solve(M, b)


def ridge(ev, group, ng, loglam, w0=None):
    """Fixed-strength ridge on pooled evidence. loglam scalar or per group. ``w0``: remembered coefficients to shrink toward."""
    d, s = scales(ev["G"], ev["n"], ev["yy"], group, ng)
    lam = np.exp(np.broadcast_to(loglam, (ng,)))[group]
    b = ev["b"] / d / s
    if w0 is not None:
        b = b + lam * w0 * d / s
    return solve(ev["G"] / d[:, None] / d, b, lam) * s / d


def evidence_max(ev, group, ng, iters=8):
    """Group strengths by maximising the marginal likelihood of this world's own data (MacKay updates). The strongest rule without training."""
    d, s = scales(ev["G"], ev["n"], ev["yy"], group, ng)
    A, b, n = ev["G"] / d[:, None] / d, ev["b"] / d / s, ev["n"]
    a = np.full(ng, 3.0)
    s2, P = 0.5, len(b)
    cnt = np.bincount(group, minlength=ng)
    w = np.zeros(P)
    for _ in range(iters):
        S = np.linalg.inv(A / s2 + np.diag(a[group]))
        w = S @ b / s2
        gam = np.clip(cnt - a * np.bincount(group, np.diag(S), ng), 1e-3, None)
        a = np.clip(gam / (np.bincount(group, w * w, ng) + 1e-6), 1e-3, 1e5)
        s2 = float(np.clip((n - 2 * b @ w + w @ A @ w) / max(n - gam.sum(), 1.0), 1e-5, 2.0))
    return w * s / d, np.log(a * s2)


# ---- learned rules (numpy inference; the training twin is meta.py) ------------------------------------------------------------------
def tokens(A, b, n, w_prev, loglam_prev, last, group, ng, preq):
    """Dimensionless evidence about each group. A, b standardised and pooled; ``last`` the newest run alone in the same units."""
    cnt = np.maximum(np.bincount(group, minlength=ng), 1)
    rms = lambda v: np.sqrt(np.bincount(group, v * v, ng) / cnt)
    w = solve(A, b, np.exp(loglam_prev)[group])
    res = b - A @ w
    r2 = np.clip(1 - (2 * b @ w - w @ A @ w) / n, 1e-4, 4.0)
    en = np.sqrt(np.clip(np.bincount(group, w * (b - res), ng) / n, 0, None))
    Gk, bk, nk = last
    q = Gk @ w_prev - bk
    same = (group[:, None] == group[None])
    quad = np.bincount(group, w_prev * ((Gk * same) @ w_prev), ng)
    drop = (-2 * np.bincount(group, w_prev * q, ng) + quad) / nk               # how much worse the newest run is predicted without the group
    P = len(b)
    T = np.stack([np.full(ng, np.log(n) / 8), rms(b) / n * 3, rms(res) / n / np.sqrt(r2) * 5, en, np.minimum(rms(w), 3), np.full(ng, np.sqrt(r2)),
                  np.full(ng, min(preq, 3.0)), np.arcsinh(10 * drop) / 3, np.full(ng, np.log(P / n + 1e-3) / 4)], 1)
    return np.clip(T, -4, 4), w


def net_step(th, tok, h, active):
    """One recurrent step shared by all groups. Returns new state, change of log strength, forgetting logit."""
    a = active[:, None].astype(float)
    if not th.get("use", 1.0):                                                 # ablation: a learned prior that ignores the evidence
        tok = np.concatenate([tok[:, :N_STAT] * 0, tok[:, N_STAT:]], 1)
    pooled = (h * a).sum(0) / max(a.sum(), 1)
    z = np.concatenate([tok, h, np.broadcast_to(pooled, h.shape)], 1) @ th["W1"] + th["b1"]
    c, g = np.tanh(z[:, :H]), 1 / (1 + np.exp(-z[:, H:]))
    h = g * h + (1 - g) * c
    pooled = (h * a).sum(0) / max(a.sum(), 1)
    o = np.concatenate([h, np.broadcast_to(pooled, h.shape)], 1) @ th["W2"] + th["b2"]
    f = float(pooled @ th["Wf"] + th["bf"])
    return h, 8 * np.tanh(o[:, 0] / 8), f


def init_net(seed: int, use: float = 1.0) -> dict:
    """Output layers start at zero: an untrained rule is exactly ridge with the fixed strength exp(LAM0)."""
    r = np.random.default_rng(seed)
    n = N_TOK + 2 * H
    return {"W1": r.normal(0, 1 / np.sqrt(n), (n, 2 * H)), "b1": np.concatenate([np.zeros(H), np.ones(H)]), "W2": np.zeros((2 * H, 1)), "b2": np.zeros(1),
            "Wf": np.zeros(H), "bf": np.array(-5.0), "use": np.array(use)}


class Rule:
    """State of one update rule for one hypothesis (mask over groups) in one world."""

    def __init__(self, kind: str, feats, group, mask, theta=None, prog=None, lam=LAM0, forget=0.0):
        self.kind, self.group_full, self.mask = kind, group, mask
        self.ng = len(feats)
        self.sel = np.flatnonzero(mask[group]) if len(group) else np.zeros(0, int)
        self.group = group[self.sel]
        self.theta, self.prog, self.lam, self.forget = theta, prog, lam, forget
        self.desc = descriptors(feats)
        self.h = np.zeros((self.ng, H))
        self.loglam = np.full(self.ng, float(lam))
        self.w = np.zeros(len(self.sel))
        self.ev = None
        self.w0 = None
        self.resid = 1.0
        self.preq = []
        self.cov = None

    def full(self, P):
        w = np.zeros(P)
        w[self.sel] = self.w
        return w

    def predict_error(self, g):
        """Share of the variance of a new run that the current coefficients leave unexplained."""
        s = self.sel
        w = self.w
        return float((g["yy"] - 2 * g["b"][s] @ w + w @ g["G"][np.ix_(s, s)] @ w) / max(g["yy"], 1e-12))

    def update(self, g):
        s, ng, grp = self.sel, self.ng, self.group
        e = self.predict_error(g)
        self.preq.append(e)
        new = {"G": g["G"][np.ix_(s, s)], "b": g["b"][s], "yy": g["yy"], "n": g["n"]}
        if not len(s):
            self.resid = 1.0
            return
        if self.kind == "plastic":
            return self._plastic(new, e)
        old = self.ev
        if self.forget and old is not None:
            old = {k: v * (1 - self.forget) for k, v in old.items()}
        ev = new if old is None else {k: old[k] + new[k] for k in new}
        if self.kind == "eb":
            self.w, self.loglam = evidence_max(ev, grp, ng)
        else:
            d, sy = scales(ev["G"], ev["n"], ev["yy"], grp, ng)
            if self.kind == "net" or self.prog is not None:
                A, b = ev["G"] / d[:, None] / d, ev["b"] / d / sy
                last = (new["G"] / d[:, None] / d, new["b"] / d / sy, max(new["n"], 1))
                tok, _ = tokens(A, b, ev["n"], self.w * d / sy, self.loglam, last, grp, ng, np.sqrt(max(e, 0)))
                tok = np.concatenate([tok, self.desc], 1)
                act = np.bincount(grp, minlength=ng) > 0
                ll = np.full(ng, float(self.lam))
                if self.kind == "net":
                    self.h, o, f = net_step(self.theta, tok, self.h, act)
                    ll = ll + o
                    fg = 1 / (1 + np.exp(-f))
                    if old is not None and fg > 0.01:
                        ev = {k: old[k] * (1 - fg) + new[k] for k in new}
                    self.last_forget = fg
                if self.prog is not None:
                    ll = ll + np.clip(scalar_eval(self.prog, tok.T), -8, 8)
                self.loglam = np.clip(ll, -6, 12)
            self.w = ridge(ev, grp, ng, self.loglam, self.w0)
        self.ev = ev
        self.resid = float(max((ev["yy"] - 2 * ev["b"] @ self.w + self.w @ ev["G"] @ self.w) / max(ev["yy"], 1e-12), 1e-6))

    def _plastic(self, new, e):
        """No evidence is stored: learned step sizes per group, a few passes over the newest run only."""
        grp, ng = self.group, self.ng
        r = 0.7 if self.ev is not None else 0.0
        d2, y2 = scales(new["G"], new["n"], new["yy"], grp, ng)
        if self.ev is not None:
            d2, y2 = np.sqrt(r * self.ev["d"] ** 2 + (1 - r) * d2 ** 2), np.sqrt(r * self.ev["y"] ** 2 + (1 - r) * y2 ** 2)
        self.ev = {"d": d2, "y": y2}
        n = max(new["n"], 1)
        A, b = new["G"] / d2[:, None] / d2 / n, new["b"] / d2 / y2 / n
        w = self.w * d2 / y2
        tok, _ = tokens(A * n, b * n, n, w, np.full(ng, 1.0), (A * n, b * n, n), grp, ng, np.sqrt(max(e, 0)))
        tok = np.concatenate([tok, self.desc], 1)
        act = np.bincount(grp, minlength=ng) > 0
        self.h, o, f = net_step(self.theta, tok, self.h, act)
        v = np.ones(len(b))
        for _ in range(8):
            v = A @ v
            v /= np.linalg.norm(v) + 1e-12
        lm = float(v @ A @ v) + 1e-9
        eta = (1.8 / (1 + np.exp(-o)) / lm)[grp]
        for _ in range(INNER):
            w = w + eta * (b - A @ w)
        self.w = w * y2 / d2
        self.resid = float(max((new["yy"] - 2 * new["b"] @ self.w + self.w @ new["G"] @ self.w) / max(new["yy"], 1e-12), 1e-6))

    def covariance(self):
        """Posterior covariance in raw units, up to the noise variance (for probe selection)."""
        if self.kind == "plastic" or self.ev is None or "G" not in self.ev:
            return None
        d, s = scales(self.ev["G"], self.ev["n"], self.ev["yy"], self.group, self.ng)
        S = np.linalg.inv(self.ev["G"] / d[:, None] / d + np.diag(np.exp(self.loglam)[self.group]))
        return S / d[:, None] / d


# ---- scalar programs: the editable part of update and selection rules ----------------------------------------------------------------
S_BIN, S_UN = ("add", "sub", "mul", "max", "min"), ("neg", "tanh", "log", "exp", "gate")


def scalar_eval(e, cols):
    """e: number, ["v", i], [op, a] or [op, a, b]. cols: [n_inputs, n]. Guarded so that every program is total."""
    if isinstance(e, (int, float)):
        return np.full(cols.shape[1], float(e))
    if e[0] == "v":
        return cols[int(e[1]) % len(cols)]
    a = scalar_eval(e[1], cols)
    if e[0] in S_UN:
        return {"neg": lambda: -a, "tanh": lambda: np.tanh(a), "log": lambda: np.log(np.abs(a) + 1e-3), "exp": lambda: np.exp(np.clip(a, -8, 8)),
                "gate": lambda: (a > 0).astype(float)}[e[0]]()
    b = scalar_eval(e[2], cols)
    r = {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "max": lambda: np.maximum(a, b), "min": lambda: np.minimum(a, b)}[e[0]]()
    return np.clip(np.nan_to_num(r), -1e3, 1e3)


def scalar_valid(e, n_in, d=0) -> bool:
    if d > 6:
        return False
    if isinstance(e, bool):
        return False
    if isinstance(e, (int, float)):
        return np.isfinite(e) and abs(e) <= 100
    if not isinstance(e, (list, tuple)) or not e:
        return False
    if e[0] == "v":
        return len(e) == 2 and isinstance(e[1], int) and 0 <= e[1] < n_in
    if e[0] in S_UN:
        return len(e) == 2 and scalar_valid(e[1], n_in, d + 1)
    return e[0] in S_BIN and len(e) == 3 and scalar_valid(e[1], n_in, d + 1) and scalar_valid(e[2], n_in, d + 1)


def scalar_random(r, n_in, d=0):
    if d >= 3 or r.random() < 0.3:
        return ["v", int(r.integers(0, n_in))] if r.random() < 0.7 else float(np.round(r.normal(0, 2), 2))
    if r.random() < 0.3:
        return [str(r.choice(S_UN)), scalar_random(r, n_in, d + 1)]
    return [str(r.choice(S_BIN)), scalar_random(r, n_in, d + 1), scalar_random(r, n_in, d + 1)]


def scalar_paths(e, p=()):
    yield p, e
    if isinstance(e, (list, tuple)) and e[0] != "v":
        for i, c in enumerate(e[1:], 1):
            yield from scalar_paths(c, p + (i,))


def scalar_mutate(e, r, n_in):
    for _ in range(20):
        ps = list(scalar_paths(e))
        p, s = ps[int(r.integers(0, len(ps)))]
        k = r.random()
        if k < 0.3 and isinstance(s, (int, float)):
            new = float(np.round(s + r.normal(0, 1), 2))
        elif k < 0.55:
            new = [str(r.choice(S_BIN)), s, scalar_random(r, n_in, 2)]
        else:
            new = scalar_random(r, n_in, 2)
        n = dsl.replace(e, p, new) if p else new
        if scalar_valid(n, n_in) and n != e:
            return n
    return e
