"""Engine B: quantities on a graph moved by fluxes. Trusted; never imports the learner's term language.

Conservative flux form with Heun steps (the particle engine uses kick-drift-kick), so that what leaves a node enters its neighbours exactly.
Levels are [B, N]. Hidden stores, valves, flux inertia and a global regulator are extra states.
"""
from __future__ import annotations

import numpy as np

DT = 0.25


class Fields:
    kind = "lvl"
    C = 1
    dt = DT

    def __init__(self, family: str, p: dict):
        self.family, self.p, self.N = family, p, p["N"]
        self.has = frozenset(family.split("+"))

    def _aux0(self, y):
        B, N, f = y.shape[0], self.N, self.has
        a = {}
        if "valve" in f:
            a["open"] = np.zeros((B, N, N))
        if f & {"release", "release_twin"}:
            a["S"] = np.zeros((B, 3, N))
        if "store" in f:
            a["b"] = np.zeros((B, N))
        if "fuse" in f:
            a["burnt"] = np.zeros((B, N, N))
        if "inertia" in f:
            a["q"] = np.zeros((B, N, N))
        return a

    def _deriv(self, y, a, act_t, reg):
        """Rates of the levels and of every hidden state. K[b,i,j] symmetric, so the flux into i from j is minus the flux into j from i."""
        p, f = self.p, self.has
        A = act_t["adj"]
        K = p["K"][None] * A
        if "cut" in f and reg:
            K = p["K2"][None] * A
        d = y[:, None, :] - y[:, :, None]                                     # d[b,i,j] = y_j - y_i
        mid = 0.5 * (y[:, None, :] + y[:, :, None])
        da = {}
        if "nlperm" in f:
            K = K * (1 + p["a"] * mid ** 2) if p["form"] == 0 else K * np.exp(-p["a"] * np.abs(d))
        if "valve" in f:
            K = K * (p["shut"] + (1 - p["shut"]) * a["open"])
        if "twofield" in f:                                                   # field 2 moves easily only where field 1 is high
            n = self.N // 2
            gate = 1 / (1 + np.exp(-(mid[:, :n, :n] - p["th"]) / 0.15))
            K = K.copy()
            K[:, n:, n:] = K[:, n:, n:] * (0.15 + 1.7 * gate)
        if "fuse" in f:                                                        # a pathway that once carried too much is gone for the rest of the run
            K = K * (1 - 0.97 * a["burnt"])
        flux = K * d
        if "inertia" in f:
            da["q"] = (flux - a["q"]) / p["tau"]
            flux = a["q"] * (A > 0)
        if "budget" in f:                                                     # all fluxes share one hidden throughput
            tot = 0.5 * np.abs(flux).sum((1, 2), keepdims=True)
            flux = flux / (1 + tot / p["cap"])
        inflow = flux.sum(2)
        dy = inflow + act_t["u"] - p["leak"][None] * y
        on = act_t["clamp_on"]
        dy = dy + on * p["kb"] * (act_t["clamp"] - y)
        if "store" in f:                                                       # an invisible reservoir at every node that fills and empties
            give = p["rel"] * a["b"] - p["capt"] * y
            dy = dy + give
            da["b"] = -give
        if f & {"release", "release_twin"}:
            take = p["alpha"] * np.clip(y - p["th"], 0, None)
            S = a["S"]
            r = p["rate"]
            out = r * S[:, 2]
            da["S"] = np.stack([take - r * S[:, 0], r * S[:, 0] - r * S[:, 1], r * S[:, 1] - out], 1)
            back = take if "release_twin" in f else out[:, p["route"]]
            dy = dy - take + back
        if "budget" in f:                                                     # a regulator that sees only the total
            dy = dy + p["reg"] * (p["Y0"] - y.sum(1, keepdims=True)) / self.N
        if "twofield" in f:
            n = self.N // 2
            mix = p["mix"] * np.clip(y[:, :n], 0, None) * np.clip(y[:, n:], 0, None)   # both must be present to react
            dy = dy + np.concatenate([-mix, mix * 0.5], 1)
        return dy / p["cap_i"][None], da

    def _valves(self, a, y):
        p = self.p
        d = np.abs(y[:, None, :] - y[:, :, None])
        a["open"] = np.where(d > p["hi"], 1.0, np.where(d < p["lo"], 0.0, a["open"]))

    def _fuses(self, a, y, adj):
        d = np.abs(y[:, None, :] - y[:, :, None])
        a["burnt"] = np.maximum(a["burnt"], (self.p["K"][None] * adj * d > self.p["limit"]).astype(float))

    def run(self, act: dict, reg: int = 0, nsub: int = 10):
        """act: y0 [B,N]; u, clamp, clamp_on [B,T,N]; adj [B,T,N,N]. Returns levels [B,T+1,N]."""
        y = act["y0"].copy()
        h = DT / nsub
        a = self._aux0(y)
        out = [y.copy()]
        for t in range(act["u"].shape[1]):
            at = {k: act[k][:, t] for k in ("u", "clamp", "clamp_on", "adj")}
            for _ in range(nsub):
                if "valve" in self.has:
                    self._valves(a, y)
                if "fuse" in self.has:
                    self._fuses(a, y, at["adj"])
                k1, d1 = self._deriv(y, a, at, reg)
                a1 = {k: a[k] + h * d1[k] if k in d1 else a[k] for k in a}
                k2, d2 = self._deriv(y + h * k1, a1, at, reg)
                y = y + 0.5 * h * (k1 + k2)
                for k in d1:
                    a[k] = a[k] + 0.5 * h * (d1[k] + d2[k])
            out.append(y.copy())
        return np.stack(out, 1)


def draw_graph(N: int, rng: np.random.Generator, style: str | None = None) -> np.ndarray:
    style = style or str(rng.choice(["chain", "ring", "random", "star"]))
    A = np.zeros((N, N))
    if style in ("chain", "ring"):
        for i in range(N - 1):
            A[i, i + 1] = 1
        if style == "ring":
            A[0, N - 1] = 1
    elif style == "star":
        A[0, 1:] = 1
        A[1, 2] = 1
    else:
        for i in range(1, N):
            A[int(rng.integers(0, i)), i] = 1
        for _ in range(N // 2):
            i, j = sorted(rng.choice(N, 2, replace=False))
            A[i, j] = 1
    return np.maximum(A, A.T)


def draw_law(family: str, N: int, rng: np.random.Generator) -> dict:
    u = rng.uniform
    A = draw_graph(N, rng)
    if family == "twofield":
        n = N // 2
        B = draw_graph(n, rng)
        A = np.zeros((N, N))
        A[:n, :n] = B
        A[n:, n:] = B
    S = np.triu(np.exp(rng.normal(-0.3, 0.45, (N, N))), 1)
    S = S + S.T
    p = {"N": N, "A": A, "K": A * S, "leak": u(0.03, 0.2, N), "cap_i": u(0.7, 1.5, N), "kb": 1.5}
    f = frozenset(family.split("+"))
    if "nlperm" in f:
        p.update(form=int(rng.integers(0, 2)), a=u(0.4, 1.2))
    if "valve" in f:
        p.update(hi=u(0.7, 1.1), lo=u(0.15, 0.4), shut=u(0.02, 0.15), K=p["K"] * 1.6)
    if f & {"release", "release_twin"}:
        p.update(th=u(0.2, 0.5), alpha=u(0.6, 1.4), rate=u(1.2, 3.0), route=rng.permutation(N))
    if "cut" in f:
        K2 = p["K"].copy()
        i, j = np.argwhere(np.triu(A) > 0)[int(rng.integers(0, int(A.sum() // 2)))]
        K2[i, j] = K2[j, i] = 0.0
        i, j = np.argwhere(np.triu(A) > 0)[int(rng.integers(0, int(A.sum() // 2)))]
        K2[i, j] = K2[j, i] = K2[i, j] * 2.5
        p.update(K2=K2)
    if "inertia" in f:
        p.update(tau=u(0.6, 1.6))
    if "budget" in f:
        p.update(cap=u(0.8, 1.8), reg=u(0.8, 2.0), Y0=u(-1.5, 1.5), K=p["K"] * 1.5)
    if "twofield" in f:
        p.update(th=u(0.1, 0.6), mix=u(0.2, 0.6))
    if "store" in f:
        p.update(capt=u(0.3, 0.9), rel=u(0.15, 0.5))
    if "fuse" in f:
        p.update(limit=u(0.45, 0.8), K=p["K"] * 1.4)
    return p


FAMILIES = {
    "nlperm": {"memory": 0, "regime": 0, "types": 1}, "valve": {"memory": 1, "regime": 0, "types": 1},
    "release": {"memory": 1, "regime": 0, "types": 1}, "cut": {"memory": 0, "regime": 1, "types": 1},
    "budget": {"memory": 0, "regime": 0, "types": 1}, "inertia": {"memory": 1, "regime": 0, "types": 1},
    "twofield": {"memory": 0, "regime": 0, "types": 1}, "store": {"memory": 1, "regime": 0, "types": 0},
    "fuse": {"memory": 1, "regime": 0, "types": 1}, "valve+release": {"memory": 1, "regime": 0, "types": 1},
    "nlperm+store": {"memory": 1, "regime": 0, "types": 1},
}


def euler_reference(q, b, K, c, r, s, dt):
    """Independent scalar-loop reference: one explicit step of flux + capture + release, written from the textbook law. Used by tests only."""
    n = len(q)
    dq, db = [0.0] * n, [0.0] * n
    for i in range(n):
        for j in range(n):
            if i != j:
                fl = dt * K[i][j] * (q[i] - q[j])
                dq[i] -= fl
        cap, rel = dt * c * q[i], dt * r * b[i]
        dq[i] += rel - cap + s[i]
        db[i] += cap - rel
    return [q[i] + dq[i] for i in range(n)], [b[i] + db[i] for i in range(n)]
