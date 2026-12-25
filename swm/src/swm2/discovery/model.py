"""Models that are linear in typed terms: design matrices from recorded runs, long rollouts, and the leaves each domain offers (adapter)."""
from __future__ import annotations

import numpy as np

from . import dsl

NBR_DELTA = 1e-9


def available(spec: dict) -> set:
    """Leaves that exist for a domain. Priors of the adapters, frozen before transfer:
    bodies: positions follow velocities; q1 = unit vector to the other body, s1 = distance, s2 = relative speed, q2 = relative velocity, q3 = q1 turned by 90 degrees.
    levels: q1 = difference of levels along an existing link, s1 = shifted mean level of the link, s2 = absolute difference, q2 = the sender's level.
    """
    a = {"y", "u", "gm", "gu", "c0", "s1", "s2", "q1", "q2", "ay", "au", "near"}
    if spec["kind"] == "kin":
        a |= {"yo", "x", "c1", "q3"}
    elif spec["M"] == 1:
        a |= {"ub"}
    return a


class Space:
    """Column layout of a list of features for one world. feature = {"term", "share"}; one feature = one group of columns."""

    def __init__(self, feats: list[dict], spec: dict):
        self.spec, self.feats = spec, list(feats)                              # a copy: a frozen model must not change when its learner invents a term
        av = available(spec)
        N, M = spec["N"], spec["M"]
        self.on = [dsl.leaves(f["term"]) <= av for f in feats]
        self.comp = dsl.Compiled([f["term"] if o else "y" for f, o in zip(feats, self.on)], M)
        adj = spec["adj"] > 0
        self.pi, self.pj = np.nonzero(adj)
        self.group, self.cols, p = [], [], 0
        self.t = [dsl.typ(f["term"]) for f in feats]
        for g, f in enumerate(feats):
            if not self.on[g]:
                self.cols.append([])
                continue
            per = {"one": 1, "recv": N, "src": N, "pair": len(self.pi)}[f["share"]]
            cs = []
            for _ in self.comp.roots[g]:
                cs.append((p, per))
                self.group += [g] * per
                p += per
            self.cols.append(cs)
        self.P = p
        self.group = np.array(self.group, int)

    # ---- leaves ----
    def _leaf(self, x, y, u, on, cl, adj, pres):
        """Lazy leaf values from arrays x,y [C,n,...], u [M,C,n,...], adj [n,n,...]."""
        sp, memo = self.spec, {}
        kin = sp["kind"] == "kin"
        off, sc = sp["s1"]
        C, n = y.shape[:2]

        def pair(z):
            return z[:, None, :] - z[:, :, None]                              # [C, i, j, ...] = z_j - z_i

        def f(name, m):
            k = (name, m if name in ("u", "gu", "au") else 0)
            if k in memo:
                return memo[k]
            if name == "y":
                r = y
            elif name == "x":
                r = x
            elif name == "yo":
                r = np.stack([-y[1], y[0]])
            elif name == "u":
                r = u[m]
            elif name == "ub":
                r = (on * (cl - y[0]))[None]
            elif name == "gm":
                r = np.broadcast_to((y * pres[None]).sum(1, keepdims=True) / np.maximum(pres.sum(0), 1)[None, None], y.shape)
            elif name == "gu":
                r = np.broadcast_to(u[m].sum(1, keepdims=True), y.shape)
            elif name in ("c0", "c1"):
                r = np.zeros(y.shape)
                r[int(name[1])] = 1.0
            elif name == "ay":
                r = np.sqrt((y * y).sum(0) + 1e-12)
            elif name == "au":
                r = np.sqrt((u[m] ** 2).sum(0))
            elif name == "s1":
                if kin:
                    d = pair(x)
                    memo["d"] = d
                    r = np.sqrt((d * d).sum(0) + 1e-6)
                else:
                    r = (0.5 * (y[0][None] + y[0][:, None]) + off) * sc
            elif name == "s2":
                d = pair(y)
                r = np.sqrt((d * d).sum(0) + 1e-12)
            elif name == "near":
                r = np.exp(-0.5 * (f("s1", 0) / 0.6) ** 2) * adj if kin else adj
            elif name == "q1":
                if kin:
                    s = f("s1", 0)
                    r = memo["d"] / (s + 0.05) * adj[None]
                else:
                    r = pair(y) * adj[None]
            elif name == "q2":
                r = (pair(y) if kin else np.broadcast_to(y[:, None], (C, n) + y.shape[1:])) * adj[None]
            elif name == "q3":
                q = f("q1", 0)
                r = np.stack([-q[1], q[0]])
            memo[k] = r
            return r
        return f

    def design(self, tr: dict):
        """Rows of a recorded run (B experiments): X [rows, P], target rates, weights; one row per time, component, entity."""
        sp = self.spec
        dt = sp["dt"]
        y, x = tr["y"], tr["x"]
        T = y.shape[0] - 1
        mv = lambda z: np.moveaxis(z, 0, -2)                                   # time next to the experiment axis
        y0 = mv(y[:-1])
        x0 = None if x is None else mv(x[:-1]) + 0.5 * dt * y0                 # features at the middle of the step
        lf = self._leaf(x0, y0, np.moveaxis(tr["u"], 0, -2), mv(tr["clamp_on"]), mv(tr["clamp"]), mv(tr["adj"]), mv(tr["pres"]))
        vals = self.comp.run(lf)
        C, n, B = sp["C"], sp["N"], y.shape[-1]
        X = np.zeros((self.P, C, n, T, B))
        idx = np.arange(n)
        for g, f in enumerate(self.feats):
            for root, (p, per) in zip(self.comp.roots[g], self.cols[g]):
                v = np.broadcast_to(vals[root], ((C, n) if self.t[g] == "V" else (C, n, n)) + (T, B))
                sh = f["share"]
                if self.t[g] == "V":
                    if sh == "one":
                        X[p] = v
                    else:
                        X[p + idx, :, idx] = v.transpose(1, 0, 2, 3)
                elif sh == "one":
                    X[p] = v.sum(2)
                elif sh == "recv":
                    X[p + idx, :, idx] = v.sum(2).transpose(1, 0, 2, 3)
                elif sh == "src":
                    X[p:p + n] = v.transpose(2, 0, 1, 3, 4)
                else:
                    X[p + np.arange(per), :, self.pi] = v[:, self.pi, self.pj].transpose(1, 0, 2, 3)
        r = np.moveaxis((y[1:] - y[:-1]) / dt, 0, -2)
        w = np.broadcast_to(mv(tr["pres"])[None], r.shape).copy()
        sg = tr.get("sigma")
        if sg is not None and sg.max() > 0:
            w = w / ((sg / sg.max()) ** 2 + 0.05)[None, :, None, None] * 1.05
        return X, r, w

    def gram(self, tr: dict):
        X, r, w = self.design(tr)
        X = X.reshape(self.P, -1)
        r, w = r.reshape(-1), w.reshape(-1)
        Xw = X * w
        return {"G": Xw @ X.T, "b": Xw @ r, "yy": float((w * r * r).sum()), "n": float((w > 0).sum())}

    # ---- rollouts ----
    def rollout(self, W: np.ndarray, c: dict, T: int, bound: float = 12.0):
        """W [P, B*m]: m models for each of B planned experiments (experiments vary slowest). Returns x, y [T+1, C, n, B*m]."""
        sp = self.spec
        dt, C, n = sp["dt"], sp["C"], sp["N"]
        B = c["y0"].shape[-1]
        m = W.shape[1] // B
        rep = (lambda z: np.repeat(z, m, -1)) if m > 1 else (lambda z: z)
        y = rep(c["y0"]).copy()
        x = None if c["x0"] is None else rep(c["x0"]).copy()
        u, on, cl, adj, pres = (rep(c[k]) for k in ("u", "clamp_on", "clamp", "adj", "pres"))
        Y = np.empty((T + 1,) + y.shape)
        X = None if x is None else np.empty((T + 1,) + y.shape)
        Y[0] = y
        if X is not None:
            X[0] = x
        state: dict = {}
        plan = self._plan(W)
        for t in range(T):
            xm = None if x is None else x + 0.5 * dt * y
            vals = self.comp.run(self._leaf(xm, y, u[t], on[t], cl[t], adj[t], pres[t]), state)
            rate = np.zeros(y.shape)
            for kind, root, coef in plan:
                v = vals[root]
                if kind == "V":
                    rate += v * coef
                else:
                    rate += (v * coef).sum(2)
            yn = np.clip(y + dt * rate * pres[t][None], -bound, bound)
            if x is not None:
                x = np.clip(x + 0.5 * dt * (y + yn) * pres[t][None], -30, 30)
                X[t + 1] = x
            y = yn
            Y[t + 1] = y
        return X, Y

    def _plan(self, W):
        out, n, Q = [], self.spec["N"], W.shape[1]
        for g, f in enumerate(self.feats):
            for root, (p, per) in zip(self.comp.roots[g], self.cols[g]):
                w = W[p:p + per]
                if not w.any():
                    continue
                sh = f["share"]
                if self.t[g] == "V":
                    out.append(("V", root, w[0] if sh == "one" else w[None]))
                elif sh == "one":
                    out.append(("W", root, w[0]))
                elif sh == "src":
                    out.append(("W", root, w[None, None]))
                elif sh == "recv":
                    out.append(("W", root, w[None, :, None]))
                else:
                    k = np.zeros((n, n, Q))
                    k[self.pi, self.pj] = w
                    out.append(("W", root, k[None]))
        return out
