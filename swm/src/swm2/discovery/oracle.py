"""How well could anyone predict? A privileged fit: the true form of the law and the number and places of unseen entities are given, only the constants have to be found, from the same noisy runs.

Gauss-Newton on whole trajectories, with the spread of every constant among worlds of this law as prior. The search starts at the true constants (so a failure to search does not count
against it), but whatever the runs do not determine is pulled to the average of the population: without that, constants nobody tested would stay at the truth and the bound would be too
optimistic (first version, corrected 2026-12-26). What it still gets wrong is the price of ten noisy runs; the distance between a learner and this fit is the price of not knowing the form of
the law. Never part of a learner."""
from __future__ import annotations

import numpy as np

from . import worlds as W


def pack(p):
    """Every constant that is not zero, as places in the dictionary; symmetric matrices stay symmetric."""
    out = []
    for k, v in p.items():
        if k in ("N", "A", "lag", "spot") or isinstance(v, (int, np.integer, str, bool)) or v is None:
            continue
        a = np.asarray(v)
        if a.dtype.kind != "f":
            continue
        if a.ndim == 0:
            out.append((k, None))
        else:
            sym = a.ndim == 2 and np.allclose(a, a.T)
            out += [(k, i) for i in zip(*np.nonzero(a)) if not (sym and i[0] > i[1])]
    return out


def put(p, places, values):
    q = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    for (k, i), v in zip(places, values):
        if i is None:
            q[k] = float(v)
        else:
            sym = q[k].ndim == 2 and np.allclose(p[k], p[k].T)
            q[k][i] = v
            if sym:
                q[k][i[::-1]] = v
    return q


def simulate(w, p, a, reg):
    """a: x0, y0 [B,C,n]; u [B,T,M,C,n]; on, cl, pres [B,T,n]; adj [B,T,n,n] of visible entities. Returns x, y [B,T+1,C,n]."""
    B, T = a["u"].shape[:2]
    N, v = w.N_all, w.vis
    hid = W.rng_of("dark", *w.key)
    old, w.sim.p = w.sim.p, p
    try:
        if w.kind == "kin":
            x0, v0 = np.tile(hid.uniform(-1.2, 1.2, (N, 2)), (B, 1, 1)), np.zeros((B, N, 2))
            x0[:, v], v0[:, v] = a["x0"].transpose(0, 2, 1), a["y0"].transpose(0, 2, 1)
            u, pres = np.zeros((B, T, N, 2)), np.ones((B, T, N))
            u[:, :, v], pres[:, :, v] = w.umax * a["u"].sum(2).transpose(0, 1, 3, 2), a["pres"]
            X, V = w.sim.run({"x0": x0, "v0": v0, "u": u, "pres": pres}, reg, 10)
            return X[:, :, v].transpose(0, 1, 3, 2), V[:, :, v].transpose(0, 1, 3, 2)
        y0 = np.tile(hid.uniform(0, 1.0, N), (B, 1))
        y0[:, v] = a["y0"][:, 0]
        u, on, cl = (np.zeros((B, T, N)) for _ in range(3))
        u[:, :, v], on[:, :, v], cl[:, :, v] = w.umax * a["u"].sum(2)[:, :, 0], a["on"], a["cl"]
        adj = np.repeat(w._adj_all()[None, None], B, 0).repeat(T, 1)
        cut = (w.public_adj()[None, None] > 0) & (a["adj"] == 0)
        ix = np.ix_(range(B), range(T), v, v)
        adj[ix] = np.where(cut, 0, adj[ix])
        Y = w.sim.run({"y0": y0, "u": u, "clamp": cl, "clamp_on": on, "adj": adj}, reg, 10)
        return None, Y[:, :, v][:, :, None]
    finally:
        w.sim.p = old


def arrays(g, i, pre="", pick=None):
    n = int(g["n"][i])
    a = {k: np.asarray(g[pre + k][i], float) for k in ("y", "x", "u", "on", "cl", "adj", "pres")}
    a = {k: (v if pick is None else v[pick]) for k, v in a.items()}
    a = {k: (v[..., :n, :n] if k == "adj" else v[..., :n]) for k, v in a.items()}
    return dict(a, y0=a["y"][:, 0], x0=a["x"][:, 0])


def missed(w, p, q, reg):
    """Error of whole futures as in ``Learner.future``: relative to a world in which nothing acts."""
    X, Y = simulate(w, p, q, reg)
    m = q["pres"][:, :, None]
    y0, x0 = q["y"][:, :1], q["x"][:, :1]
    e = (((Y - q["y"])[:, 1:] ** 2 * m).sum((1, 2, 3))) / (((q["y"][:, 1:] - y0) ** 2 * m).sum((1, 2, 3)) + 1e-3)
    if w.kind == "kin":
        free = x0 + np.arange(1, m.shape[1] + 1).reshape(1, -1, 1, 1) * w.dt * y0
        e = 0.5 * e + 0.5 * ((X - q["x"])[:, 1:] ** 2 * m).sum((1, 2, 3)) / (((q["x"][:, 1:] - free) ** 2 * m).sum((1, 2, 3)) + 1e-3)
    return float(np.sqrt(np.clip(e, 0, 20).mean()))


_POP: dict = {}


def population(w, n=80):
    """Mean and spread of every constant among worlds of the same law (entries of an array are exchangeable)."""
    key = (w.family, w.engine)
    if key not in _POP:
        out = {}
        for i in range(n):
            q = W.World("oracle", w.family, i, "population").sim.p
            for k, i_ in pack(q):
                out.setdefault(k, []).append(q[k] if i_ is None else q[k][i_])
        _POP[key] = {k: (float(np.mean(v)), float(np.std(v)) + 1e-3) for k, v in out.items()}
    return _POP[key]


def fit(w, a, reg, steps=4, prior=True):
    """Most probable constants given these runs. Errors are measured in units of the instrument's noise."""
    p, pl = w.sim.p, pack(w.sim.p)
    th = np.array([p[k] if i is None else p[k][i] for k, i in pl], float)
    pop = population(w)
    mu, sd = (np.array([pop.get(k, (float(p[k] if i is None else p[k][i]), 0.5))[c] for k, i in pl]) for c in (0, 1))
    if not prior:
        mu, sd = th.copy(), np.full(len(th), 0.5) * np.maximum(np.abs(th), 0.2)
    s = max(w.sigma, 1e-3)

    def rest(t):
        X, Y = simulate(w, put(p, pl, t), a, reg)
        r = [(Y - a["y"])[:, 1:]] + ([(X - a["x"])[:, 1:]] if X is not None else [])
        r = [(z * a["pres"][:, :, None]).ravel() for z in r]
        z = np.concatenate(r) / s
        return np.concatenate([np.clip(np.nan_to_num(z, nan=50.0), -50, 50), (t - mu) / sd])
    e = rest(th)
    for _ in range(steps):
        h = 1e-3 * np.maximum(np.abs(th), 0.1)
        J = np.stack([(rest(th + h[j] * (np.arange(len(th)) == j)) - e) / h[j] for j in range(len(th))], 1)
        d = np.linalg.solve(J.T @ J + 1e-6 * np.eye(len(th)), J.T @ e)
        for f in (1.0, 0.3, 0.1):
            z = rest(th - f * d)
            if z @ z < e @ e:
                th, e = th - f * d, z
                break
        else:
            break
    return put(p, pl, th), len(pl)


def floor(dataset="dev", limit=None):
    """Per stored world: long error of the true constants (must be about 0), of the fitted ones, and what kind of world it is. Shaken worlds are left out of the fit (their runs cannot be replayed)."""
    from .neural_eval import data
    out = []
    for g in data(dataset).values():
        for i in range(len(g["n"])):
            w = W.World(*g["key"][i])
            reg = int(g["after"][i][-1])
            q = arrays({k: (v[:, reg] if k.startswith("q_") else v) for k, v in g.items()}, i, "q_")
            now = np.flatnonzero(g["after"][i] == reg)
            r = {"key": list(g["key"][i]), "family": w.family, "unseen": int(w.N_all > w.N), "shaken": int(w.noisy >= 0), "sigma": w.sigma, "exact": missed(w, w.sim.p, q, reg), "runs": len(now)}
            if w.noisy < 0:
                p, k = fit(w, arrays(g, i, "", now), reg)
                r.update(fitted=missed(w, p, q, reg), untested=missed(w, fit(w, arrays(g, i, '', now[:0]), reg)[0], q, reg) if len(now) else None, constants=k)
            out.append(r)
            if limit and len(out) >= limit:
                return {"dataset": dataset, "worlds": out}
    return {"dataset": dataset, "worlds": out}
