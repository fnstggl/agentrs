"""Second way to represent laws: a relational state-space model whose edge, node and memory functions are trained across worlds.

Within a world only its linear head is fitted (by the same update rules), so it plugs into the same learner: the trained functions become
terms of the language that refer to a network by the hash of its weights.
"""
from __future__ import annotations

import numpy as np

from . import dsl
from .core import Ledger
from .learner import feature
from .meta import history, query_run, world_and_probes
from .model import Space

KE, KN, KM = 6, 2, 2
BASE = [("y", "one"), ("y", "recv"), ("u", "one"), ("u", "recv"), ("ub", "one"), ("gm", "one"), ("c0", "recv"), ("c1", "one"), ("q1", "pair"), ("q2", "one")]
RAW = Space  # leaves are read through the same adapter as every other learner


def init(seed):
    r = np.random.default_rng([seed, 11])
    return {"ea": r.normal(0, 1.2, (2, 16)), "eb": r.uniform(-2, 2, 16), "ec": r.normal(0, 0.5, (16, KE)), "ed": np.zeros(KE),
            "na": r.normal(0, 1.0, (1, 8)), "nb": r.uniform(-1, 1, 8), "nc": r.normal(0, 0.5, (8, KN)), "nd": np.zeros(KN),
            "tu": np.log(np.array([2.0, 7.0])), "tm": np.log(np.array([2.0, 7.0]))}


def raw_job(key):
    """Leaves of the runs and of the disjoint queries of one training world."""
    (h, led) = history(key, [], keep_runs=True)
    if h is None:
        return None, led
    w, j = world_and_probes(key)
    sp = Space([{"term": t, "share": s} for t, s in BASE], w.spec())
    dt = w.dt

    def leaves(tr):
        y, x = tr["y"], tr["x"]
        mv = lambda z: np.moveaxis(z, 0, -2)
        y0 = mv(y[:-1])
        x0 = None if x is None else mv(x[:-1]) + 0.5 * dt * y0
        f = sp._leaf(x0, y0, np.moveaxis(tr["u"], 0, -2), mv(tr["clamp_on"]), mv(tr["clamp"]), mv(tr["adj"]), mv(tr["pres"]))
        X, r, wt = sp.design(tr)
        g = lambda n: np.broadcast_to(f(n, 0), f(n, 0).shape).astype(np.float32)
        return {"s1": g("s1"), "s2": g("s2"), "q1": g("q1"), "ay": g("ay"), "y": y0.astype(np.float32), "u": np.moveaxis(tr["u"], 0, -2)[0].astype(np.float32),
                "X": X.astype(np.float32), "r": r.astype(np.float32), "w": wt.astype(np.float32)}
    runs = [leaves(t) for t in h["runs"][:8]]
    return {"runs": runs, "after": h["after"][:8], "q": {reg: leaves(query_run(w, j, reg)) for reg in j.reg_seen}, "group": sp.group, "family": w.family}, led


def _cols(th, L):
    """Trained columns for one set of runs: shared heads over edge functions, node functions, and leaky memories of forcing and of messages."""
    import torch
    t = lambda a: torch.tensor(a, dtype=torch.float64)
    s = torch.stack([t(L["s1"]), t(L["s2"])], -1)
    h = torch.tanh(torch.tanh(s @ th["ea"] + th["eb"]) @ th["ec"] + th["ed"])                         # [n,n,T,B,KE]
    msg = torch.einsum("ijtbk,cijtb->kcitb", h, t(L["q1"]))
    v = torch.tanh(torch.tanh(t(L["ay"])[..., None] @ th["na"] + th["nb"]) @ th["nc"] + th["nd"])
    nod = torch.einsum("itbk,citb->kcitb", v, t(L["y"]))

    def leak(z, lt):
        out = []
        for q in range(KM):
            a = 1 / (1 + torch.exp(lt[q]))
            st, o = torch.zeros_like(z[..., 0, :]), []
            for k in range(z.shape[-2]):
                st = st + a * (z[..., k, :] - st)
                o.append(st)
            out.append(torch.stack(o, -2))
        return out
    mu = torch.stack(leak(t(L["u"]), th["tu"]))
    mm = torch.stack(leak(msg[0], th["tm"]))
    return torch.cat([t(L["X"]), msg, nod, mu, mm])


def train(items, steps=250, batch=6, lr=1e-2, seed=0, lam=4.0, theta0=None):
    import torch
    torch.set_num_threads(1)
    th = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in (theta0 or init(seed)).items()}
    ps = list(th.values())
    opt = torch.optim.Adam(ps, lr=lr)
    r = np.random.default_rng([seed, 13])
    hist = []
    for s in range(steps):
        tot = 0.0
        for i in r.integers(0, len(items), batch):
            it = items[i]
            k = int(r.integers(1, len(it["runs"]) + 1))
            G, b, yy, n = 0.0, 0.0, 0.0, 0.0
            for L in it["runs"][:k]:
                X = _cols(th, L).flatten(1)
                rr, w = torch.tensor(L["r"].ravel(), dtype=torch.float64), torch.tensor(L["w"].ravel(), dtype=torch.float64)
                G, b, yy, n = G + (X * w) @ X.T, b + (X * w) @ rr, yy + (w * rr * rr).sum(), n + (w > 0).sum()
            d = torch.sqrt(torch.diagonal(G) / n + 1e-9)
            c = torch.linalg.solve(G / d[:, None] / d + float(np.exp(lam)) * torch.eye(len(d), dtype=torch.float64), b / d) / d
            q = it["q"].get(it["after"][k - 1], it["q"][0])
            X = _cols(th, q).flatten(1)
            rr, w = torch.tensor(q["r"].ravel(), dtype=torch.float64), torch.tensor(q["w"].ravel(), dtype=torch.float64)
            tot = tot + torch.log((w * (rr - c @ X) ** 2).sum() / (w * rr * rr).sum() + 0.01) / batch
        g = torch.autograd.grad(tot, ps)
        gn = float(torch.sqrt(sum((x ** 2).sum() for x in g)))
        if np.isfinite(gn):
            for p, x in zip(ps, g):
                p.grad = x * min(1.0, 1.0 / (gn + 1e-9))
            opt.step()
        hist.append(float(tot))
    return {k: v.detach().numpy().copy() for k, v in th.items()}, hist


def nets(th):
    return [{"a": th["ea"], "b": th["eb"], "c": th["ec"], "d": th["ed"]}, {"a": th["na"], "b": th["nb"], "c": th["nc"], "d": th["nd"]}]


def features(th) -> list[dict]:
    e, n = (dsl.register_net(w) for w in nets(th))
    f = [feature(t, s) for t, s in BASE]
    f += [feature(["mul", ["nn", e, k, "s1", "s2"], "q1"], "one", "L") for k in range(KE)]
    f += [feature(["mul", ["nn", n, k, "ay"], "y"], "one", "L") for k in range(KN)]
    f += [feature(["ema", "u", float(np.exp(t))], "one", "L") for t in th["tu"]]
    f += [feature(["ema", ["sum", ["mul", ["nn", e, 0, "s1", "s2"], "q1"]], float(np.exp(t))], "one", "L") for t in th["tm"]]
    return f


def genome_of(th, base: dict) -> dict:
    import copy
    L = copy.deepcopy(base)
    L["features"] = features(th)
    ids = [x["id"] for x in L["features"]]
    mem = [x["id"] for x in L["features"] if dsl.ops(x["term"]) & dsl.STATEFUL]
    ent = [x["id"] for x in L["features"] if x["share"] in ("pair", "src")]
    for h, wo in zip(L["hyps"], (mem + ent, mem, ent, [])):
        h["without"] = wo
    return L


__all__ = ["raw_job", "train", "features", "genome_of", "init", "Ledger"]
