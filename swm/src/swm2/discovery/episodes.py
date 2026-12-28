"""Raw training episodes for learners that build their own features: measured runs of a world plus disjoint, noise-free future queries.

Everything is stored as padded arrays; a learner sees exactly what ``Lab.run`` returns, the queries are used for the training loss only.
"""
from __future__ import annotations

import numpy as np

from . import worlds as W
from .core import Ledger, rng_of
from .learner import designed

NMAX = {"kin": 6, "lvl": 8}


def _run_arrays(tr, N, T):
    """One recorded run -> arrays with fixed N: y [T+1,C,N], x, u [T,M,C,N], on, cl [T,N], adj [T,N,N], pres [T,N]."""
    n = tr["y"].shape[2]
    pad = lambda a, ax: np.concatenate([a, np.zeros(a.shape[:ax] + (N - n,) + a.shape[ax + 1:], a.dtype)], ax) if n < N else a
    f = lambda a: a[..., 0]
    y = pad(f(tr["y"]), 2)[:T + 1]
    x = np.zeros_like(y) if tr["x"] is None else pad(f(tr["x"]), 2)[:T + 1]
    return {"y": y.astype(np.float32), "x": x.astype(np.float32), "u": pad(f(tr["u"]), 3)[:T].astype(np.float32), "on": pad(f(tr["clamp_on"]), 1)[:T].astype(np.float32),
            "cl": pad(f(tr["clamp"]), 1)[:T].astype(np.float32), "adj": pad(pad(f(tr["adj"]), 1), 2)[:T].astype(np.uint8), "pres": pad(f(tr["pres"]), 1)[:T].astype(np.uint8)}


def query_runs(w, j, reg, n):
    c, (x, y) = j.canon, j.truth[reg]
    out = []
    for q in range(n):
        tr = {k: (None if v is None else v[..., q:q + 1]) for k, v in c.items()}
        tr["y"], tr["x"] = y[..., q:q + 1], None if x is None else x[..., q:q + 1]
        out.append(tr)
    return out


def episode(key, K=10, Q=4, policy="mix", seed=0, opt=None):
    """Returns (record, ledger) or (None, ledger) for a world that is not usable."""
    led = Ledger()
    with led.time("world_gen"):
        w = W.World(*key, **(opt or {}))
        j = W.Judge(w, Q, "meta", menu=2)
    if not all(np.isfinite(t[1]).all() and np.abs(t[1]).max() < 50 for t in j.truth.values()):
        return None, led.dump()
    r = rng_of("episode", seed, *key)
    lab = W.Lab(w, led, budget=1e9)
    pol = policy if policy != "mix" else str(r.choice(["random", "designed"], p=[0.7, 0.3]))
    runs, after, spent = [], [], []
    N, T = max(NMAX[w.kind], w.N), w.T
    with led.time("experiment"):
        for k in range(K):
            a = lab.sample(r, 1)[0] if pol == "random" else designed(lab.spec, k, r)
            after.append(w.regime_at(lab.spent()))
            runs.append(_run_arrays(lab.run(a), N, T))
            spent.append(lab.spent())
    qs = {reg: [_run_arrays(q, N, T) for q in query_runs(w, j, reg, Q)] for reg in j.reg_seen}
    rec = {f: np.stack([x[f] for x in runs]) for f in runs[0]}
    regs = sorted(qs)
    for f in runs[0]:
        rec["q_" + f] = np.stack([np.stack([x[f] for x in qs[regs[min(g, len(regs) - 1)]]]) for g in (0, 1)])
    led.add("training_worlds")
    rec.update(after=np.array(after), spent=np.array(spent, np.float32), n=w.N, sigma=np.float32(w.sigma), dt=np.float32(w.dt), kind=w.kind, M=w.M, family=w.family, key=list(key))
    return rec, led.dump()


ARR = ("y", "x", "u", "on", "cl", "adj", "pres")


def stack(recs):
    """Group records of one shape into one set of arrays."""
    out = {f: np.stack([r[f] for r in recs]) for f in ARR + tuple("q_" + a for a in ARR) + ("after", "spent")}
    out.update(n=np.array([r["n"] for r in recs]), dt=np.array([r["dt"] for r in recs], np.float32), sigma=np.array([r["sigma"] for r in recs], np.float32),
               family=np.array([r["family"] for r in recs]), key=[r["key"] for r in recs], kind=recs[0]["kind"], M=recs[0]["M"])
    return out


def _widen(r, N):
    n = r["y"].shape[-1]
    if n == N:
        return r
    out = dict(r)
    for p in ("", "q_"):
        for f in ARR:
            a = r[p + f]
            w = [(0, 0)] * (a.ndim - 1) + [(0, N - n)]
            if f == "adj":
                w[-2] = (0, N - n)
            out[p + f] = np.pad(a, w)
    return out


def groups(recs):
    g = {}
    top = {}
    for r in recs:
        top[r["kind"]] = max(top.get(r["kind"], 0), r["y"].shape[-1])
    recs = [_widen(r, top[r["kind"]]) for r in recs]
    for r in recs:
        g.setdefault((r["kind"], r["M"]), []).append(r)
    return {k: stack(v) for k, v in g.items()}
