"""An entity nobody measures. Inside one world the learner may posit one extra body or node, never told that such things exist in this world.

A posited entity needs only a start state (the same in every run, as for all entities that are not reset by the experimenter) and its hidden numbers; the learned form of laws (``Law``)
supplies all its effects. Search: propose start states, treat the entity as resting during the first part of every run, infer its numbers, then alternate between simulating its path against
the measured paths of the others and inferring everything again. It is kept only if runs that were left out of the fit are explained better by a margin fixed on other worlds.
"""
from __future__ import annotations

import numpy as np
import torch

from . import neural as N

MARGIN = 0.10                                                                   # smallest gain in log unexplained share of left-out runs; chosen on 60 practice worlds (3% false, 73% found)


def extend(runs, path_y, path_x):
    """Runs [1,K,...] of one world with one more entity whose imagined paths are given for P proposals: [P,K,T+1,C]. Returns runs [P,K,...] with N+1 entities."""
    P = path_y.shape[0]
    r = {k: v.expand((P,) + v.shape[1:]) for k, v in runs.items() if k in N.ARR}
    pad = lambda v, z: torch.cat([v, z.to(v.dtype)[..., None]], -1)
    out = {"y": pad(r["y"], path_y), "x": pad(r["x"], path_x), "u": pad(r["u"], torch.zeros(r["u"].shape[:-1])), "on": pad(r["on"], torch.zeros(r["on"].shape[:-1])),
           "cl": pad(r["cl"], torch.zeros(r["cl"].shape[:-1])), "pres": pad(r["pres"], torch.ones(r["pres"].shape[:-1]))}
    a = r["adj"]
    link = r["pres"]                                                            # it may act on, and feel, everything that is there
    a = torch.cat([a, link[..., None]], -1)
    out["adj"] = torch.cat([a, torch.cat([link, torch.zeros(link.shape[:-1] + (1,))], -1)[..., None, :]], -2)
    out["seen"] = pad(r["pres"] * 0 + 1, torch.zeros(r["pres"].shape[:-1]))
    return out


@torch.no_grad()
def imagine(m, c, runs, dt, start):
    """Paths of the last entity in every run, driven by the measured paths of the others. c [P,N,S,B]; start [P,C] (level, or position at rest). Returns y, x [P,K,T+1,C]."""
    P, K, T1, C, n = runs["y"].shape
    fl = {k: v.reshape((P * K,) + v.shape[2:]) for k, v in runs.items()}
    kin, h = C == 2, dt.view(-1, 1, 1, 1).repeat_interleave(P * K // len(dt), 0)
    q = max(m.cfg.get("fine", 0), 1)
    s0 = start.repeat_interleave(K, 0)
    y, x = (torch.zeros_like(s0), s0) if kin else (s0, torch.zeros_like(s0))
    co = c.repeat_interleave(K, 0)
    L, NN, S, B = co.shape
    ix = N.exists(fl)
    Y, X, s, tab = [y], [x], None, None
    for t in range(T1 - 1):
        us = {k: fl[k][:, t:t + 1] for k in ("u", "on", "cl", "adj", "pres")}
        yy = torch.cat([fl["y"][:, t, :, :-1], y[..., None]], -1)[:, None]
        xx = torch.cat([fl["x"][:, t, :, :-1], x[..., None]], -1)[:, None]
        if tab is None:
            _, _, pos, _, _ = N.relations(dict(us, y0=yy, x0=xx), ix)
            tab, rec, s = co.reshape(L * NN * S, -1)[pos], pos // S, torch.zeros(1, len(pos), C, m.slow.mem)
        for _ in range(q):
            yy, xx, s = m.advance(yy, xx, s, us, tab, rec, ix, h / q, 1.0 / q)
        y, x = yy[:, 0, :, -1], (xx[:, 0, :, -1] if kin else x)
        Y.append(y)
        X.append(x)
    f = lambda z: torch.stack(z, 1).view(P, K, T1, C)
    return f(Y), f(X)


def _judge(m, runs, dt, folds, count):
    """Mean log unexplained share of left-out runs, and the belief from all runs. ``count`` [K]: how much every run still counts for this learner."""
    q = m.statistics(runs, dt)
    P, K = runs["y"].shape[:2]
    out = []
    for f in folds:
        a, b = count.repeat(P, 1), torch.zeros(P, K)
        a[:, f] = 0
        b[:, f] = count[f]
        out.append(torch.log(m.missed(q, m.settle(q, a), b) + 1e-3))
    return torch.stack(out).mean(0), m.settle(q, count.repeat(P, 1))


def posit(m, runs, dt, rounds=4, keep=8, start=None, margin=MARGIN):
    """runs [1,K,...] trimmed to the visible entities; dt [1]. Returns a dict with the decision, the start state and the belief with one more entity. The search reads evidence at the start
    of every step (cheap), the comparison that decides reads it the way the learner does."""
    fine = m.cfg.get("fine", 0)
    try:
        return _posit(m, runs, dt, rounds, keep, start, margin, fine)
    finally:
        m.cfg["fine"] = fine


@torch.no_grad()
def _posit(m, runs, dt, rounds, keep, start, margin, fine):
    K, T1, C = runs["y"].shape[1], runs["y"].shape[2], runs["y"].shape[3]
    runs = {k: v for k, v in runs.items() if k in N.ARR}
    folds = [list(range(i, K, 3)) for i in range(min(3, K))]
    c, s, _ = m.adapt(runs, dt, [K])[K]
    plain = c * s.view(-1, 1, 1, 1)                                            # the learner's own belief without any addition
    count = getattr(m.fast, "counted", torch.ones(1, K))[0] if m.kind == "whole" else torch.ones(K)
    base, _ = _judge(m, runs, dt, folds, count)
    m.cfg["fine"] = 0
    kin, given = C == 2, start
    if given is not None:                                                      # control: no search for the start state
        start = torch.tensor(np.asarray(given), dtype=torch.float32).view(1, C)
    elif kin:
        start = torch.tensor(np.array([[a, b] for a in np.linspace(-1.1, 1.1, 5) for b in np.linspace(-1.1, 1.1, 5)]), dtype=torch.float32)
    else:
        start = torch.tensor([[0.1], [0.4], [0.7], [1.0]])
    half = 0.275 if kin else 0.15

    def rest(start):
        P = len(start)
        z = start[:, None, None].expand(P, K, T1, C)
        return (torch.zeros_like(z), z) if kin else (z, torch.zeros_like(z))

    def early(r):                                                              # while it has hardly moved
        r = dict(r)
        w = torch.ones(T1 - 1)
        w[(T1 - 1) // 3:] = 0
        r["seen"] = r["seen"] * w.view(1, 1, -1, 1)
        return r

    def settle(start, c, times=2):
        for _ in range(times):
            r = extend(runs, *imagine(m, c, extend(runs, *rest(start)), dt.expand(len(start)), start))
            e, c = _judge(m, r, dt.expand(len(start)), folds, count)
        return e, c
    e, c = _judge(m, early(extend(runs, *rest(start))), dt.expand(len(start)), folds, count)
    best = torch.argsort(e)[:keep]
    start, c = start[best], c[best]
    hist = [float(e.min())]
    for turn in range(rounds):
        e, c = settle(start, c)
        hist.append(float(e.min()))
        if turn + 1 == rounds:
            break
        i = torch.argsort(e)[:2]                                               # look around the two best
        d = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] if kin else [(0,), (1,), (-1,)]
        d = torch.tensor(d, dtype=torch.float32) * half * 0.6 ** turn
        start, c = (start[i][:, None] + d).reshape(-1, C), c[i].repeat_interleave(len(d), 0)
    m.cfg["fine"] = fine
    if fine:
        i = torch.argsort(e)[:3]
        start = start[i]
        e, c = settle(start, c[i])
    j = int(torch.argmin(e))
    gain = float(base[0] - e[j])
    return {"gain": gain, "kept": gain > margin, "start": start[j], "coef": c[j:j + 1], "plain": plain, "before": float(base[0]), "after": float(e[j]), "course": hist}


@torch.no_grad()
def foresee(m, found, q, dt, T):
    """Whole futures of planned runs q [1,Q,...] with and without the posited entity: error of the visible ones as in ``Learner.future``."""
    out = {}
    fl = {k: v[0] for k, v in q.items() if k in N.ARR}
    Q = len(fl["y"])
    for name in ("plain", "with"):
        c, z = found["plain"], fl
        if name == "with":
            C = fl["y"].shape[2]
            s = found["start"].view(1, 1, 1, C).expand(1, Q, fl["y"].shape[1], C)
            z = extend({k: v[None] for k, v in fl.items()}, *((torch.zeros_like(s), s) if C == 2 else (s, torch.zeros_like(s))))
            z = {k: v[0] for k, v in z.items()}
            c = found["coef"]
        X, Y = m.unroll(c.expand((Q,) + c.shape[1:]), {"y0": z["y"][:, 0], "x0": z["x"][:, 0], **{k: z[k] for k in ("u", "on", "cl", "adj", "pres")}}, T, dt.expand(Q))
        n = fl["y"].shape[-1]
        w = fl["pres"][:, :T, None]
        err = lambda P_, t: ((torch.stack(P_[1:], 1)[..., :n] - t[:, 1:T + 1]) ** 2 * w).sum((1, 2, 3))
        y0, x0 = fl["y"][:, :1], fl["x"][:, :1]
        e = err(Y, fl["y"]) / (((fl["y"][:, 1:T + 1] - y0) ** 2 * w).sum((1, 2, 3)) + 1e-3)
        if fl["y"].shape[2] == 2:
            free = x0 + torch.arange(1, T + 1).view(1, -1, 1, 1) * dt.view(-1, 1, 1, 1) * y0
            e = 0.5 * e + 0.5 * err(X, fl["x"]) / (((fl["x"][:, 1:T + 1] - free) ** 2 * w).sum((1, 2, 3)) + 1e-3)
        out[name] = float(torch.sqrt(e.clamp(max=20).mean()))
    return out


def study(tag, dataset, kind="kin", first=0, n=20, families=None, seed=0, parts=1, part=0):
    """Per world: decision, whole futures with and without the posited entity, and the control in which the entity starts at a random place and is fitted without a search.
    Which worlds really hold an unseen entity is looked up afterwards, for the record only."""
    from . import worlds as W
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    all_, out = N.load(ckpt(tag)["model"]), []
    r = np.random.default_rng([seed, 5])
    for g in data(dataset).values():
        if g["kind"] != kind or "train" in set(g["family"]):
            continue
        ws = [W.World(*k) for k in g["key"]]
        ok = [i for i, w in enumerate(ws) if (families is None or w.family in families)]
        hid = [i for i in ok if ws[i].N_all > ws[i].N]
        rest = [i for i in ok if ws[i].N_all == ws[i].N]
        for i in (hid[first:first + n] + rest[first:first + n])[part::parts]:
            w, b = ws[i], N.batch(g, np.array([i]))
            m = all_.speaker(b["runs"], b["dt"])
            f = posit(m, b["runs"], b["dt"])
            q = {a: v[:, int(b["after"][0, -1])] for a, v in b["q"].items()}
            T = q["u"].shape[2]
            e = foresee(m, f, q, b["dt"], T)
            away = r.uniform(-1.1, 1.1, 2) if kind == "kin" else r.uniform(0, 1.1, 1)
            c = posit(m, b["runs"], b["dt"], rounds=1, start=away)
            hidden = W.rng_of("dark", *w.key).uniform(-1.2, 1.2, (w.N_all, 2))[[j for j in range(w.N_all) if j not in w.vis]] if kind == "kin" else np.zeros((0, 2))
            out.append({"key": list(g["key"][i]), "family": w.family, "unseen": int(w.N_all > w.N), "shaken": int(w.noisy >= 0), "gain": f["gain"], "kept": bool(f["kept"]), "plain": e["plain"],
                        "with": e["with"], "misplaced": foresee(m, c, q, b["dt"], T)["with"], "found": f["start"].tolist(), "true": hidden.tolist()})
    return {"tag": tag, "dataset": dataset, "kind": kind, "margin": MARGIN, "worlds": out}


def joined(prefix):
    from . import records as R
    r = [v["result"] for v in R.load(prefix).values() if "result" in v]
    return dict(r[0], worlds=[w for x in r for w in x["worlds"]])


def claim(res, hidden=1):
    """Long error without minus with the decision to posit (positive = better), per world, clusters = laws."""
    w = [x for x in res["worlds"] if x["unseen"] == hidden]
    d = [float(np.log(x["plain"] + 0.01) - np.log((x["with"] if x["kept"] else x["plain"]) + 0.01)) for x in w]
    return {"difference": np.round(d, 5).tolist(), "cluster": [x["family"] for x in w], "dataset": res["dataset"], "kept": float(np.mean([x["kept"] for x in w])),
            "misplaced": np.round([float(np.log(x["plain"] + 0.01) - np.log(x["misplaced"] + 0.01)) for x in w], 5).tolist()}
