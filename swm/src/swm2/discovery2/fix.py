"""E1. The first cycle's learner under corrected training: longer histories, a common sampler of credited prefixes, questions of the full length, identical precomputed plans for all arms.

``histories``  the same worlds and the same first ten runs as before, continued to K runs; questions keep their own length (36 or 24 steps); every rejected world is recorded with its reason
``plan``       which worlds, which runs in which order, which prefixes are credited, which questions: drawn once from names, the same for every architecture
"""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
import torch

from ..discovery import episodes as EP
from ..discovery import neural as N
from ..discovery import worlds as W
from ..discovery.core import Ledger, rng_of
from ..discovery.learner import designed
from . import rec as R

STRATA = {"one": (1, 1), "early": (2, 3), "middle": (4, 8), "late": (9, 999)}


def reasons(w, j):
    c = W.check_world(w, j)
    return [k for k, bad in (("not finite", not c["finite"]), ("step size", c["halving"] >= 0.05), ("signal too small", c["gap"] < 5), ("noise in the start decides", c["floor"] >= 0.35)) if bad]


def history(key, K=16, Q=4, T_query=None):
    """One world. The first runs equal those of ``discovery.episodes.episode`` (same streams), so longer histories contain the old ones."""
    w = W.World(*key)
    j = W.Judge(w, Q, "meta", menu=2)
    if not all(np.isfinite(t[1]).all() and np.abs(t[1]).max() < 50 for t in j.truth.values()):
        return None, {"key": list(key), "why": ["not finite (old filter)"]}
    why = reasons(w, W.Judge(w))
    r = rng_of("episode", 0, *key)
    lab = W.Lab(w, Ledger(), budget=1e9)
    pol = str(r.choice(["random", "designed"], p=[0.7, 0.3]))
    runs, after, spent, sig = [], [], [], []
    n, T = max(EP.NMAX[w.kind], w.N), w.T
    for k in range(K):
        a = lab.sample(r, 1)[0] if pol == "random" else designed(lab.spec, k, r)
        after.append(w.regime_at(lab.spent()))
        tr = lab.run(a)
        runs.append(EP._run_arrays(tr, n, T))
        spent.append(lab.spent())
        sig.append(np.concatenate([tr["sigma"], np.zeros(n - w.N)]))
    TQ = min(T_query or w.T_long, w.T_long)
    qs = {g: [EP._run_arrays(q, n, TQ) for q in EP.query_runs(w, j, g, Q)] for g in j.reg_seen}
    rec = {f: np.stack([x[f] for x in runs]) for f in runs[0]}
    regs = sorted(qs)
    for f in runs[0]:
        rec["q_" + f] = np.stack([np.stack([x[f] for x in qs[regs[min(g, len(regs) - 1)]]]) for g in (0, 1)])
    rec.update(after=np.array(after), spent=np.array(spent, np.float32), n=w.N, sigma=np.float32(w.sigma), dt=np.float32(w.dt), kind=w.kind, M=w.M, family=w.family, key=list(key), sig=np.array(sig, np.float32))
    return rec, {"key": list(key), "why": why}


def _h(a):
    return history(*a[0], **a[1])


SETS = {"known": W.TRAIN_FAMILIES, "combos": W.COMBO_FAMILIES, "laws": W.HELDOUT_FAMILIES, "simulators": W.INDEPENDENT_FAMILIES, "crucible": W.CRUCIBLE_FAMILIES}


def build(name, what, n, K, split="d2dev", salt="d2", T_query=None, nproc=4, first=0):
    """``what`` = a set of families, or "train": the practice worlds of the first cycle. Worlds that fail the registered eligibility are left out and listed."""
    from multiprocessing import get_context
    fams = W.TRAIN_FAMILIES if what == "train" else SETS[what]
    keys = [("train" if what == "train" else split, fams[i % len(fams)], first + i // len(fams), "dev" if what == "train" else salt, 0) for i in range(n)]
    if what == "train":                                                                      # the stored first-cycle worlds, by their recorded names
        old = pickle.load(open(R.art("ep_train.pkl"), "rb"))
        by = {}
        for g in old.values():
            for k in g["key"]:
                by.setdefault(k[1], []).append(tuple(k))
        keys = [by[f][i] for i in range(n // len(fams)) for f in fams]
    with get_context("fork").Pool(nproc) as p:
        res = p.map(_h, [((k,), dict(K=K, T_query=T_query)) for k in keys], chunksize=4)
    good = [a for a, b in res if a is not None and not b["why"]]
    G = {}
    for k, g in EP.groups(good).items():
        N_ = g["y"].shape[-1]
        rows = [r for r in good if (r["kind"], r["M"]) == k]
        g["sig"] = np.stack([np.pad(r["sig"], ((0, 0), (0, N_ - r["sig"].shape[1]))) for r in rows])
        G[k] = g
    pickle.dump(G, open(os.path.join(R.ART, f"h_{name}.pkl"), "wb"), protocol=5)
    return {"name": name, "worlds": {str(k): len(g["n"]) for k, g in G.items()}, "rejected": [b for _, b in res if b["why"]], "K": K, "keys": [r["key"] for r in good]}


def data(name):
    return pickle.load(open(R.art(f"h_{name}.pkl"), "rb"))


# ---- the common plan -----------------------------------------------------------------------------------------------------------------------------------
def credited(r, n, how):
    """Which prefixes of a history of n runs give credit. ``old``: what the first cycle did for the law learner. ``strata``: one prefix from each of two different strata, and the whole history."""
    if how == "old":
        return sorted({int(r.integers(2, n + 1)), n})
    s = [k for k, (a, _) in STRATA.items() if a < n]
    out = {n}
    for k in r.permutation(s)[:2]:
        a, b = STRATA[k]
        out.add(int(r.integers(a, min(b, n - 1) + 1)))
    return sorted(out)


def plan(G, steps, bs, K, how, seed, name="plan"):
    r = R.rng("plan", name, seed)
    ks = list(G)
    pr = np.array([len(G[k]["n"]) for k in ks], float)
    out = []
    for s in range(steps):
        k = ks[int(r.choice(len(ks), p=pr / pr.sum()))]
        ix = r.choice(len(G[k]["n"]), min(bs, len(G[k]["n"])), replace=False)
        n = int(r.integers(K[0], K[1] + 1)) if how == "old" else int(np.clip(round(np.exp(r.uniform(np.log(K[0] - 0.49), np.log(K[1] + 0.49)))), *K))
        order = np.arange(n) if G[k]["after"][ix].max() > 0 else r.permutation(G[k]["y"].shape[1])[:n]
        out.append((k, ix, order, credited(r, n, how), int(r.integers(2 ** 31))))
    return out


def train(tag, dataset="train16", kind="law", steps=1500, bs=12, lr=2e-3, K=(4, 8), how="old", seed=0, init=None, horizon=24, T_query=None, rel=0.5, freeze=(), units=0.0, frame=0.0, valid=("known", "laws"), cfg=None, worlds=None):
    """``T_query``: the questions are cut to this length (None: all 36 steps)."""
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    G = data(dataset)
    if worlds:
        G = {k: {a: (v[:len(v) * worlds // sum(len(q["n"]) for q in G.values())] if isinstance(v, (np.ndarray, list)) and a not in ("kind", "M") else v) for a, v in g.items()} for k, g in G.items()}
    if T_query:
        G = {k: {a: (v[:, :, :, :T_query + (a in ("q_y", "q_x"))] if a.startswith("q_") else v) for a, v in g.items()} for k, g in G.items()}
    m = N.Learner(kind, seed=seed, **(cfg or dict(B=24, mem=8, width=48, D=48, logs="wide")))
    if init:
        first = pickle.load(open(R.art(f"N_{init}.pkl"), "rb"))["model"]
        m = N.Learner(**dict(first["cfg"], kind=kind))
        N.adopt(m, first, tuple(freeze))
    P = plan(G, steps, bs, K, how, seed)
    ps = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=1e-4)
    hist, t0, seen = [], time.time(), {}
    for s, (k, ix, order, ask, sd) in enumerate(P):
        for o in opt.param_groups:
            o["lr"] = lr * (0.02 + 0.98 * min(1.0, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * s / steps)))
        r = np.random.default_rng(sd)
        bt = N.batch(G[k], ix, order, 2, r)
        if units or frame:
            bt = N.vary(bt, r, units, frame)
        l, _ = m.loss(bt, credit=ask, horizon=int(min(horizon, 4 + (horizon - 4) * 2 * (s + 1) / steps)) if horizon else 0, rng=r, rel=rel)
        opt.zero_grad()
        l.backward()
        g = float(torch.nn.utils.clip_grad_norm_(ps, 1.0))
        if np.isfinite(g):
            opt.step()
        hist.append(float(l))
        for a in ask:
            seen[a] = seen.get(a, 0) + 1
    pickle.dump({"model": N.save(m), "tag": tag}, open(os.path.join(R.ART, f"N_{tag}.pkl"), "wb"))
    h = np.array(hist)
    return {"tag": tag, "steps": steps, "credited": {str(a): seen[a] for a in sorted(seen)}, "loss": [round(float(v.mean()), 4) for v in np.array_split(h, 10)], "train_s": round(time.time() - t0), "parameters": sum(p.numel() for p in m.parameters())}


def measure(tag, sets=("known", "combos", "laws", "simulators", "crucible"), K=None, engineered=False, futures=(1, 3, 10)):
    """Error after 0..K runs and whole predicted futures (full length) on development worlds; per world, with its family."""
    torch.set_num_threads(1)
    out = {}
    if not engineered:
        m = N.load(pickle.load(open(R.art(f"N_{tag}.pkl"), "rb"))["model"])
    for s in sets:
        G = data(s)
        k = K or min(g["y"].shape[1] for g in G.values())
        if engineered:
            from ..discovery import learner as LL
            from ..discovery import reference as RF
            th = pickle.load(open(R.art("U_net_1_2200_2400_0.pkl"), "rb"))["th"] if tag == "net" else None
            f, c = RF.curves(G, LL.seed_genome()["features"], tag, th)
            out[s] = {"family": f.tolist(), "curve": np.round(c, 5).tolist()}
        else:
            f, c = N.curves(m, G, K=k, bs=8)
            out[s] = {"family": f.tolist(), "curve": np.round(c, 5).tolist()}
            if futures:
                out[s].update(futures_after=list(futures), futures=np.round(N.futures(m, G, futures, bs=10)[1], 4).tolist())
    return {"tag": tag, "sets": out}
