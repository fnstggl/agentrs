"""A shared start that is trained to become good at a new kind of world after little practice.

Finding F20: better preparation (more worlds, more laws) no longer helps with an unfamiliar law, a few worlds of that law do. So the thing to improve is how much those few worlds teach. Here the start itself is
trained for it: again and again a copy practises a few steps on a few worlds of one law, as it will have to with a new law, and the start moves towards where the copy ended (first-order meta-learning).
The equal-compute control goes on with ordinary mixed practice on the same worlds for the same number of steps. Judged on laws neither has practised (``variety.split``).
"""
from __future__ import annotations

import copy
import os
import pickle

import numpy as np
import torch

from . import confirm as CF
from . import detect as D
from . import library as LB
from . import neural as N
from . import records as R
from . import variety as V

STEPS, INNER, FEW, PRACTICE = 1800, 30, 8, 200


def _worlds(G, law, ix):
    """The stored worlds number ``ix`` of one law."""
    out = {}
    for k, g in G.items():
        w = np.flatnonzero(g["family"] == law)
        if len(w):
            out[k] = {a: (v[w[ix]] if isinstance(v, np.ndarray) else ([v[i] for i in w[ix]] if isinstance(v, list) and len(v) == len(g["n"]) else v)) for a, v in g.items()}
    return out


def start(rotation):
    return f"V.laws16w960.r{rotation}"


def prepare(rotation, how, seed=0, steps=STEPS):
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    G, V_ = data("variety_practice"), data("variety_judge")
    judged, laws = V.split(rotation)
    each = 960 // len(laws)
    rec = ckpt(start(rotation))["model"]
    m = N.load(rec)
    m.train()
    r = np.random.default_rng([seed, 77, rotation])
    moved = []
    if how == "mixed":
        P = {k: LB._some({k: g}, lambda g: np.isin(g["family"], laws)).get(k) for k, g in G.items()}
        P = {k: g for k, g in P.items() if g is not None}
        ix = {k: np.concatenate([np.flatnonzero(g["family"] == f)[:each] for f in laws if (g["family"] == f).any()]) for k, g in P.items()}
        N.train(m, P, steps, lr=1.5e-3, seed=seed + 5, warmup=30, horizon=25, rel=0.5, worlds=ix)
    else:
        rounds, order = steps // INNER, []
        for t in range(rounds):
            if not order:
                order = list(r.permutation(laws))
            q = copy.deepcopy(m)
            N.train(q, _worlds(G, order.pop(), r.choice(each, FEW, replace=False)), INNER, lr=1.5e-3, seed=int(r.integers(1 << 30)), warmup=5, horizon=25, rel=0.5)
            e = 0.5 * (1 - t / rounds) + 0.05
            with torch.no_grad():
                d = 0.0
                for a, b in zip(m.parameters(), q.parameters()):
                    d += float(((b - a) ** 2).sum())
                    a += e * (b - a)
            moved.append(round(d ** 0.5, 4))
    tag = f"Q.{how}.r{rotation}"
    pickle.dump({"model": N.save(m), "tag": tag}, open(os.path.join(R.ART, f"N_{tag}.pkl"), "wb"))
    return {"tag": tag, "how": how, "rotation": rotation, "steps": steps, "judged": judged, "copy_moved": moved, "all": LB._measure(m, V_, True)}


def adapt(tag, rotation, n=FEW, steps=PRACTICE, seed=0):
    """Practise ``n`` worlds of every judged law from this start; the same worlds and random numbers for every start."""
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    G, T, out = data("variety_practice"), data("variety_judge"), {}
    for law in V.split(rotation)[0]:
        m = N.load(ckpt(tag)["model"])
        J = LB._some(T, lambda g: g["family"] == law)
        b = LB._measure(m, J, True)
        m.train()
        N.train(m, _worlds(G, law, np.arange(n)), steps, lr=1.5e-3, seed=seed, warmup=30, horizon=25, rel=0.5)
        out[law] = {"before": b, "after": LB._measure(m, J, True)}
    return {"tag": tag, "rotation": rotation, "n": n, "steps": steps, "laws": out}


def contrast(a, b, when="after", what="score"):
    """Positive = start ``a`` leads to the smaller error on the unfamiliar law."""
    f = {"score": lambda r: -CF.score(r["curve"]), "runs": lambda r: CF.gained(r["curve"]), "long": lambda r: -np.log(np.asarray(r["futures"]) + 0.01).mean(1)}[what]
    d, c = [], []
    for q in range(3):
        A, B = (R.load(f"Q.adapt.{x}.r{q}")[f"Q.adapt.{x}.r{q}"]["result"]["laws"] for x in (a, b))
        for law in A:
            d += (f(A[law][when]) - f(B[law][when])).tolist()
            c += [law] * len(A[law][when]["family"])
    return {"a": a, "b": b, "when": when, "what": what, "difference": np.round(d, 5).tolist(), "cluster": c, "dataset": "variety_judge", "interval": D.boot(d, by=c)}
