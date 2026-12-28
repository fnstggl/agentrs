"""What binds? Controlled replacement on identical development worlds: give the learner something it normally lacks and see how much error disappears.

* ``evidence``     40 runs instead of 10 (is it short of data, or can it not express the law?)
* ``instruments``  noise-free measurements of the same runs
* ``visibility``   no unseen entity and no randomly shaken entity (``clean``)
* ``change``       only runs from after the change of a law, chosen with privileged knowledge
* ``specialist``   (separate training job) the same architecture trained on one family only: best representation this architecture can have for it
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch

from . import episodes as EP
from . import neural as N
from . import pool
from . import records as R
from . import worlds as W
from .neural_eval import ckpt, data

SETS = {"base": {}, "instruments": {"sigma": 0.0}, "visibility": {"clean": True}}
ALL = 40


def build(name, n=110):
    r = pool.pmap(EP.episode, [(("limits", W.TRAIN_FAMILIES[i % 11], i // 11, "limits", 0), ALL, 4, "mix", 0, dict(SETS[name])) for i in range(n)], chunk=4)
    if not all(x[0] for x in r):
        raise RuntimeError([x[1] for x in r if not x[0]][0])
    G = EP.groups([x[1][0] for x in r if x[1][0] is not None])
    pickle.dump(G, open(os.path.join(R.ART, f"ep_lim_{name}.pkl"), "wb"), protocol=5)
    return {str(k): int(len(g["n"])) for k, g in G.items()}


@torch.no_grad()
def _final(m, G, pick, bs=10):
    """Unexplained share after the runs ``pick(world)``; the queries are those of the law at the end."""
    fam, key, out = [], [], []
    for g in G.values():
        for i in range(len(g["n"])):
            b = N.batch(g, np.array([i]), pick(g["after"][i]))
            fam.append(str(g["family"][i]))
            key.append(list(g["key"][i]))
            out.append(m.loss(b)[1][0].numpy())
    return fam, key, out


def limits(tag):
    m, res = N.load(ckpt(tag)["model"]), {"tag": tag}
    for s in SETS:
        G = data("lim_" + s)
        f, k, c10 = _final(m, G, lambda a: np.arange(10))
        _, _, c40 = _final(m, G, lambda a: np.arange(ALL))
        res[s] = {"family": f, "key": k, "after_10": np.round([c[-1] for c in c10], 5).tolist(), "after_40": np.round([c[-1] for c in c40], 5).tolist()}
        if s == "base":                                                                      # same number of runs, all from after the change
            res["change"] = {"family": f, "after_10": np.round([c[-1] for c in _final(m, G, lambda a: np.flatnonzero(a == a.max())[:10])[2]], 5).tolist()}
    return res


def table(res):
    g = lambda v: float(np.log(np.asarray(v) + 0.01).mean())
    fam = np.array(res["base"]["family"])
    rows = {}
    for f in ["all"] + sorted(set(fam)):
        i = np.ones(len(fam), bool) if f == "all" else fam == f
        q = lambda s, n: round(g(np.asarray(res[s][n])[i]), 2)
        rows[f] = {"base": q("base", "after_10"), "evidence": q("base", "after_40"), "instruments": q("instruments", "after_10"), "visibility": q("visibility", "after_10"),
                   "both+evidence": q("instruments", "after_40"), "change": q("change", "after_10")}
    return rows
