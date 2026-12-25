"""Development sets for each kind of structural novelty (directive, diagnostic D). Built from the training mechanisms only; the reserved families stay untouched."""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import episodes as EP
from . import pool
from . import records as R
from . import worlds as W
from .neural_eval import data

GRAPHLESS = ("nlperm", "valve", "release", "store")
TYPES = ("new_parameters", "new_combinations", "new_graph", "more_entities", "other_units", "other_frame")


def _gen(tag, fams, n, salt="novel", size=0, opt=None):
    res = pool.pmap(EP.episode, [((tag, fams[i % len(fams)], i // len(fams), salt, size), 10, 4, "mix", 0, opt) for i in range(n)], chunk=4)
    bad = [r[1] for r in res if not r[0]]
    if bad:
        raise RuntimeError(bad[0])
    return EP.groups([r[1][0] for r in res if r[1][0] is not None])


def _units(G, a=2.5):
    """The same worlds measured in other units: positions and speeds (or levels) are a times larger; the pushes are described as before."""
    return {k: dict(g, **{p + f: g[p + f] * np.float32(a) for p in ("", "q_") for f in ("y", "x", "cl")}) for k, g in G.items()}


def _frame(G, angle=0.7):
    """The same worlds seen in a turned coordinate system (bodies), or with levels counted downwards (graphs)."""
    out = {}
    c, s = np.cos(angle), np.sin(angle)
    for k, g in G.items():
        h = dict(g)
        for p in ("", "q_"):
            if g["kind"] == "kin":
                for f in ("y", "x", "u"):
                    a = g[p + f]
                    h[p + f] = np.stack([c * a[..., 0, :] - s * a[..., 1, :], s * a[..., 0, :] + c * a[..., 1, :]], -2).astype(np.float32)
            else:
                for f in ("y", "u", "cl"):
                    h[p + f] = -g[p + f]
        out[k] = h
    return out


def build(kind, n=88):
    if kind == "new_parameters":
        G = _gen("dev2", W.TRAIN_FAMILIES, n)
    elif kind == "new_combinations":
        G = _gen("dev2", W.DEV_COMBOS, n)
    elif kind == "new_graph":
        G = _gen("dev2", GRAPHLESS, n, opt={"graph": "star"})
    elif kind == "more_entities":
        G = _gen("dev2", W.TRAIN_FAMILIES, n, size=3)
    elif kind == "other_units":
        G = _units(_gen("dev2", W.TRAIN_FAMILIES, n))
    else:
        G = _frame(_gen("dev2", W.TRAIN_FAMILIES, n))
    pickle.dump(G, open(os.path.join(R.ART, f"ep_nov_{kind}.pkl"), "wb"), protocol=5)
    return {str(k): int(len(g["n"])) for k, g in G.items()}


def novelty(tag, reference=("U_net_1_2200_200_0.pkl", "net")):
    """Raw final and mean scores of one trained learner and of the engineered learner, separately for each type of novelty. No overall number on purpose."""
    from . import learner as LL
    from . import neural as N
    from . import reference as RF
    from .neural_eval import ckpt
    m, out = N.load(ckpt(tag)["model"]), {"tag": tag, "types": {}}
    th = pickle.load(open(os.path.join(R.ART, reference[0]), "rb"))["th"]
    for t in TYPES:
        G = data("nov_" + t)
        f, c = N.curves(m, G)
        _, e = RF.curves(G, LL.seed_genome()["features"], reference[1], th)
        out["types"][t] = {"family": f.tolist(), "curve": np.round(c, 5).tolist()}
        # reference curves come in storage order, the neural ones sorted by size: match by sorting the same way
        o = np.concatenate([np.argsort(g["n"], kind="stable") + s for g, s in zip(G.values(), np.cumsum([0] + [len(g["n"]) for g in G.values()])[:-1])])
        out["types"][t]["engineered"] = np.round(e[o], 5).tolist()
    return out
