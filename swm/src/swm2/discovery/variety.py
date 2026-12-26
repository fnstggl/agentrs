"""Does the variety of practised laws, not the number of practice worlds, decide how well worlds with unfamiliar laws are learned?

Three rotations. In each, five laws are kept for judging and never practised; from the other sixteen, nested sets of 2, 4, 8 and 16 laws are practised with the same number of worlds (240), steps and random numbers. A fifth training
gets 16 laws and 960 worlds, which shows what more worlds alone would do. The ten laws that were held out until the confirmation are spent and serve here as development laws; no claim is made from them.
"""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import confirm as CF
from . import detect as D
from . import episodes as EP
from . import records as R
from . import worlds as W

LAWS = W.TRAIN_FAMILIES + W.HELDOUT_FAMILIES
ARMS = {"laws2": (2, 240), "laws4": (4, 240), "laws8": (8, 240), "laws16": (16, 240), "laws16w960": (16, 960)}
JUDGED = 5


def kinds():
    return {f: W.World("dev5", f, 0, "variety", 0).kind for f in LAWS}


def split(rotation):
    """(judged laws, order of practice): both kinds of worlds in every set, rotations judge different laws."""
    k, r = kinds(), np.random.default_rng(20261226)
    groups = [list(r.permutation([f for f in LAWS if k[f] == q])) for q in sorted(set(k.values()))]
    share = [max(1, round(JUDGED * len(g) / len(LAWS))) for g in groups]
    share[int(np.argmax([len(g) for g in groups]))] += JUDGED - sum(share)
    judged = [str(f) for g, n in zip(groups, share) for f in g[rotation * n:(rotation + 1) * n]]
    rest = [[str(f) for f in g if f not in judged] for g in groups]
    order = [f for i in range(max(map(len, rest))) for g in rest for f in g[i:i + 1]]          # one of each kind in turn
    return judged, order


def build(first, each, name):
    r = [x for f in LAWS for i in range(first, first + each) if (x := EP.episode(("dev5", f, i, "variety", 0), 10, 4)[0]) is not None]
    pickle.dump(EP.groups(r), open(os.path.join(R.ART, f"ep_{name}.pkl"), "wb"), protocol=5)
    return {"dataset": name, "worlds": len(r)}


def arm(rotation, name, seed=0):
    from . import neural_jobs as NJ
    n, worlds = ARMS[name]
    judged, order = split(rotation)
    out = NJ.train(f"V.{name}.r{rotation}", "law", steps=1200, worlds=worlds, seed=seed, dataset="variety_practice", valid="variety_judge", families=order[:n], horizon=25, rel=0.5, logs="wide")
    return dict(out, judged=judged, practised_laws=order[:n])


def contrast(a, b, what="runs"):
    """Error with b minus error with a on the laws neither practised (positive = a better). ``runs``: first guess not counted."""
    f = {"runs": lambda r: CF.gained(r["curve"]), "score": lambda r: -CF.score(r["curve"])}[what]
    d, c = [], []
    for q in range(3):
        A, B = (R.load(f"N.train.V.{x}.r{q}")[f"N.train.V.{x}.r{q}"]["result"] for x in (a, b))
        if A["family"] != B["family"] or A["judged"] != B["judged"]:
            raise ValueError("not the same worlds")
        on = np.isin(A["family"], A["judged"])
        d += (f(A) - f(B))[on].tolist()
        c += np.array(A["family"])[on].tolist()
    return {"a": a, "b": b, "what": what, "difference": np.round(d, 5).tolist(), "cluster": c, "dataset": "variety_judge", "interval": D.boot(d, by=c)}
