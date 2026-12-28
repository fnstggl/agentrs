"""The engineered learner (typed terms) on exactly the same stored evidence and queries as the neural learners. Same metric, same worlds."""
from __future__ import annotations

import numpy as np

from . import meta as M
from .model import Space


def spec_of(g, i):
    n = int(g["n"][i])
    kin = g["kind"] == "kin"
    adj = np.maximum(g["adj"][i].max((0, 1)), g["q_adj"][i].max((0, 1, 2)))[:n, :n].astype(float)
    return {"kind": g["kind"], "C": 2 if kin else 1, "N": n, "M": g["M"], "dt": float(g["dt"][i]), "adj": adj, "s1": (0.0, 1.0) if kin else ((2.0, 0.5) if g["M"] > 1 else (1.5, 0.5))}


def as_run(g, i, k, spec, pre=()):
    """Stored arrays -> the dict that ``Space.gram`` reads."""
    p = "q_" if pre else ""
    at = (i,) + tuple(pre) + (k,)
    n, T = spec["N"], g["u"].shape[2]
    f = lambda a: np.asarray(a, float)[..., None]
    y, x = g[p + "y"][at][..., :n], g[p + "x"][at][..., :n]
    return {"y": f(y), "x": f(x) if spec["kind"] == "kin" else None, "u": f(g[p + "u"][at][..., :n]), "clamp_on": f(g[p + "on"][at][..., :n]), "clamp": f(g[p + "cl"][at][..., :n]),
            "adj": f(g[p + "adj"][at][..., :n, :n]), "pres": f(g[p + "pres"][at][..., :n])}


def item(g, i, feats, K=None):
    """One world as second moments of the engineered terms (the input format of ``meta.replay_rule``)."""
    sp = Space(feats, spec_of(g, i))
    K = K or g["y"].shape[1]
    a = [sp.gram(as_run(g, i, k, sp.spec)) for k in range(K)]
    q = []
    for reg in (0, 1):
        z = [sp.gram(as_run(g, i, k, sp.spec, (reg,))) for k in range(g["q_y"].shape[2])]
        q.append({"G": sum(b["G"] for b in z), "b": sum(b["b"] for b in z), "yy": sum(b["yy"] for b in z)})
    s = lambda n: np.stack([z[n] for z in a])
    return {"G": M.pack(s("G")), "b": s("b").astype(np.float32), "yy": np.array([z["yy"] for z in a]), "n": np.array([z["n"] for z in a]), "group": sp.group,
            "Gq": M.pack(np.stack([z["G"] for z in q])), "bq": np.stack([z["b"] for z in q]).astype(np.float32), "yq": np.array([z["yy"] for z in q]),
            "after": g["after"][i][:K].tolist(), "family": str(g["family"][i]), "key": g["key"][i]}


def curves(G, feats, kind, theta=None, lam=4.0, forget=0.0, mask=None, idx=None):
    fam, out = [], []
    m = np.ones(len(feats), bool) if mask is None else mask
    for k, g in G.items():
        for i in (range(len(g["n"])) if idx is None else idx[k]):
            it = item(g, i, feats)
            fam.append(it["family"])
            out.append([1.0] + M.replay_rule(it, feats, m, kind, theta, None, lam, forget))
    return np.array(fam), np.array(out)
