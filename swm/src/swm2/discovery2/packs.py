"""Evidence sets of the generic worlds for learners that are trained by gradients. One file per set; the worlds are named by (split, family, index, salt) and can be rebuilt from that."""
from __future__ import annotations

import pickle

import numpy as np

from . import labs as L
from .rec import art, rng

NMAX, MMAX, RUNS, QUEST = 8, 5, 12, 6


def episode(split, family, index, salt, runs=RUNS, quest=QUEST):
    w, j, why = L.cached(split, family, index, salt)
    if why:
        return None
    spec, r = w.spec(), rng("runs", salt, split, family, index)
    sc = spec["size"]
    acts = [L.sample_action(spec, r) for _ in range(runs)]
    T, TL = L.T_OBS, L.T_LONG
    y, U = np.zeros((runs, T + 1, NMAX), np.float32), np.zeros((runs, T, MMAX), np.float32)
    n, sg = np.zeros(runs, np.int64), np.zeros((runs, NMAX), np.float32)
    st = L.fresh_state(w)
    for k, a in enumerate(acts):
        st = dict(st, spent=0.0)
        st, ob = L.transition(w, st, a)
        n[k] = ob["T"]
        y[k, :ob["T"] + 1, :w.N], U[k, :ob["T"], :w.M], sg[k, :w.N] = ob["y"] / sc, ob["U"], ob["sigma"] / sc
        y[k, ob["T"] + 1:, :w.N] = ob["y"][-1] / sc
    q, V = np.zeros((quest, TL + 1, NMAX), np.float32), np.zeros((quest, TL, MMAX), np.float32)
    tl = w.T_long
    q[:, :tl + 1, :w.N], V[:, :tl, :w.M] = j.truth[:quest] / sc, j.U[:quest]
    size = np.ones(NMAX, np.float32)
    size[:w.N] = j.scale / sc
    return {"y": y, "U": U, "n": n, "sig": sg, "q": q, "V": V, "TL": tl, "size": size, "N": w.N, "M": w.M, "dt": w.dt, "key": w.key, "family": family}


def build(name, split, fams, per, salt="d2", first=0, runs=RUNS):
    """``per`` eligible worlds of every family, stacked. What was rejected is counted."""
    eps, bad = [], {}
    for f in fams:
        good, no = L.usable(split, f, per, salt, first, limit=12 * per + 20)
        eps += [episode(split, f, i, salt, runs) for i in good]
        if no:
            bad[f] = len(no)
    D = {k: np.stack([e[k] for e in eps]) for k in ("y", "U", "n", "sig", "q", "V", "size")}
    D.update({k: np.array([e[k] for e in eps]) for k in ("TL", "N", "M", "dt", "family")}, keys=[e["key"] for e in eps])
    pickle.dump(D, open(art(f"g_{name}.pkl"), "wb"), 4)
    return {"worlds": len(eps), "rejected": bad, "families": len(set(D["family"])), "transitions": int(D["n"].sum())}


def load(name):
    return pickle.load(open(art(f"g_{name}.pkl"), "rb"))


def standard(name):
    """The three sets every gradient learner uses."""
    if name == "train":
        return build("train", "train", L.families("train"), 60)
    if name == "fresh":                                                                    # practice families, new laws: "learned a familiar kind of world"
        return build("fresh", "train", L.families("train"), 4, first=1000)
    return build("dev", "dev", L.families("dev"), 12)


def dataset_code():
    return tuple(sorted(L.REG))
