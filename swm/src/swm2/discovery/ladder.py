"""Behavioural tests for the lower levels of the competence ladder, applied to a trained learner given by its checkpoint tag.

Thresholds were written on 2026-12-25 before any trained neural learner was measured with them. ``value`` is the explained share of future, noise-free interventions
(1 = perfect, 0 = no knowledge, negative = worse than none) unless stated otherwise. Worlds come from the split ``ladder``, which is used for nothing else.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch

from . import episodes as EP
from . import learner as LL
from . import neural as N
from . import pool
from . import records as R
from . import reference as RF
from . import worlds as W
from .neural_eval import ckpt

NEEDED = {0: 0.90, 1: 0.90, 2: 0.90, 3: 0.75}
HIDDEN = ("trail", "store", "valve", "release")                                              # laws with internal state that no instrument shows
ENG = "U_net_1_2200_2400_0.pkl"                                                              # the engineered learner in its best trained form


def make(fams, n, salt="ladder", opt=None, K=10, size=0):
    r = pool.pmap(EP.episode, [(("ladder", fams[i % len(fams)], i // len(fams), salt, size), K, 4, "mix", 0, opt) for i in range(n)], chunk=4)
    if not all(x[0] for x in r):
        raise RuntimeError([x[1] for x in r if not x[0]][0])
    return EP.groups([x[1][0] for x in r if x[1][0] is not None])


def explained(c):
    """Mean explained share per number of runs; a single failed world counts at most as -1."""
    return np.clip(1 - np.asarray(c), -1, 1)


def engineered(G, kind="net"):
    th = pickle.load(open(os.path.join(R.ART, ENG), "rb"))["th"] if kind == "net" else None
    f, c = RF.curves(G, LL.seed_genome()["features"], kind, th)
    return f, explained(c)


def _curve(m, G, **kw):
    f, c = N.curves(m, G, **kw)
    return f, explained(c)


def _per_family(f, e):
    return {str(k): round(float(e[f == k][:, -1].mean()), 3) for k in np.unique(f)}


def _pack(need, value, pos, neg, base, curve, adv, adv_need, diag, extra=None):
    return dict({"behaviour": {"value": float(value), "needed": need}, "positive_control": {"value": float(pos)}, "negative_control": {"value": float(neg)}, "fixed_baseline": {"value": float(base)},
                 "learning_from_experience": {"explained_after_runs": np.round(curve, 3).tolist()}, "adversarial": {"value": float(adv), "needed": adv_need, "passed": bool(adv >= adv_need)},
                 "diagnostics": diag}, **(extra or {}))


def level0(tag, steps=1200, lr=2e-3):
    """Can the architecture fit eight fixed training worlds (their future interventions included)? Trained from the given learner's configuration, from scratch."""
    cfg = ckpt(tag)["model"]["cfg"]
    fams = ("power", "trail", "gyro", "contact", "nlperm", "valve", "store", "release")
    G, easy = make(fams, 8), make(("power", "nlperm"), 8)
    out = []
    for g in (G, easy):
        m = N.Learner(**cfg)
        h, d = N.train(m, g, steps, batch_size=4, lr=lr, K=(8, 10), warmup=30)
        out.append((m, h))
    m = out[0][0]
    f, e = _curve(m, G)
    _, fresh = _curve(m, make(fams, 24, salt="ladder_fresh"))
    return _pack(NEEDED[0], e[:, -1].mean(), _curve(out[1][0], easy)[1][:, -1].mean(), _curve(m, G, scramble="outcomes")[1][:, -1].mean(), engineered(G)[1][:, -1].mean(), e.mean(0), fresh[:, -1].mean(), 0.0,
                 {"per_family": _per_family(f, e), "loss": np.round(out[0][1][::40], 3).tolist()}, {"tag": tag})


def _told_form(a):
    """Explained share of the future rates of one world for a fit that knows the form of the law and the unseen entities (``oracle``). It has to predict the whole course from the start, the learners only
    every single step, so this is a cautious positive control. None for shaken worlds, whose runs cannot be replayed."""
    from . import oracle as O
    key, g = a
    w = W.World(*key)
    if w.noisy >= 0:
        return None
    q = O.arrays(g, 0, "q_")
    _, Y = O.simulate(w, O.fit(w, O.arrays(g, 0), 0)[0], q, 0)
    m, d = q["pres"][:, :, None], np.diff(q["y"], axis=1)
    return float(np.clip(1 - ((np.diff(Y, axis=1) - d) ** 2 * m).sum() / ((d ** 2 * m).sum() + 1e-9), -1, 1))


def privileged(G):
    todo = []
    for g in G.values():
        for i in range(len(g["n"])):
            todo.append((g["key"][i], {"n": g["n"][i:i + 1], **{k: g[k][i:i + 1] for k in EP.ARR}, **{"q_" + k: g["q_" + k][i:i + 1, 0] for k in EP.ARR}}))
    r = pool.pmap(_told_form, [(t,) for t in todo], chunk=2)
    if not all(x[0] for x in r):
        raise RuntimeError([x[1] for x in r if not x[0]][0])
    return np.array([x[1] for x in r if x[1] is not None])


def level1(tag, n=48):
    """Unknown continuous constants of a known law (power law between bodies, transport between nodes)."""
    m = N.load(ckpt(tag)["model"])
    fams = ("power", "nlperm")
    G = make(fams, n)
    f, e = _curve(m, G)
    strong = make(("power",), n // 2, salt="ladder_strong", opt={"scale_couplings": 1.5})       # constants outside the practised range
    _, ref = engineered(G)
    _, plain = engineered(G, "ridge")
    return _pack(NEEDED[1], e[:, -1].mean(), privileged(G).mean(), _curve(m, G, scramble="outcomes")[1][:, -1].mean(), max(ref[:, -1].mean(), plain[:, -1].mean()), e.mean(0), _curve(m, strong)[1][:, -1].mean(), 0.7,
                 {"per_family": _per_family(f, e), "engineered": float(ref[:, -1].mean()), "ridge": float(plain[:, -1].mean()), "other_world": float(_curve(m, G, scramble="other_world")[1][:, -1].mean())}, {"tag": tag})


def _twins(i):
    """Two worlds with identical constants: a hidden trail that outlives the push, and a push that is simply stronger while it lasts."""
    from . import engine_bodies as EA
    a, b = (W.World("ladder", "trail", i, "twin", clean=True, law={"reach": 0.0, "tau": 0.35}) for _ in range(2))   # the trail acts on its owner only
    b.sim = EA.Bodies("trail_twin", {**{k: v for k, v in b.p.items() if k != "lag"}, "gain": b.p["kap"]})
    b.p = b.sim.p
    return a, b


def _run(w, a, r, noise=True):
    x, y = w.simulate([a], w.T, 0)
    tr = W.canon(w.spec(), [a], w.T)
    s = w.sigma if noise else 0.0
    tr["y"], tr["x"] = y + s * r.normal(size=y.shape), x + 0.3 * s * r.normal(size=x.shape)
    return EP._run_arrays(tr, w.N, w.T)


def _drive(w, r, decisive):
    """One long push. Look-alike evidence keeps pushing to the end, decisive evidence stops half way."""
    a = W.sample_action(w.spec(), r, w.T, "generic")
    ang, i = r.uniform(0, 2 * np.pi), int(r.integers(w.N))
    mag = 0.8 * w.umax
    a["segs"] = [(i, 0, w.T // 2 if decisive else w.T, mag * np.cos(ang), mag * np.sin(ang))]
    for k in ("remove", "block", "clamp"):
        a.pop(k, None)
    return a


@torch.no_grad()
def level2(tag, n=30, K=6, model=None):
    """Two mechanisms that look alike while a push lasts. After evidence that contains the end of a push, is the forecast closer to the own world than to its twin?
    value = share of right decisions (0.5 = guessing)."""
    m = model or N.load(ckpt(tag)["model"])
    right = {"decisive": [], "look_alike": [], "unrelated": []}
    grow = []
    for i in range(n):
        ws = _twins(i)
        r = np.random.default_rng([i, 71])
        q = [_drive(ws[0], r, True) for _ in range(4)]
        truth = [[_run(w, a, r, False)["y"] for a in q] for w in ws]
        ev = {"decisive": [_drive(ws[0], r, True) for _ in range(K)], "look_alike": [_drive(ws[0], r, False) for _ in range(K)]}
        ev["unrelated"] = None
        for name, acts in ev.items():
            if acts is None:                                                                 # evidence of a world that has nothing to do with the pair, same number of entities
                j = next(k for k in range(100 + i, 400) if (z := W.World("ladder", "power", k, "twin", clean=True)).N == ws[0].N)
                z = W.World("ladder", "power", j, "twin", clean=True)
                one = [_run(z, _drive(z, r, True), r) for _ in range(K)]
                runs = [one, one]
            else:
                runs = [[_run(w, a, r) for a in acts] for w in ws]
            b = {k: torch.tensor(np.stack([[x[k] for x in z] for z in runs]), dtype=torch.float32) for k in EP.ARR}
            tabs = [c * s.view(-1, 1, 1, 1) for c, s, _ in m.adapt(b, torch.tensor([ws[0].dt] * 2, dtype=torch.float32))]
            c = W.canon(ws[0].spec(), q, ws[0].T)
            from .neural_agent import planned
            for kk in (range(1, K + 1) if name == "decisive" else (K,)):
                for me in (0, 1):
                    _, Y = m.rollout(tabs[kk][me:me + 1].expand(4, -1, -1, -1), planned(c, ws[0].T), ws[0].T, ws[0].dt)
                    d = [np.mean([(Y[..., j] - truth[o][j]) ** 2 for j in range(4)]) for o in (me, 1 - me)]
                    if kk == K:
                        right[name].append(float(d[0] < d[1]))
                    if name == "decisive":
                        grow.append((kk, float(d[0] < d[1])))
    g = np.array(grow)
    # positive control: the true equations fed with the same evidence always decide; computed from the distance of the two truths against the noise
    return right, [float(g[g[:, 0] == k, 1].mean()) for k in range(1, K + 1)]


def level2_record(tag, memoryless=None, n=30):
    right, curve = level2(tag, n)
    base = None if memoryless is None else level2(memoryless, n)[0]
    v = {k: float(np.mean(x)) for k, x in right.items()}
    sep = []
    for i in range(n):                                                                       # nearest-truth decision with noisy outcomes of the queries themselves
        ws = _twins(i)
        r = np.random.default_rng([i, 72])
        a = _drive(ws[0], r, True)
        t = [_run(w, a, r, False)["y"] for w in ws]
        for me in (0, 1):
            o = t[me] + ws[0].sigma * r.normal(size=t[me].shape)
            sep.append(float(((o - t[me]) ** 2).mean() < ((o - t[1 - me]) ** 2).mean()))
    return _pack(NEEDED[2], v["decisive"], np.mean(sep), v["unrelated"], 0.5 if base is None else np.mean(base["decisive"]), curve, min(np.mean(right["decisive"][::2]), np.mean(right["decisive"][1::2])), 0.75,
                 {"own_trail": float(np.mean(right["decisive"][::2])), "own_twin": float(np.mean(right["decisive"][1::2])), "look_alike": v["look_alike"]}, {"tag": tag, "memoryless": memoryless})


def level3(tag, memoryless, n=60):
    """Laws with hidden state. The comparison learner is the same network without memory: what it cannot explain is what the hidden state is worth."""
    m, b = N.load(ckpt(tag)["model"]), N.load(ckpt(memoryless)["model"])
    G = make(HIDDEN, n)
    f, e = _curve(m, G)
    _, e0 = _curve(b, G)
    big = make(HIDDEN, n // 2, salt="ladder_big", size=2)
    _, ref = engineered(G)
    return _pack(NEEDED[3], e[:, -1].mean(), ref[:, -1].mean(), _curve(m, G, scramble="outcomes")[1][:, -1].mean(), e0[:, -1].mean(), e.mean(0),
                 _curve(m, big)[1][:, -1].mean(), 0.5, {"per_family": _per_family(f, e), "memoryless": _per_family(f, e0), "engineered": round(float(ref[:, -1].mean()), 3)}, {"tag": tag, "memoryless": memoryless})
