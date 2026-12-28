"""Why does a large advantage in predicting the next rate shrink in whole courses of worlds with unfamiliar laws?

Both learners get the same runs, then predict the judge's hidden interventions. Error of the velocities or levels is followed along the course, relative to "nothing acts" at the same time. Explanations told apart:
accumulation (the learner leads early and loses the lead later) and leaving the known range (it loses where the true course goes to states its runs never showed)."""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import detect as D
from . import evaluate as E
from . import learner as LL
from . import neural as N
from . import neural_agent as NA
from . import records as R
from . import worlds as W
from .compare import ENG
from .core import Ledger, rng_of
from .neural_eval import ckpt

PARTS = (0.0, 0.05, 0.15, 0.3, 0.6, 1.0)


def _world(key, tag):
    w = W.World(*key)
    j = W.Judge(w)
    if W.check_world(w, j).get("ok") is False:
        return None
    lab = W.Lab(w, Ledger(), "full", W.BUDGET)
    a = NA.NeuralAgent(N.load(ckpt(tag)["model"]), lab, rng_of("agent", 0, *key), "fixed")
    th = pickle.load(open(os.path.join(R.ART, ENG), "rb"))["th"]
    b = LL.Agent(LL.seed_genome(), {"U": th}, W.Lab(w, Ledger(), "full", W.BUDGET), rng_of("agent", 0, *key), select="fixed", update="net")
    seen = []
    while (act := a.choose()) is not None:
        tr = lab.run(act)
        a.absorb(act, tr)
        b.absorb(act, tr)
        seen.append(tr)
    reg, T, nodes = w.regime_at(W.GRID[-1]), w.T_long, w.spec()["score_nodes"]
    ty = j.truth[reg][1][:, :, nodes]
    p = {"learner": a.predict(a.freeze(), j.canon, T), "engineered": E.predict(b.freeze(), j.canon, T, w.spec())[:2]}
    zero = j.zero_law()[1][:, :, nodes]
    t = np.clip((np.array(PARTS) * T).round().astype(int) + 1, 1, T + 1)
    f = lambda y: np.array([np.sqrt(((np.clip(np.nan_to_num(y, nan=1e3), -1e3, 1e3) - ty)[a:b] ** 2).mean((0, 1, 2))) for a, b in zip(t[:-1], t[1:])])      # [part, probe]
    z = f(zero)
    ys = np.concatenate([np.asarray(tr["y"]).reshape(-1, *np.asarray(tr["y"]).shape[-1:]) if np.asarray(tr["y"]).ndim > 1 else np.asarray(tr["y"])[:, None] for tr in seen])
    lo, hi = np.quantile(ys, 0.001), np.quantile(ys, 0.999)
    out = {"key": list(key), "family": w.family, "outside": ((ty < lo) | (ty > hi)).mean((0, 1, 2)).round(4).tolist(), "hidden": bool(getattr(w, "hidden", False)), "T": T, "runs": len(seen)}
    for k, (x, y) in p.items():
        out[k] = {"e": np.round(j.errors(x, y, reg), 4).tolist(), "along": np.round(np.minimum(f(y[:, :, nodes]) / np.maximum(z, 1e-9), 3.0), 4).tolist()}
    return out


def study(tag, laws, each, split="dev5", salt="courses", first=0):
    from . import pool
    r = pool.pmap(_world, [((split, f, i, salt, 0), tag) for f in laws for i in range(first, first + each)], chunk=1, nproc=1)
    bad = [x[1] for x in r if not x[0]]
    w = [x[1] for x in r if x[0] and x[1]]
    return {"tag": tag, "dataset": split + "_" + salt, "worlds": w, "failed": bad[:3], **summary(w)}


def summary(w):
    fam = [x["family"] for x in w]
    lg = lambda k, q: np.log(np.array([np.asarray(x[k][q]).mean(-1) for x in w]) + 0.01)
    lead = lg("engineered", "along") - lg("learner", "along")
    whole = lg("engineered", "e") - lg("learner", "e")
    o = np.array([x["outside"] for x in w])
    d = np.log(np.array([x["engineered"]["e"] for x in w]) + 0.01) - np.log(np.array([x["learner"]["e"] for x in w]) + 0.01)
    c = d - d.mean(1, keepdims=True)
    s = o - o.mean(1, keepdims=True)
    return {"parts": list(PARTS), "lead_along": [D.boot(lead[:, i].tolist(), by=fam) for i in range(lead.shape[1])], "lead_whole": D.boot(whole.tolist(), by=fam),
            "error_along": {k: np.round(np.exp(lg(k, "along")).mean(0), 3).tolist() for k in ("learner", "engineered")}, "share_outside": float(o.mean()), "lead_per_share_outside_within_worlds": float((c * s).sum() / max((s * s).sum(), 1e-9))}
