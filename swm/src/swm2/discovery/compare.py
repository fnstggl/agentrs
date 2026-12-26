"""Complete episodes on identical fresh worlds: who learns a world with less experimentation? Raw J and e(b) per world and per condition."""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import evaluate as E
from . import learner as LL
from . import neural as N
from . import neural_agent as NA
from . import planner as PL
from . import records as R
from . import worlds as W
from .neural_eval import ckpt

ENG = "U_net_1_2200_2400_0.pkl"


def options(kw):
    """Optional fourth entry of a learner: {"value": file of a learned chooser, "start": file of learned starting weights for new activations}."""
    from . import chooser
    kw = dict(kw[0]) if kw else {}
    if "value" in kw:
        kw["value"] = chooser.load(kw["value"])
    if kw.get("start"):
        kw["start"] = pickle.load(open(os.path.join(R.ART, kw["start"]), "rb"))
    return kw


def world_job(key, neural=(), engineered=(), planner=(), seed=0, replay=False, obs=None):
    """neural: (label, tag, select); engineered: (label, select, update); planner: (label, tag, depth). ``replay``: every neural learner also gets the runs the first one chose."""
    w = W.World(*key, **(obs or {}))
    j = W.Judge(w)
    if W.check_world(w, j).get("ok") is False:
        return {"key": list(key), "unusable": True}
    out = {"key": list(key), "family": w.family, "res": {}}
    models = {}
    f = lambda r: {"J": round(float(r["J"]), 5), "e": r["e"], "regret": [round(float(x), 4) for x in r.get("regret", [])], "runs": r.get("runs", r.get("trials")), **({"adopted": r["adopted"]} if r.get("adopted") else {})}
    for label, tag, sel, *kw in neural:
        m = models.setdefault(tag, N.load(ckpt(tag)["model"]))
        out["res"][label] = f(NA.run_episode(m, w, j, seed, sel, **options(kw)))
    if engineered:
        th = pickle.load(open(os.path.join(R.ART, ENG), "rb"))["th"]
        for label, sel, upd in engineered:
            L = LL.seed_genome()
            r, _ = E.run_episode(L, {"U": th}, w, j, seed, select=sel, update=upd)
            out["res"][label] = f(r)
    for label, tag, depth in planner:
        m = models.setdefault(tag, N.load(ckpt(tag)["model"]))
        out["res"][label] = f(PL.run_planner(m, w, j, seed, n=12, depth=depth)[0])
    return out


def batch(split, families, n, salt="compare", first=0, nproc=2, **kw):
    from . import pool
    keys = [(split, families[i % len(families)], first + i // len(families), salt, 0) for i in range(n)]
    res = pool.pmap(world_job, [(k,) for k in keys], chunk=1, nproc=nproc, **kw)
    bad = [r[1] for r in res if not r[0]]
    return {"worlds": [r[1] for r in res if r[0] and not r[1].get("unusable")], "unusable": sum(bool(r[0] and r[1].get("unusable")) for r in res), "failed": bad[:3]}


def table(res, ref):
    """Mean J and paired difference to ``ref`` with a cluster interval over families."""
    from .detect import boot
    ws = res["worlds"]
    fam = [w["family"] for w in ws]
    out = {}
    for k in ws[0]["res"]:
        J = np.array([w["res"][k]["J"] for w in ws])
        B = np.array([w["res"][ref]["J"] for w in ws])
        d = boot(J - B, by=fam)
        out[k] = {"J": round(float(J.mean()), 4), "e_end": round(float(np.mean([w["res"][k]["e"][-1] for w in ws])), 3), "e": np.round(np.mean([w["res"][k]["e"] for w in ws], 0), 3).tolist(),
                  "runs": round(float(np.mean([w["res"][k]["runs"] for w in ws])), 1), "diff": [round(x, 4) for x in d]}
    return out


def part(tag, families, first, n, split="dev3", selects=("random", "fixed", "disagree"), planner=True, engineered=True, salt="compare", obs=None):
    """One share of a comparison, serial: ``n`` worlds of every given family starting at index ``first``. All learners meet the same worlds, budgets, prices and judge."""
    out, bad = [], 0
    for f in families:
        for i in range(first, first + n):
            r = world_job((split, f, i, salt, 0), [(f"{tag}/{s}", tag, s) for s in selects], [("eng/disagree", "disagree", "net")] if engineered else (), [(f"{tag}/planner", tag, 1)] if planner else (), obs=obs)
            bad += bool(r.get("unusable"))
            if not r.get("unusable"):
                out.append(r)
    return {"tag": tag, "split": split, "worlds": out, "unusable": bad}


def joined(prefix):
    """Worlds of all stored parts of one comparison."""
    w = [x for r in R.load(prefix).values() if "result" in r for x in r["result"]["worlds"]]
    return {"worlds": w}
