"""Real training at several goals: how expensive is an easy, the usual, and a demanding goal, and what share of problems is solved within a given budget. Everything is tuned for each goal anew on practice problems."""
from __future__ import annotations

import numpy as np

from . import transfer as X

SHARES = (0.2, 0.05, 0.02)                                                                   # distance to the best known result that still counts, as a share of (constant answer - best)
BUDGETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def shifted(P, share):
    """The same real curves with another goal; best and floor come from starts that no method ever sees."""
    out = []
    for p in P:
        g = float(np.log(p["best"] + share * max(p["floor"] - p["best"], 0.0) + 1e-6))
        q = dict(p, goal=float(np.exp(g)), runs={s: {k: dict(v, goal=g - v["start"]) for k, v in r.items()} for s, r in p["runs"].items()})
        out.append(q)
    return out


def quality(train, test, nets, first=0, n=99, lists=2):
    out, load = {}, X.load_problems
    try:
        for g in SHARES:
            X.load_problems = lambda names, g=g: shifted(load(names), g)
            b = X.baselines(train, test)
            rows = b["rows"]
            keep = {(p["index"], s) for p in X.load_problems(test)[first:first + n] for s in (1, 2)}
            rows = {(r["problem"], r["start"]): {k: (v[0] if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows if (r["problem"], r["start"]) in keep}
            for t in nets:
                for m in (0, lists):
                    for r in X.learners(train, test, t, first=first, n=n, lists=m)["rows"]:
                        for k in X.KINDS:
                            rows[r["problem"], r["start"]][f"learner {t} {m} {k}"] = r[f"none {k}"][0]
            out[str(g)] = list(rows.values())
    finally:
        X.load_problems = load
    return {"shares": out, "nets": list(nets)}


def table(records):
    """Mean log cost and share solved within every budget, clusters = data and architecture."""
    from .rec import boot
    out = {}
    for g in records[0]["shares"]:
        R = [r for d in records for r in d["shares"][g]]
        f = [r["family"] for r in R]
        l = {k: np.log(np.maximum([r[k] for r in R], 1 / X.TL)) for k in R[0] if k not in ("problem", "family", "start")}
        out[g] = {k: {"runs": round(float(np.exp(np.mean(v))), 3), "against tuned adamw": boot(l["tuned adamw"] - v, f), "solved within": {str(b): round(float(np.mean(np.exp(v) <= b + 1e-9)), 3) for b in BUDGETS}} for k, v in l.items()}
    return out
