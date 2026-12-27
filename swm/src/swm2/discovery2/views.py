"""Tables from the saved records, nothing else. Every function takes no input but the records and says how many of the planned ones it found. Clusters = kinds of worlds (or tasks), averaged over trainings first."""
from __future__ import annotations

import re

import numpy as np

from . import rec as R
from .rec import boot


def have(pattern):
    """{job: result} of valid records whose name matches."""
    import os
    out = {}
    for f in sorted(os.listdir(R.RUNS)):
        j = f[:-5]
        if f.endswith(".json") and re.fullmatch(pattern, j) and R.done(j):
            out[j] = R.result(j)
    return out


def lg(x):
    return np.log(np.asarray(x, float) + 0.01)


def pooled(X, by):
    """X: list over trainings of [worlds, ...] on the same worlds -> mean over trainings, cluster interval, one number per training."""
    A = np.mean(X, 0)
    by = np.asarray(by)
    return {"mean": boot(A, by), "by training": [round(float(np.mean([x[by == g].mean() for g in np.unique(by)])), 4) for x in X], "by kind": {str(g): round(float(A[by == g].mean()), 3) for g in np.unique(by)}, "n": len(A)}


def e4():
    """Neural learners on the generic worlds: log error at every number of runs, and paired differences against Basis."""
    D = have(r"E4\.test\..*")
    arms = {}
    for j, r in D.items():
        a = re.sub(r"\.s\d$", "", j[8:])
        arms.setdefault(a, {})[j[-1] if re.search(r"\.s\d$", j) else "0"] = r
    out = {}
    for s in ("fresh", "dev"):
        ref = {k: np.array(v[s]["x"]) for k, v in arms.get("basis", {}).items() if s in v}
        for a, T in arms.items():
            T = {k: v[s] for k, v in T.items() if s in v}
            if not T:
                continue
            f, ks = next(iter(T.values()))["fam"], next(iter(T.values()))["ks"]
            C = {k: np.array(v["x"]) for k, v in T.items()}
            q = {"error": {str(k): boot(np.mean([c[:, i] for c in C.values()], 0), f)[0] for i, k in enumerate(ks)}, "trainings": len(T)}
            both = [k for k in C if k in ref]
            if a != "basis" and both:
                q["better than basis"] = pooled([(ref[k] - C[k])[:, :].mean(1) for k in both], f)
            out[f"{s}.{a}"] = q
    return out
