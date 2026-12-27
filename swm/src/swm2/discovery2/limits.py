"""What binds the learner? One cause at a time is removed by privilege, everything else stays: sensor noise, amount of evidence, both; and how good the same features could be if their numbers were fitted to the
answers themselves (representation ceiling: closed-form fit on the exact courses of the questions, judged on the other questions)."""
from __future__ import annotations

import numpy as np

from . import labs as L
from . import packs
from .views import boot


def stack(split, fams, per, first, runs, quiet):
    eps = []
    for f in fams:
        for i in L.usable(split, f, per, first=first)[0]:
            w = L.cached(split, f, i, "d2")[0]                                                # the very object ``episode`` uses
            s = np.copy(w.sigma)
            try:
                w.sigma = w.sigma * quiet
                eps.append(packs.episode(split, f, i, "d2", runs))
            finally:
                w.sigma = s
    D = {k: np.stack([e[k] for e in eps]) for k in ("y", "U", "n", "sig", "q", "V", "size")}
    D.update({k: np.array([e[k] for e in eps]) for k in ("TL", "N", "M", "dt", "family")})
    return D


def study(tags, split="dev", per=4, first=21000, runs=48, ks=(1, 4, 12, 48), fams=None, chunk=2, sensors=True):
    """Error of finished learners on the same worlds and experiments, with real and with (nearly) perfect sensors."""
    from . import attend, fixed, kernel, nets as N                                            # noqa: F401
    fams = fams or L.families(split)
    A = stack(split, fams, per, first, runs, 1.0)
    B = stack(split, fams, per, first, runs, 0.02) if sensors else A
    f, out = A["family"], {}
    for t in tags:
        net = N.get(t)
        out[t] = {n: N.table(net, D, ks, chunk=chunk) for n, D in (("sensors", A), ("perfect sensors", B))[: 1 + sensors]}
        out[t].setdefault("perfect sensors", out[t]["sensors"])
    res = {}
    for t, q in out.items():
        x, y = q["sensors"], q["perfect sensors"]
        a, b, c = ks.index(4), ks.index(12), len(ks) - 1
        res[t] = {"error": {n: dict(zip(map(str, ks), np.mean([v[f == g].mean(0) for g in sorted(set(f))], 0).round(3).tolist())) for n, v in q.items()}, "perfect sensors at 12": boot(x[:, b] - y[:, b], f), "perfect sensors at 4": boot(x[:, a] - y[:, a], f), "4 to 12 runs": boot(x[:, a] - x[:, b], f),
                  f"12 to {ks[-1]} runs": boot(x[:, b] - x[:, c], f), "both": boot(x[:, b] - y[:, c], f), "x": x.round(4).tolist(), "by kind": {g: {n: v[f == g].mean(0).round(2).tolist() for n, v in q.items()} for g in sorted(set(f))}}
    return {"ks": list(ks), "arms": res, "fam": f.tolist(), "sensors measured": sensors}
