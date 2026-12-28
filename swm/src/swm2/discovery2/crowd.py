"""E20: do kinds that were never met become cheaper the more other kinds the learner knows?

E18 showed that every meeting makes the *same* kind cheaper. The research question asks for more: that acquiring something unlike everything before becomes cheaper. The learner of E18 is used unchanged (spaces, trust, sorting out by
evidence); what varies is how many other kinds its memory holds: 0, 10, 20, 40, 69, nested, in an order drawn by lot for every kind of the test. The kind of the test is never among them. Worlds: the 30 kinds of E18, newly drawn.
"""
from __future__ import annotations

import numpy as np

SIZES = (0, 10, 20, 40, 69)
KS = (1, 2, 3, 4, 6, 8, 12)
RULE = ("A1: experiments to 12.5 %, log ratio, 69 other kinds in memory against 10. SUPPORTED if the 95 % interval over kinds lies above 0; UNSUPPORTED if its upper end is below log 1.1 (less than 10 % saved); otherwise INCONCLUSIVE. "
        "A2: the same against no other kind (0). Written before the first run.")


def study(family, split, first, n=5, memory=(), trusts=None, net="E4.kernel.s0", sizes=SIZES, ks=KS):
    from . import fields, grown, newerkinds, newkinds                                        # noqa: F401
    from . import labs as L
    from . import recall as C
    from .rec import rng
    from .steady import Trust
    best = {}
    for (name, level), v in C.load(*memory).items():
        if name.split("/")[0] != family and level > best.get(name, (0,))[0]:                 # every kind as well known as possible
            best[name] = (level, v)
    kinds = sorted({k.split("/")[0] for k in best})
    order = [kinds[i] for i in rng("crowd", family).permutation(len(kinds))]
    held = {s: {k: v for k, (_, v) in best.items() if k.split("/")[0] in set(order[:s])} for s in sizes}
    base, T, rows = grown.Base(net), {a: Trust(t) for a, t in trusts.items()}, []
    with grown.inside("after"), fields.rounding():
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            lab, r = L.Lab(w, 1e9), rng("crowd exam", 0, *w.key)
            v, x = C.World(lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks))], net, base), {}
            score = lambda Y: round(float(np.log(np.mean(j.errors(Y) ** 2) + 0.01)), 4)
            for s in sizes:
                for q, k in enumerate(ks):
                    P, S, names = C.beliefs(v, held[s], k, ks[q - 1] if q else 0, (j.y0, j.U, w.T_long))
                    if s == sizes[0]:
                        x.setdefault("general", []).append(score(P[0]))
                    for t, f in T.items():
                        x.setdefault(f"{s}|{t}", []).append(score(np.einsum("cq,cqtn->qtn", f(S), P)) if len(P) > 1 else score(P[0]))
                    x.setdefault(f"{s}|names", []).append(names[0] if names else None)
            rows.append({"family": family, "world": i, "x": x})
    return {"rows": rows, "others": len(kinds), "fitting": {s: sum((K.N, K.M) == (rows[0] and w.N, w.M) for K, _, _ in held[s].values()) for s in sizes}}


def judge(X, f):
    """X {arm: [worlds, ks]}"""
    from .claims import boot
    from .encounters import costs
    X = {k: v for k, v in X.items() if "|trust" in k}                                        # the learner; the records also hold the controls with exchanged signs
    c = {s: costs(np.stack([X[f"{s}|{t}"] for t in sorted({k.split("|")[1] for k in X if "|" in k})])).mean(0) for s in SIZES}
    e = {s: np.mean([X[k] for k in X if k.startswith(f"{s}|")], 0).mean(-1) for s in SIZES}
    call = lambda b: "SUPPORTED" if b[1] > 0 else "UNSUPPORTED" if b[2] < np.log(1.1) else "INCONCLUSIVE"
    a, b = boot(c[10] - c[69], f), boot(c[0] - c[69], f)
    mean = lambda v: float(np.mean([v[f == k].mean() for k in np.unique(f)]))
    return {"verdicts": {"A1": call(a), "A2": call(b)}, "measured": {"A1 log ratio, 69 against 10": a, "A2 log ratio, 69 against 0": b, **{f"error, {s} others against 0": boot(e[0] - e[s], f) for s in SIZES[1:]}},
            "experiments to 12.5 %": {s: round(float(np.exp(mean(c[s]))), 2) for s in SIZES}, "mean error": {s: round(mean(e[s]), 3) for s in SIZES}}


def verdicts():
    import os

    from . import encounters as E
    from . import rec as R
    J = {k: f"E20.study.{k}" for k in R.read_json(os.path.join(R.ROOT, "DRAW_E18.json"))["kinds"]}
    lost = [j for j in J.values() if not R.done(j)]
    if lost:
        return {"verdicts": {"A1": "NOT TESTED", "A2": "NOT TESTED"}, "missing": lost}
    X, f, _ = E.table(J)
    return judge({k: v for k, v in X.items() if "names" not in k}, f)


if __name__ == "__main__":
    import json
    import os

    from . import rec as R
    r = verdicts()
    R.write_json(os.path.join(R.ROOT, "CROWD.json"), r)
    print(json.dumps(r, indent=1))
