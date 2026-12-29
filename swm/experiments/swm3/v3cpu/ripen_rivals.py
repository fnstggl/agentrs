"""The strongest conventional learners on the test problems of ripen.py (results/swm3/v3cpu/DESIGN_RIPEN.md, "Rivals"): ripen_rivals.py run SALT OUT.jsonl WORLD ... ; ripen_rivals.py read RIPEN.jsonl RIVALS.jsonl"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import ripen as RP                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import panel as PA, pins, revise as RV, ripen as RI, rivals, sharpen as SH   # noqa: E402

ORIGIN = "mech"                                                                              # chosen on practice mechanisms (V45)


def boosted(X, y, k, A):
    from sklearn.ensemble import HistGradientBoostingClassifier
    have = np.unique(y)
    p = np.zeros((len(A), k))
    if len(have) < 2:
        return p + 1 / k
    small = len(y) < 200
    m = HistGradientBoostingClassifier(max_iter=60 if small else 200, learning_rate=.1 if small else .06, max_leaf_nodes=7 if small else 15, min_samples_leaf=3 if small else 10, l2_regularization=1., random_state=0).fit(X, y)
    p[:, have] = m.predict_proba(A)
    return .97 * p + .03 / k


def world(salt, w):
    ops, out = sorted(set(RP.names(w))), {}
    for t in range(RP.TESTS):
        (X, y, k), _ = RI.problem(("v3 ripen", salt, w, "test", t), ops[t % len(ops)], E.HELD_FAM)
        A, a = X[SH.ROWS:], y[SH.ROWS:]
        cell = lambda p: round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)
        for n in RP.AT:
            c = rivals.forecast(X[:n], y[:n], k, A, PA.chosen(ORIGIN, min(n, 128))[0])
            b, r = boosted(X[:n], y[:n], k, A), SH.readout(X[:n], y[:n], k, A)
            for q, p in {"mixture of conventional learners": c, "boosting": b, "readout": r, "all together": (c + b + r) / 3}.items():
                out.setdefault(q, {}).setdefault(str(n), []).append(cell(p))
    return dict(world=w, loss=out)


def read(ripen, *mine):
    R = {r["world"]: r for r in map(json.loads, open(ripen))}
    C = {r["world"]: r for f in mine for r in map(json.loads, open(f))}
    assert set(R) == set(C)
    W = sorted(R)
    c = {q: np.array([[np.mean(C[w]["loss"][q][str(n)]) for n in RP.AT] for w in W]) for q in C[W[0]]["loss"]}
    r = {q: np.array([np.mean(R[w]["loss"][q], 0) for w in W]) for q in ("raw", "frozen and raw", "ripened 16 and raw", "ripened 16", "true and raw", "drawn 16 and raw")}
    assert np.abs(c["readout"] - r["raw"]).max() < 2e-3                                      # the same problems
    S = np.array([W_ % 6 for W_ in W])
    I = lambda d: {"worlds": RV.interval(d), "streams": RV.interval([d[S == s].mean() for s in sorted(set(S))])}
    best = "all together"
    return {"worlds": len(W), "loss": {q: dict(zip(map(str, RP.AT), v.mean(0).round(4).tolist())) for q, v in {**c, **r}.items()},
            **{f"{q} over {b}": {str(n): I(c[b][:, i] - r[q][:, i]) for i, n in enumerate(RP.AT)} for q in ("frozen and raw", "ripened 16 and raw", "drawn 16 and raw") for b in ("mixture of conventional learners", best)},
            "growth of the lead over all together, 32 to 1024 rows": {q: I((c[best] - r[q])[:, 2] - (c[best] - r[q])[:, 0]) for q in ("frozen and raw", "ripened 16 and raw")},
            "growth of the lead over all together, 128 to 1024 rows": {q: I((c[best] - r[q])[:, 2] - (c[best] - r[q])[:, 1]) for q in ("frozen and raw", "ripened 16 and raw")}}


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "run":
        with open(sys.argv[3], "a") as h:
            for w in map(int, sys.argv[4:]):
                h.write(json.dumps(world(sys.argv[2], w)) + "\n")
                h.flush()
    else:
        print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
