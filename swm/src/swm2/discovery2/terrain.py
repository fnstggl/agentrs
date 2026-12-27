"""Is there anything to find? The surroundings of an improver, measured without any search.

When self-editing keeps nothing, two explanations fit: no better improver lies within reach of one edit, or there is one but the measurement is too coarse to show it. Here many random edits of the five programs
are all measured on the same replicates. Half of the replicates choose, the other half judge; the agreement of both halves is the part of the differences that is real."""
from __future__ import annotations

import numpy as np

from . import graph as G
from . import improve as I
from .rec import rng


def edits(n, first=0, slots=1, seed=0):
    """Edits as the improver itself makes them (same proposal rules, nothing learned), without repeats and without edits that change nothing."""
    imp, out, r = I.Improver(), [], rng("terrain", seed, slots)
    P0 = {k: G.canon(v) for k, v in I.I0.items()}
    seen = set()
    while len(out) < first + n:
        P, what = dict(P0), []
        for s in r.permutation(list(P0))[:slots]:
            s = str(s)
            mv = I.MOVES[int(r.integers(len(I.MOVES)))]
            q = None if mv == "borrow" else I.propose(imp.proposer(False), mv, P0[s], [], (*(I.ROLES[s]), False), r)
            if q is None or q == P0[s] or I.same_behaviour(q, P0[s], I.ROLES[s][0], False):
                break
            P[s] = q
            what.append([s, G.show(q)])
        k = tuple(sorted(P.items()))
        if len(what) == slots and k not in seen:
            seen.add(k)
            out.append((P, what))
    return out[first:]


def survey(n=10, first=0, slots=1, reps=12, inner=40, seed=0):
    """[edits, replicates]: score of the edited improver minus score of the unedited one on the same practice problems."""
    tg = I.Research(inner)
    base = [tg.score(I.I0, b, "terrain") for b in range(reps)]
    rows = []
    for P, what in edits(n, first, slots, seed):
        rows.append({"edit": what, "gain": [float((tg.score(P, b, "terrain") - base[b]).mean()) for b in range(reps)]})
    return {"rows": rows, "slots": slots, "reps": reps, "inner": inner, "evaluations": tg.spent, "base": [float(b.mean()) for b in base]}


def judge(rows, n=2000, seed=0):
    """Random halves: covariance of the halves = variance of true differences; gain of the edit chosen by one half, judged by the other."""
    X = np.array([r["gain"] for r in rows])
    r, m = np.random.default_rng(seed), X.shape[1]
    cov, win = [], []
    for _ in range(n):
        p = r.permutation(m)
        a, b = X[:, p[: m // 2]].mean(1), X[:, p[m // 2:]].mean(1)
        cov.append(np.cov(a, b)[0, 1])
        win.append(b[int(np.argmax(a))])
    se = X.std(1, ddof=1) / np.sqrt(m)
    true = float(np.sqrt(max(np.mean(cov), 0)))
    noise = float(np.sqrt((X.var(1, ddof=1)).mean()))
    return {"edits": len(X), "replicates": m, "mean edit": round(float(X.mean()), 4), "spread of true effects (sd)": round(true, 4), "noise of one measurement (sd)": round(noise, 4), "chosen on one half, judged on the other": [round(float(np.mean(win)), 4)] + [round(float(q), 4) for q in np.quantile(win, [0.025, 0.975])],
            "clearly better (over 2 standard errors)": int((X.mean(1) > 2 * se).sum()), "clearly worse": int((X.mean(1) < -2 * se).sum()),
            "measurements needed to see one true standard deviation (2 se, pair)": round(4 * (noise / true) ** 2, 1) if true > 0 else None}
