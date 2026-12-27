"""Development: what limits a learner with few labels on real tables? Two explanations tested on training tables only (FAILURE_LEDGER V22).

onestep    the learner lacks knowledge about the inputs: tasks set on unlabelled rows should tell which computation pays (control: the same evidence dealt out at random)
averaging  choosing one computation out of some 200 is the mistake: weighting all of them at once should be better"""
import time

import numpy as np
from scipy.stats import spearmanr

from swm2.investigation import builder as U
from swm2.investigation import episodes as E
from swm2.investigation import meta as M
from swm2.investigation import selfset as Z

ROWS = (32, 64, 128)


def table(T, tag, base):
    """Mean, mean with equal weight of tables, difference to ``base`` with its error over tables."""
    u = sorted(set(tag))
    c = {k: np.array([np.asarray(v)[np.asarray(tag) == t].mean() for t in u]) for k, v in T.items()}
    return {k: {"mean": round(float(np.mean(T[k])), 4), "tables": round(float(v.mean()), 4), "minus_base": round(float((v - c[base]).mean()), 4), "error": round(float((v - c[base]).std(ddof=1) / len(u) ** 0.5), 4)} for k, v in c.items()}


def onestep(key="dev2", count=600, group=60):
    t0, bank, out = time.time(), E.Bank("train"), {}
    for n in ROWS:
        T, R, tag = {}, [], []
        for part in range(count // group):
            w, free, real = Z.tables(bank, (key, n, part), group, n)
            P, C = w.candidates()
            o = w.outcomes(P, C)
            tag += w.truth
            for i in range(group):
                ev, k = Z.evidence(free[i], real[i]), np.flatnonzero(P[:, 0] == i)
                k = np.array([c for c in k if tuple(P[c, 1:].tolist()) in ev])
                top = np.array([np.max(ev[tuple(P[c, 1:].tolist())]) for c in k])
                g, s = o["gain"][k], o["loo"][k]
                sh = np.random.default_rng([n, part, i]).permutation(len(top))
                R.append([np.nan_to_num(spearmanr(a, g)[0]) for a in (s, top)])
                for a, v in {"promise": s, "evidence": top, "both": s + 3 * top, "both, evidence dealt out at random": s + 3 * top[sh], "best in hindsight": g}.items():
                    j = int(np.argmax(v))
                    T.setdefault(a, []).append(float(g[j]) if s[j] > 0.1 or a == "best in hindsight" else 0.0)
        out[n] = {"correlation": {"promise": round(float(np.mean(R, 0)[0]), 3), "evidence": round(float(np.mean(R, 0)[1]), 3)}, "gain": table(T, tag, "promise")}
        print("onestep", n, out[n], round(time.time() - t0), "s", flush=True)
    M.save("selfset_onestep_0", {"key": key, "count": count, "exam": out})


def ridge(Ks, y, n, scales):
    """Sum of kernels, strengths by exact leave-one-out error."""
    best = (np.inf, None)
    for s in scales:
        K = sum(a * k for a, k in zip(s, Ks))
        G = np.linalg.inv(K[:n] + np.eye(n))
        one = G.sum(1)
        m = one @ y[:n] / one.sum()
        a = G @ (y[:n] - m)
        e = ((a / np.diag(G - np.outer(one, one) / one.sum())) ** 2).mean()
        if e < best[0]:
            best = (e, K[n:] @ a + m)
    return best


def averaging(key="dev2", count=180, group=60):
    S1, t0, bank, out = (0.003, 0.01, 0.03, 0.1, 0.3, 1, 3), time.time(), E.Bank("train"), {}
    for n in ROWS:
        T, tag = {}, []
        for part in range(count // group):
            w, _, real = Z.tables(bank, (key, n, part), group, n)
            P, C = w.candidates()
            tag, st = tag + w.truth, w.loss()
            L = np.log(U.grow(w.clone(range(group)), U.loo(0.2), 6))
            T.setdefault("choose, threshold 0.2", []).extend((L[-1] - L[0]).tolist())
            T.setdefault("nothing added", []).extend([0.0] * group)
            for i in range(group):
                q, X = P[P[:, 0] == i], w.Z[i, :real[i]]
                F = C[P[:, 0] == i][(q[:, 2] < real[i]) & (q[:, 3] < real[i])]
                KX, KF, d2 = X.T @ X[:, :n] / len(X), F.T @ F[:, :n] / len(F), ((X[:, :, None] - X[:, None, :n]) ** 2).mean(0)
                two = [(a, b) for a in S1 for b in (0, *S1)]
                R = {"all computations weighted": ridge([KX, KF], w.y[i], n, two), "smooth kernel": min((ridge([KX, np.exp(-d2 / (2 * l * l))], w.y[i], n, two) for l in (0.5, 1, 2, 4)), key=lambda t: t[0])}
                R["mean of both"] = (0, (R["all computations weighted"][1] + R["smooth kernel"][1]) / 2)
                for a, (_, p) in R.items():
                    T.setdefault(a, []).append(float(np.log(((p - w.y[i, n:]) ** 2).mean() / st[i])))
        out[n] = table(T, tag, "nothing added")
        print("averaging", n, out[n], round(time.time() - t0), "s", flush=True)
    M.save("selfset_averaging_0", {"key": key, "count": count, "exam": out})
