"""Does experience with functions that never come back make a learner that DISCOVERS what its ancestor cannot? (After V29: learned expectations, put to work in the maker of operations.)

A domain (priors.py) has a trait of its own. Youth: 256 tasks of 32 rows, every one with a function of its own; the learner estimates from them what functions of this domain are like (prior.py),
reading them twice. Then a life (forms.live) on an unsorted pool of 108 tasks of 32 rows with 12 returning functions of the same domain in three levels: level 2 functions act on values of
level 1 functions, level 3 on level 2, so that nothing deeper can even be seen before the level below is found. Pool, budget of days, thresholds and code are the same for every arm. Only
the expectation about unknown functions differs:

  given       written by Claude, the ancestor
  learned     from its own youth, tasks read by the ancestor; ``second``: read again by the first learner
  other       from a youth in another domain; ``exchanged``: from the own youth with answers dealt to other rows
  chosen      the kernel, best of 31 usual ones by likelihood of the same youth
  true        from 1000 true functions of the domain (ceiling)
  keep        ``second``, but nothing is built on found operations
Measured: which of the 12 hidden functions were found, tasks explained by level, and an examination with new tasks."""
import time

import numpy as np

import forming as FO
import priors as Q
from swm2.investigation import forms as F
from swm2.investigation import meta as M
from swm2.investigation import prior as P

ARMS = ("given", "second", "chosen", "other", "exchanged")                                    # also possible: "learned", "keep", "true"


def levels(name, seed, k=4, depth=3):
    """Level 1: k functions of the domain. Level g: k NEW ones, each of a computation of level g - 1 and one more input."""
    H, out = Q.functions(name, seed, ("returning",), depth * k), []
    for g in range(depth):
        inner, L = F.S.rng("growing", name, seed, g).permutation(k), []
        for i in range(k):
            t = f"g{name}{seed}_{g}_{i}"
            F.V.LEARNED[t] = H[g * k + i]
            L.append((t, 0, 1) if g == 0 else (t, out[-1][inner[i]], g + 1))
        out.append(L)
    return out


def pool(W, key, n, each=36):
    T, kind = [], []
    for g, x in enumerate(W):
        w = F.world((*key, "pool", g, n), each, n, x)
        T, kind = T + [(w.Z[i, :F.D, :n].copy(), w.y[i, :n].copy()) for i in range(each)], kind + [g + 1] * each
    o = F.S.rng(*key, "order").permutation(len(T))
    return [T[i] for i in o], np.array(kind)[o]


def grow(name, seed=0, rows=32, youth=256, days=5, each=24, arms=ARMS, exam=(32, 64)):
    t0, key, out = time.time(), ("growing", name, seed), {"seed": seed, "domain": name, "rows": rows, "youth": youth, "days": days, "arms": {}}
    W, others = levels(name, seed), [q for q in Q.FAMILIES if q not in (name, "smooth")]
    T, kind = pool(W, key, rows)
    Y = Q.rows_of(Q.tasks(name, seed, ("youth",), youth, rows))
    guess, cost = {"given": None}, {}

    def learned(arm, T_, reader=None):
        t = time.process_time()
        g, _ = P.learn(P.experience(T_, reader))
        guess[arm], cost[arm] = g.cov, round(time.process_time() - t, 1)
        return g
    second = learned("second", Y, learned("learned", Y))
    o = others[seed % len(others)]
    learned("other", Q.rows_of(Q.tasks(o, seed, ("youth",), youth, rows)), learned("other, once", Q.rows_of(Q.tasks(o, seed, ("youth",), youth, rows))))
    r = np.random.default_rng([5, seed])
    learned("exchanged", [(X, r.permutation(y)) for X, y in Y])
    t = time.process_time()
    k, out["choice"] = P.choose(Y)
    guess["chosen"], cost["chosen"] = P.as_coefficients(k) * 25, round(time.process_time() - t, 1)      # signal of variance 1, noise 0.2
    guess["true"], guess["keep"] = P.true_covariance(Q.functions(name, seed, ("many",), 1000)).cov, second.cov
    E = {f"level {g + 1} {n}": F.world((*key, "exam", g, n), each, n, x) for g, x in enumerate(W) for n in exam}
    for arm in arms:
        t, evenings = time.process_time(), []

        def watch(m, arm=arm, evenings=evenings):
            e = {"new": m.log[-1]["new"], "explained": {str(g): int((m.gain[kind == g] > 1).sum()) for g in (1, 2, 3)}, "found": [F.found(m.known_programs, x) for x in W], "operations": len(m.fixed)}
            evenings.append(e)
            print("growing", name, seed, arm, len(evenings), e, round(time.time() - t0), "s", flush=True)
        m = F.live(T, f"{arm[:2]}{name[:2]}{seed}_", days=days, guess=guess[arm], watch=watch, build=arm != "keep")
        a = {"evenings": evenings, "cpu_s": round(time.process_time() - t, 1), "youth_cpu_s": cost.get(arm, 0) + (cost["learned"] if arm in ("second", "keep") else 0),
             "guess": "given" if guess[arm] is None else P.Guess(guess[arm]).digest(), "programs": [str(q) for q in m.known_programs]}
        a["exam"] = {c: np.round(FO.combined(w, m), 4).tolist() for c, w in E.items()}
        out["arms"][arm] = a
        print("growing", name, seed, arm, "exam", {c: round(float(np.mean(v)), 2) for c, v in a["exam"].items()}, a["cpu_s"], "cpu s", flush=True)
    names = [t[0] for x in W for t in x]
    out["exam_true"] = {}
    m = F.Forms(name=f"zz{name[:2]}{seed}_")
    m.fixed, m.old = {k: F.V.LEARNED[k] for k in names}, [q for x in W[:-1] for q in x]
    for c, w in E.items():
        out["exam_true"][c] = np.round(FO.combined(w, m), 4).tolist()
    out["wall_s"] = round(time.time() - t0)
    M.save(f"growing_{name}_{seed}", out)
