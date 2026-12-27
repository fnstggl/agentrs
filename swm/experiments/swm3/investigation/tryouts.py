"""Investigations of real training (swm2.investigation.trials): does experience with earlier investigations make new ones cheaper, also on kinds of networks and data it never saw?

``stock``: for every target the outcomes of all 256 rules, each a fresh network: ``shown`` = what an experiment would return (validation rows), ``truth`` = mean loss of ``again`` further fresh
networks on judgement rows. An investigator sees only what it pays for; the rest serves the examination."""
import os
import time

import numpy as np

from swm2.investigation import episodes as E
from swm2.investigation import meta as M
from swm2.investigation import trials as T

MARKS = (0, 1, 2, 4, 8, 16)


def stock(kind, seed=0, count=32, first=0, again=3, tag=""):
    """-> artifacts/trials_{kind}_{seed}{tag}.npz"""
    R, bank, t0 = T.rules(), E.Bank("train") if kind == "table" else None, time.process_time()
    shown, truth, every = [], [], np.arange(T.C)
    for k in range(first, first + count):
        t = T.Target(kind, (seed, k), bank)
        shown.append(t.experiment(R, every, 0)[0])
        truth.append(np.mean([t.experiment(R, every, 1 + a)[1] for a in range(again)], 0) if again else np.full(T.C, np.nan))
    f = f"{M.ART}/trials_{kind}_{seed}{tag}.npz"
    np.savez_compressed(f + ".part.npz", shown=np.array(shown), truth=np.array(truth), cpu=time.process_time() - t0)
    os.replace(f + ".part.npz", f)
    print("stock", kind, seed, count, "targets", round(time.process_time() - t0), "cpu s", flush=True)


def load(kind, seed=0, tag=""):
    z = np.load(f"{M.ART}/trials_{kind}_{seed}{tag}.npz")
    return z["shown"], z["truth"]


def worth(V, named):
    """Regret of the named rules after 0, 1, 2, 4, 8, 16 experiments: true loss minus that of the best rule of the target (log units). V [targets, C]"""
    return {str(k): np.round([V[i, n[k]] - V[i].min() for i, n in enumerate(named)], 4).tolist() for k in MARKS}


def look(who, shown, truth, most=16):
    """One investigator on every target. -> regret by number of experiments, what it tried"""
    tried, named = [], []
    for i in range(len(shown)):
        w = who(i) if callable(who) else who
        ix, y, n = T.investigate(w, lambda c, k, i=i: shown[i, c], most)
        tried.append((np.array(ix), np.array(y))), named.append(n)
    return worth(truth, named), tried


def at_random(i, seed=0):
    return T.Fixed(E.S.rng("tryouts", "random", seed, i).permutation(T.C))


CAP, PART, TRIES = 0.3, 48, 16                                                                # outcomes worse than this are all "bad"; targets per generation; experiments per target


def cap(y):
    return np.minimum(y, CAP)


def lineage(youth, seed):
    """Investigators that learn from investigations. ``youth`` [144, C]: outcomes of real trainings on 144 made-up targets in random order, 48 per generation; an investigator sees 16 of 256 per target.

      I0            tries rules at random; no experience
      I1            learns from what I0 saw on the first 48 targets
      I2, I3        learn from all records so far, the later ones collected by I1 and by I2
      random 2, 3   same number of trainings, all collected at random
      frozen 3      same number, collected by I0, then twice by I1, which does not change
      exchanged     I1 with the outcomes dealt to other rules of the same target
    -> {name: investigator}, {name: number of trainings it learned from}"""
    R = T.rules()
    P = [youth[i * PART:(i + 1) * PART] for i in range(3)]

    def rand(k):
        r, out = E.S.rng("tryouts", "collect", seed, k), []
        for y in P[k]:
            i = np.sort(r.permutation(T.C)[:TRIES])
            out.append((i, cap(y[i])))
        return out

    def by(who, k):
        out = []
        for y in P[k]:
            i, v, _ = T.investigate(who, lambda c, _, y=y: y[c], TRIES)
            o = np.argsort(i)
            out.append((np.array(i)[o], cap(np.array(v)[o])))
        return out

    make = lambda D: T.imagined(T.learn(R, D))
    D0, A = rand(0), {}
    A["I1"] = make(D0)
    D1 = by(A["I1"], 1)
    A["I2"] = make(D0 + D1)
    A["I3"] = make(D0 + D1 + by(A["I2"], 2))
    A["random 2"], A["random 3"] = make(D0 + rand(1)), make(D0 + rand(1) + rand(2))
    A["frozen 3"] = make(D0 + D1 + by(A["I1"], 2))
    r = E.S.rng("tryouts", "exchanged", seed)
    A["exchanged"] = make([(i, r.permutation(y)) for i, y in D0])
    return A, {k: PART * TRIES * n for k, n in (("I1", 1), ("I2", 2), ("I3", 3), ("random 2", 2), ("random 3", 3), ("frozen 3", 3), ("exchanged", 1))}


def everything(youth):
    """Ceiling for this kind of list: all 256 outcomes of all 144 targets known (12 times the experience of I3)"""
    return T.portfolio(cap(youth))
