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
