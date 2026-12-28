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
    M.keep(f)
    print("stock", kind, seed, count, "targets", round(time.process_time() - t0), "cpu s", flush=True)


def load(kind, seed=0, tag=""):
    z = np.load(M.trusted(f"{M.ART}/trials_{kind}_{seed}{tag}.npz"))
    return z["shown"], z["truth"]


def worth(V, named):
    """Regret of the named rules after 0, 1, 2, 4, 8, 16 experiments: true loss minus that of the best rule of the target (log units). V [targets, C]"""
    return {str(k): np.round([V[i, n[k]] - V[i].min() for i, n in enumerate(named)], 4).tolist() for k in MARKS}


def look(who, shown, truth):
    """One investigator on every target -> regret by number of experiments"""
    return worth(truth, [T.investigate(who(i) if callable(who) else who, lambda c, k, i=i: shown[i, c], MARKS[-1])[2] for i in range(len(shown))])


def at_random(i, seed=0):
    return T.Fixed(E.S.rng("tryouts", "random", seed, i).permutation(T.C))


SMALL, TRIES = 48, 16                                                                         # targets of the small experience; experiments per target


def arms(youth, seed):
    """Investigators by what they learned from ``youth`` [144, C] (made-up targets in random order, outcomes of real trainings). Everyone but ``everything`` pays for 2304 trainings or 768 (``small``).

      own            chooses its experiments by what it has learned so far          own small   the same after 48 targets
      random         the same learner, experiments chosen at random                 frozen      what it learned from 48 targets chooses the other 96 x 16; learns from all
      exchanged      ``own`` with the outcomes of every target dealt to other rules
      elimination    a person's plan for the same number of trainings               everything  all 36864 outcomes (ceiling for a list)
      own, adapting  same records as ``own``; at the new target the next experiment depends on the outcomes so far
    -> {name: investigator}, {name: trainings}"""
    r, n = lambda k: E.S.rng("tryouts", k, seed), len(youth)
    plan = lambda D: T.portfolio(T.filled(D))
    D = T.collect(youth, TRIES, r=r("own"))
    q = r("exchanged")
    deal = np.array([q.permutation(y) for y in youth])
    A = {"own": plan(D), "own small": plan(D[:SMALL]), "random": plan(T.collect(youth, TRIES, "random", r("random"))), "frozen": plan(T.collect(youth, TRIES, r=r("own"), frozen=SMALL)),
         "exchanged": plan(T.collect(deal, TRIES, r=r("own"))), "own, adapting": T.Neighbours(T.filled(D)), "everything": T.portfolio(np.minimum(youth, T.CAP))}
    A["elimination"], used = T.elimination(youth, n * TRIES)
    A["elimination small"], few = T.elimination(youth, SMALL * TRIES)
    cost = dict.fromkeys(A, n * TRIES) | {"own small": SMALL * TRIES, "everything": youth.size, "elimination": used, "elimination small": few}
    return A, cost


def digest(*A):
    import hashlib
    return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in A)).hexdigest()[:16]


def youth(seed):
    """36 new targets of each made-up kind, all rules measured once"""
    for k in T.HOME:
        stock(k, seed, 36, 0, 0)


def judge(seed, youth_tag="", exam_seed=2000, tag="", kinds=(*T.HOME, *T.AWAY), save=True):
    """Examination of the arms of one youth on new targets of familiar and of unfamiliar kinds -> tryouts_{seed}.json"""
    t0, Y = time.process_time(), np.concatenate([load(k, seed, youth_tag)[0] for k in T.HOME])
    Y = Y[E.S.rng("tryouts", "order", seed).permutation(len(Y))[:3 * SMALL]]
    A, cost = arms(Y, seed)
    R = T.rules()
    A |= {"no experience: random": lambda i: at_random(i, seed), "no experience: usual list": T.person(R), "no experience: Gaussian process": T.Alone(R)}
    out = {"seed": seed, "youth": digest(Y), "exam_seed": exam_seed, "trainings": cost, "arms": {}, "plans": {k: [int(x) for x in a.order] for k, a in A.items() if isinstance(a, T.Fixed)}, "exam": {}}
    for k in kinds:
        s, t = load(k, exam_seed, tag)
        out["exam"][k] = {"targets": len(s), "outcomes": digest(s, t)}
        for a, w in A.items():
            out["arms"].setdefault(a, {})[k] = look(w, s, t)
    out["cpu_s"] = round(time.process_time() - t0, 1)
    if save:                                                                                 # no scores are printed: registered runs are read when all are there
        M.save(f"tryouts_{seed}", out)
        print("tryouts", seed, "saved", out["cpu_s"], "cpu s", flush=True)
    return out


def report(out, home=T.HOME):
    for a, x in out["arms"].items():
        f = lambda K: [round(float(np.mean([np.mean(x[k][str(m)]) for k in K if k in x])), 3) for m in MARKS]
        print(a.ljust(34), "familiar", f(home), "unfamiliar", f([k for k in x if k not in home]), {k: round(float(np.mean([np.mean(x[k][str(m)]) for m in (1, 2, 4, 8)])), 3) for k in x if k not in home}, flush=True)
