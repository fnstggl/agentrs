"""Does research on real training improve itself from generation to generation? (PREREG_HEIRS.md, after V39 and V40)

A youth of 144 made-up targets is cut into four parts of 36. In every generation somebody chooses 16 of 256 update rules per target (576 trainings), and a FRESH learner that knows nothing else learns
its list of rules from exactly these outcomes. Learners of one generation differ only in who chose their experiments; the learner stands for the worth of the chooser.

  random choice      nobody knows anything (I0)
  frozen ancestor    chooses by what the first, random part taught (I1), in every generation
  descendant         chooses by all outcomes of its own line so far; each part was chosen by the generation before (I1, I2, I3)
  equal ancestor     the frozen ancestor's line with as many trainings: its later parts were chosen by I1 and it knows all of them
  random experience  knows as many trainings as the descendant, all chosen at random
  told               knows the outcomes of ALL rules on the earlier parts (is there anything left to gain?)
All outcomes are stored (tryouts.youth), so every youth is lived in many orders; the unit stays the youth."""
import time

import numpy as np

import tryouts as Y
from swm2.investigation import episodes as E
from swm2.investigation import meta as M
from swm2.investigation import trials as T

PARTS, TRIES, SEEN = 4, 16, ("1", "2", "4", "8")


def choose(part, known, r, tries=TRIES):
    """Experiments on the targets of one part, chosen by fixed knowledge (records of earlier targets; None: at random). The rule of ``trials.collect``, frozen during the part."""
    out = []
    if known is not None:
        m, n, _, _, v = T.effects(known)
    for y in part:
        ix = np.sort(r.permutation(T.C)[:tries] if known is None else np.argsort(m + np.sqrt(v / (n + 1.0)) * r.normal(size=T.C))[:tries])
        out.append((ix, np.minimum(y[ix], T.CAP)))
    return out


def line(youth, r):
    """-> per generation 1 .. 3 {chooser: records its learner gets}"""
    P = np.array_split(youth, PARTS)
    first = choose(P[0], None, r)
    own, old, any_, out = list(first), list(first), list(first), []
    for g in range(1, PARTS):
        row = {"random choice": choose(P[g], None, r), "frozen ancestor": choose(P[g], first, r), "descendant": choose(P[g], own, r), "equal ancestor": choose(P[g], old, r),
               "random experience": choose(P[g], any_, r), "told": choose(P[g], [(np.arange(T.C), np.minimum(y, T.CAP)) for y in np.concatenate(P[:g])], r)}
        own, old, any_ = own + row["descendant"], old + row["frozen ancestor"], any_ + row["random choice"]
        out.append(row)
    return out


def run(seed, orders=40, exam_seed=2000, kinds=T.AWAY, youth_tag=""):
    """-> heirs_{seed}.json: regret per target of unfamiliar kinds (mean after 1, 2, 4, 8 experiments and over the orders) for every chooser and generation"""
    t0, S = time.process_time(), np.concatenate([Y.load(k, seed, youth_tag)[0] for k in T.HOME])
    exam, sums = {k: Y.load(k, exam_seed) for k in kinds}, {}
    for o in range(orders):
        r = E.S.rng("heirs", seed, o)
        for g, row in enumerate(line(S[r.permutation(len(S))], r), 1):
            for who, D in row.items():
                plan = T.portfolio(T.filled(D, seed=o))
                v = {k: np.mean([Y.look(plan, *x)[m] for m in SEEN], 0) for k, x in exam.items()}
                a = sums.setdefault(who, {}).setdefault(str(g), {k: 0.0 for k in kinds})
                for k in kinds:
                    a[k] = a[k] + v[k] / orders
    out = {"seed": seed, "orders": orders, "exam_seed": exam_seed, "youth": Y.digest(S), "exam": {k: {"targets": len(x[0]), "outcomes": Y.digest(*x)} for k, x in exam.items()}, "parts": PARTS, "tries": TRIES,
           "regret": {w: {g: {k: np.round(v, 5).tolist() for k, v in a.items()} for g, a in x.items()} for w, x in sums.items()}, "cpu_s": round(time.process_time() - t0, 1)}
    M.save(f"heirs_{seed}", out)
    print("heirs", seed, "saved", out["cpu_s"], "cpu s", flush=True)                         # no scores: registered runs are read when all are there
    return out
