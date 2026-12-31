"""Does learning go on after a single early discovery? (results/swm3/v3cpu/DESIGN_AGES.md; R000111/F164) A history: PAST problems of 96 paid labels, then ASKED problems. After the fourth problem it forks:
  four      the language learned from the first four problems, frozen ever after
  longer    the same four problems, four times the steps (equal work with the next two)
  replay    sixteen problems, but only the first four laws, each in four draws (equal labels, equal work)
  sixteen   sixteen different laws
  plain     no language: the columns as they are
All arms answer the same asked problems with the same rows, labels, search draws, number of theories and readout; no arm learns a trust
  ages.py common SALT DIR PART PARTS         six conventional parts and plain columns on every asked problem
  ages.py school SALT DIR                    languages, one after another, skipped when there or held by another process
  ages.py ask SALT DIR PART PARTS
  ages.py read DIR SALT
Labels of the asked rows are used by ``read`` alone"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import ttest_1samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import growth as GR                                                                          # noqa: E402
import one_life as OL                                                                        # noqa: E402
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, direct as DI, formulas as FM, pins, revise as RV      # noqa: E402

HISTORIES, PAST, FEW, ASKED, PAID, AT, ROUNDS, ROWS = 16, 16, 4, 12, 96, (16, 32, 64), 4, 512
SCHOOLS, ARMS = ("four", "longer", "replay", "sixteen"), ("plain", "four", "longer", "replay", "sixteen")


def history(salt, h):
    """-> names of the past, names asked"""
    names = S.rng("v3 ages", salt, h).permutation(list(OL.sources())).tolist()
    return names[:PAST], names[PAST:PAST + ASKED]


def problem(salt, h, n, draw):
    """-> U labelled rows then asked rows, in units of the first 256 rows, y paid, k; labels of the asked rows apart"""
    X, y, k = FM.problem(n, (salt, "ages", h, draw), rows=1024, law=OL.sources()[n], cuts="varied")[:3]
    U = BK.unit(X)
    return np.concatenate([U[:PAID], U[512:512 + ROWS]]), y[:PAID], k, y[512:512 + ROWS]


def lived(salt, h, arm):
    """What a school is held on: {name: (rows, paid labels, k)}"""
    past = history(salt, h)[0]
    J = [(n, 0) for n in past] if arm == "sixteen" else [(n, i) for i in range(PAST // FEW if arm == "replay" else 1) for n in past[:FEW]]
    return {f"{n} {i}": (lambda p: (p[0][:PAID], p[1], p[2]))(problem(salt, h, n, i)) for n, i in J}


def school(salt, d):
    os.makedirs(d, exist_ok=True)
    for h in range(HISTORIES):
        for arm in SCHOOLS:
            f, lock = GR.file(d, "language", arm, h), os.path.join(d, f"lock-{arm}-{h}")
            if os.path.exists(f):
                continue
            try:
                os.mkdir(lock)
            except FileExistsError:
                continue

            def make():
                z, P = time.process_time(), lived(salt, h, arm)
                G, said = DI.learned(P, rounds=ROUNDS * (PAST // FEW if arm == "longer" else 1), seed=h)
                return G, float(np.mean([q[1] for q in said.values()])), sum(len(v[1]) for v in P.values()), time.process_time() - z
            GR.kept(f, make)
            print(arm, h, "done", flush=True)


def asked(salt):
    return [(h, j, n) for h in range(HISTORIES) for j, n in enumerate(history(salt, h)[1])]


def common(salt, d, part, parts):
    os.makedirs(d, exist_ok=True)
    for h, j, n in asked(salt)[int(part)::int(parts)]:
        def make():
            U, y, k, _ = problem(salt, h, n, 0)
            return {("six", m): BK.ordinary(U, y, k, m, U[PAID:]).astype(np.float32) for m in AT} | {("plain", m): OL.spoken(CH.line(), U, y, k, m, 100 * h + j)[:, PAID - m:] for m in AT}
        GR.kept(GR.file(d, "common", h, j), make)
        print("common", h, j, flush=True)


def ask(salt, d, part, parts):
    for h, j, n in asked(salt)[int(part)::int(parts)]:
        L = {a: GR.file(d, "language", a, h) for a in SCHOOLS}
        while not all(map(os.path.exists, L.values())):
            time.sleep(20)

        def make():
            U, y, k, _ = problem(salt, h, n, 0)
            return {(a, m): OL.spoken(torch.load(f, weights_only=False)[0], U, y, k, m, 100 * h + j)[:, PAID - m:] for a, f in L.items() for m in AT}
        GR.kept(GR.file(d, "ask", h, j), make)
        print("ask", h, j, flush=True)


def judged(E):
    """E {arm: [histories, labels]} mean losses -> registered statements; growth needs all four of G"""
    say = lambda v: [round(float(x), 4) for x in RV.interval(v)]
    G = {f"{q} at {m}": E[b][:, AT.index(m)] - E["sixteen"][:, AT.index(m)] for q, b in (("G1 sixteen laws over the first four, frozen", "four"), ("G2 sixteen laws over the first four again and again", "replay")) for m in (16, 32)}
    p = {q: float(ttest_1samp(v, 0).pvalue) if np.ptp(v) > 0 else 1. for q, v in G.items()}
    holm, worst = {}, 0.
    for i, q in enumerate(sorted(p, key=p.get)):
        worst = max(worst, min(1., p[q] * (len(p) - i)))
        holm[q] = round(worst, 4)
    R = {q: {"interval": say(v), "chance after Holm": holm[q], "holds": bool(v.mean() > 0 and holm[q] < .05), "more than .02 excluded": say(v)[2] < .02, "histories ahead": f"{int((v > 0).sum())} of {len(v)}"} for q, v in G.items()}
    return {"growth": all(r["holds"] for r in R.values()), "registered": R, "S the step: four laws over plain columns": {str(m): say(E["plain"][:, i] - E["four"][:, i]) for i, m in enumerate(AT)}}


def read(d, salt):
    nll, R = lambda P, y: float(-np.log(np.maximum(P[np.arange(ROWS), y], 1e-4)).mean()), {}
    for h, j, n in asked(salt):
        P = torch.load(GR.file(d, "common", h, j), weights_only=False) | torch.load(GR.file(d, "ask", h, j), weights_only=False)
        y = problem(salt, h, n, 0)[3]
        for m in AT:
            six = P["six", m].astype(float).mean(0)
            R["conventional", h, j, m] = R["beside conventional", "conventional", h, j, m] = nll(six, y)
            for a in ARMS:
                own = P[a, m].astype(float)[:2].mean(0)                                      # half plain, half mended theories
                R[a, h, j, m], R["beside conventional", a, h, j, m] = nll(own, y), nll((own + six) / 2, y)
    E = {a: np.array([[np.mean([R[a, h, j, m] for j in range(ASKED)]) for m in AT] for h in range(HISTORIES)]) for a in (*ARMS, "conventional")}
    B = {a: np.array([[np.mean([R["beside conventional", a, h, j, m] for j in range(ASKED)]) for m in AT] for h in range(HISTORIES)]) for a in ARMS}
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, i])] for i, m in enumerate(AT)}
    pairs = [("sixteen", "four"), ("sixteen", "replay"), ("sixteen", "longer"), ("replay", "four"), ("longer", "four"), ("sixteen", "plain"), ("four", "plain")]
    L = {a: [torch.load(GR.file(d, "language", a, h), weights_only=False) for h in range(HISTORIES)] for a in SCHOOLS}
    return {"histories": HISTORIES, "asked problems": HISTORIES * ASKED, "labels": AT, **judged(E), "loss": {a: np.round(v.mean(0), 4).tolist() for a, v in E.items()}, "over": {f"{a} over {b}": say(E[b] - E[a]) for a, b in pairs} | {f"{a} over conventional": say(E["conventional"] - E[a]) for a in ARMS},
            "beside the conventional learner, half and half": {"loss": {a: np.round(v.mean(0), 4).tolist() for a, v in B.items()}, "over": {f"{a} over {b}": say(B[b] - B[a]) for a, b in pairs}},
            "by history, sixteen over four": np.round(E["four"] - E["sixteen"], 4).tolist(), "labels paid for a language": {a: int(np.mean([v[2] for v in L[a]])) for a in L}, "minutes for a language": {a: round(float(np.mean([v[3] for v in L[a]])) / 60, 1) for a in L}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps(read(*a[1:]) | {"receipt": receipt}, indent=1))
    else:
        {"common": common, "school": school, "ask": ask}[a[0]](*a[1:])
