"""One life, nothing given beforehand, every label counted (results/swm3/v3cpu/DESIGN_ONE_LIFE.md). LONG (8) problems from many sources come one after another; after the fourth the learner goes to school with what it paid for; each brings PAID labels and is forecast from the first 16, 32, 64 of them before the others are read. What is learned (a shared language, trust in parts) is learned from these paid labels and from nothing else.
Lives come in mirrored pairs: the same problems in the opposite order, so that every law is met early in one life and late in the other
  one_life.py common SALT DIR PART PARTS [PAIRS]      what does not hang on a life: six conventional parts, plain columns
  one_life.py live SALT DIR PAIR WAY KIND     KIND own (school on the problems of the life) or alien (school on as many functions no book holds); WAY 0 or 1 (mirrored)
  one_life.py read DIR SALT [PAIRS]          PAIRS below 4 for practice only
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
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, correction as CO, direct as DI, formulas as FM, laws as LA, mend as ME, pins, revise as RV      # noqa: E402

PAID, AT, ROUNDS, ASK, MOST = 96, (16, 32, 64), 4, 512, 48
PAIRS, LONG, SCHOOLS = {"long": (4, 28, (4, 8, 16)), "short": (14, 8, (4,))}[os.environ.get("ONE_LIFE", "short")]      # "long" was the first shape, used for the practice pair "trial" only
PARTS = ("theory", "mended", "free")
ARMS = {"own": ("own", (0, 1, 2)), "line": ("line", (0, 1, 2)), "alien": ("alien", (0, 1, 2)), "conventional": (None, ()), "own, theory alone": ("own", (0,)), "own, never summed": ("own", (0, 2)), "line, theory alone": ("line", (0,))}


def sources():
    """One law of every ordering in both lists -> {name: (inputs, function)}"""
    fam = FM.families()
    return {n: FM.F[n] for n in FM.F if fam[n] == n} | {n: LA.L[n] for n in LA.fresh()}


def streams(salt):
    """-> [names of a pair in the order of its first life]"""
    names = S.rng("v3 one life", salt).permutation(list(sources())).tolist()
    return [names[i * LONG:(i + 1) * LONG] for i in range(PAIRS)]


def problem(salt, n, kind="own"):
    """-> U labelled rows then asked rows, in units of the first 256 rows, y paid, k; the labels of the asked rows apart"""
    law = sources()[n]
    if kind == "alien":
        law = law[0], FM.alien(law[0], (salt, n))
    X, y, k = FM.problem(f"alien {n}" if kind == "alien" else n, (salt, "one life"), rows=1024, law=law, cuts="varied")[:3]
    U = BK.unit(X)
    return np.concatenate([U[:PAID], U[512:512 + ASK]]), y[:PAID], k, y[512:512 + ASK]


def spoken(G, U, y, k, n, seed):
    """Chances at all rows after the first n, from the first n labels: theories of language G, the same with their own error, free functions on the columns they name -> [3, rows, k]"""
    M = CH.Chains(G, U[:n], y[:n], k, seed=seed)
    P, _ = ME.forecasts(*CO.theories(M, M.search(), U[:n], U[n:], MOST), U[:n], U[n:], y[:n], k)
    return np.stack([P[q] for q in PARTS]).astype(np.float32)


def common(salt, d, part, parts, pairs=PAIRS):
    os.makedirs(d, exist_ok=True)
    for j, n in [(j, n) for j, n in enumerate(sum(streams(salt)[:int(pairs)], []))][int(part)::int(parts)]:
        def make():
            U, y, k, _ = problem(salt, n)
            return {("six", m): BK.ordinary(U, y, k, m, U[m:]).astype(np.float32) for m in AT} | {("line", m): spoken(CH.line(), U, y, k, m, j) for m in AT}
        GR.kept(GR.file(d, "common", j), make)
        print("common", j, flush=True)


def live(salt, d, pair, way, kind):
    os.makedirs(d, exist_ok=True)
    pair, way = int(pair), int(way)
    order, G, held, out = streams(salt)[pair][::-1 if way else 1], None, {}, {}
    for t, n in enumerate(order):
        if t in SCHOOLS:
            z = time.process_time()
            G, said = DI.learned(held, rounds=ROUNDS, seed=t)                                 # from nothing each time: a carried state is worth nothing (V72, V107)
            out["school", t] = G, float(np.mean([q[1] for q in said.values()])), time.process_time() - z
        U, y, k, _ = problem(salt, n)
        if G is not None:
            for m in AT:
                out[n, m] = spoken(G, U, y, k, m, t)
        out[n, "position"] = t
        V = (U, y, k) if kind == "own" else problem(salt, n, "alien")[:3]                    # only now the paid labels go to the memory
        held[n] = V[0][:PAID], V[1], V[2]
        print(kind, pair, way, t, flush=True)
    torch.save(out, GR.file(d, "life", kind, pair, way))


def trusted(parts, y_paid, trust, m):
    """parts [forecasters, rows after the first m, k] -> the mixture on the asked rows by the trust there is; then the trust learns from the paid rows that come after m"""
    late = PAID - m
    P = trust.mix(m, parts[:, late:])
    trust.note(m, parts[:, :late], y_paid[m:])
    return P


def read(d, salt, pairs=PAIRS):
    L = streams(salt)[:int(pairs)]
    index = {n: j for j, n in enumerate(sum(L, []))}
    C = {n: torch.load(GR.file(d, "common", j), weights_only=False) for n, j in index.items()}
    Y = {n: problem(salt, n)[1::2] for n in index}                                           # paid labels, labels of the asked rows
    nll = lambda P, y: float(-np.log(np.maximum(P[np.arange(ASK), y], 1e-4)).mean())
    loss = {}
    for p, names in enumerate(L):
        for way in (0, 1):
            R = {q: torch.load(GR.file(d, "life", q, p, way), weights_only=False) for q in ("own", "alien")}
            T = {q: BK.Trust() for q in ARMS}
            for t, n in enumerate(names[::-1] if way else names):
                assert R["own"][n, "position"] == t
                for m in AT:
                    O, late = C[n]["six", m].astype(float), PAID - m
                    O = np.concatenate([O, BK.soft(O.mean(0))[None]])
                    for q, (speech, which) in ARMS.items():
                        part = None if speech is None else (C[n]["line", m] if speech == "line" or t < SCHOOLS[0] else R[speech][n, m]).astype(float)[list(which)]
                        if part is not None and len(which) == 3:
                            loss[f"{q}, alone", n, way, m] = nll(part[:2, late:].mean(0), Y[n][1])      # half plain, half mended: no trust, no conventional part
                        loss[q, n, way, m] = nll(trusted(O if part is None else np.concatenate([O, part, BK.soft(part.mean(0))[None]]), Y[n][0], T[q], m), Y[n][1])
    names = sum(L, [])
    late = {n: (index[n] % LONG) >= LONG // 2 for n in names}                                 # in the first life of its pair this law comes in the second half
    get = lambda q, when: np.array([[loss[q, n, int(late[n]) if when == "early" else 1 - int(late[n]), m] for m in AT] for n in names])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT)}
    one = lambda v: [round(float(x), 4) for x in RV.interval(v)]
    E = {(q, w): get(q, w) for q in [*ARMS, *[f"{a}, alone" for a in ("own", "line", "alien")]] for w in ("early", "late")}
    lead = lambda a, b, w: E[b, w] - E[a, w]
    few = lambda v: v[:, 1:].mean(1)                                                         # mean of 32 and 64 labels
    reg = {"O1 late in a life: own over plain columns": few(lead("own", "line", "late")), "O2 the same law with the same labels, own late over own early": few(E["own", "early"] - E["own", "late"]),
           "O3 late in a life: own over alien": few(lead("own", "alien", "late")), "O4 late in a life: own over conventional": few(lead("own", "conventional", "late")),
           "O5 this lead grows with the labels, 16 to 64": lead("own", "conventional", "late")[:, -1] - lead("own", "conventional", "late")[:, 0],
           "O6 late, most labels: own over its theories alone": lead("own", "own, theory alone", "late")[:, -1], "O7 late, most labels: own over the same parts never summed": lead("own", "own, never summed", "late")[:, -1]}
    odds, holm, worst = {q: float(ttest_1samp(v, 0).pvalue) if np.ptp(v) > 0 else 1. for q, v in reg.items()}, {}, 0.
    for i, q in enumerate(sorted(odds, key=odds.get)):
        worst = max(worst, min(1., odds[q] * (len(odds) - i)))
        holm[q] = round(worst, 4)
    pos = lambda q, w: (index[q] % LONG) if w == 0 else LONG - 1 - (index[q] % LONG)
    curve = {f"{a} to {b}": {m: round(float(np.mean([loss["line", n, w, m] - loss["own", n, w, m] for n in names for w in (0, 1) if a <= pos(n, w) < b])), 4) for m in AT} for a, b in zip((0, *SCHOOLS), (*SCHOOLS, LONG))}
    return {"laws": len(names), "labels": AT, "paid a problem": PAID, "registered": {q: {"interval": one(v), "holds": one(v)[1] > 0, "median": round(float(np.median(v)), 4), "laws ahead": f"{int((v > 0).sum())} of {len(v)}", "chance after Holm": holm[q]} for q, v in reg.items()},
            "loss": {f"{q}, {w}": np.round(v.mean(0), 4).tolist() for (q, w), v in E.items()}, "over": {f"{a} over {b}, {w}": say(lead(a, b, w)) for w in ("early", "late") for a, b in (("own", "line"), ("own", "alien"), ("own", "conventional"), ("line", "conventional"), ("own, alone", "line, alone"), ("own, alone", "alien, alone"), ("own", "own, theory alone"), ("own", "own, never summed"), ("line", "line, theory alone"))},
            "late over early": {q: say(E[q, "early"] - E[q, "late"]) for q in ARMS}, "own over plain columns by position in the life": curve}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps(read(*a[1:]) | {"receipt": receipt}, indent=1))
    else:
        {"common": common, "live": live}[a[0]](*a[1:])
