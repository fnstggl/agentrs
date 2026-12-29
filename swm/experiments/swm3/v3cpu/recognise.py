"""Is it the word or finding its place? (results/swm3/v3cpu/DESIGN_RECOGNISE.md): recognise.py run SALT OUT.jsonl WORLD ... ; recognise.py read OUT.jsonl ...     world = stream (mod 6), problem (div 6)"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import ripen as RP                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import lives as LI, pins, practice as PR, recognise as RC, revise as RV, ripen as RI, sharpen as SH, swap   # noqa: E402

BANKS = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "WORDS_V6.npz")
AT, ARMS, SIDES = (8, 16, 32, 64, 128, 1024), ("old", "wide", "averaged", "learned judge", "told inputs", "told inputs and word"), {"wave/length": ("wave", "length"), "angle/nearer": ("angle", "nearer")}


def world(salt, w):
    z, (t, s) = np.load(BANKS), RP.STREAMS[w % 6]
    at = [i for i, q in enumerate(z["kin"]) if tuple(q[2:]) == (s, t)]
    ops = sorted({str(z["names"][i]) for i in at})
    op, model = ops[(w // 6) % len(ops)], PR.load(f"rel.learned.{t}")
    (X, y, k), made = RI.problem(("v3 recognise", salt, w), op, E.HELD_FAM)
    X = np.clip((X - X[:8].mean(0)) / (X[:8].std(0, ddof=1) + 1e-6), -8, 8).astype(np.float32)
    A, a = X[SH.ROWS:], y[SH.ROWS:]
    banks = {"ripe": ({i: (lambda u, v, i=i: swap.read(z["tables"][1, i], u, v)) for i in at}, {i: str(z["names"][i]) for i in at}), "true": ({o: LI.UNKNOWN[o] for o in ops}, {o: o for o in ops})}
    unit = {b: {m: RC.units(f) for m, f in W.items()} for b, (W, _) in banks.items()}
    true = {frozenset(p) for p in made}
    share = lambda q: len({frozenset(p) for _, p in q} & true) / len(true)
    cell = lambda p: round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)
    loss, right, miss = {"raw": {}}, {}, {}
    for n in AT:
        Y = y[:n]
        loss["raw"][str(n)] = cell(SH.readout(X[:n], Y, k, A))
        for b, (W, stands) in banks.items():
            cols = lambda q: np.stack([RC.columns(W[m], X, [p], unit[b][m])[0].numpy() for m, p in q], 1)
            memo = {}

            def ask(q):
                q = tuple(q)
                if q not in memo:
                    V = np.c_[cols(q), X]
                    memo[q] = SH.readout(V[:n], Y, k, V[SH.ROWS:])
                return memo[q]
            C, l, Z = RC.candidates(W, X[:n], Y, k)
            T, tl, _ = RC.candidates(W, X[:n], Y, k, places=made, keep=10 ** 6)                  # all of them: the right word need not be among the 24 best
            told = [q for q in T if all(stands[m] == op for m, _ in q)]
            old = tuple(RI.explain(W, X[:n], Y, k, rows=min(n, 192))[0])
            j = RC.judged(model, Z, Y, k)
            mix = lambda e, m: sum(v * ask(C[i]) for v, i in zip(*RC.weights(e, m)[::-1]) if v)
            got = {"old": ask(old), "wide": ask(C[0]), "averaged": mix(l, n), "learned judge": mix(j, min(n, 64)), "told inputs": ask(T[0]), "told inputs and word": ask(told[0])}
            for q, p in got.items():
                loss.setdefault(f"{b}: {q}", {})[str(n)] = cell(p)
            right.setdefault(b, {})[str(n)] = {"old": share(old), "wide": share(C[0]), "learned judge": share(C[int(j.argmin())]), "in the 24": max(share(q) for q in C)}
            mine, best = (RC.score(W, q, X[:n], Y, k) for q in (old, T[0]))
            J = RC.judged(model, np.stack([cols(old)[:n], cols(T[0])[:n]]), Y, k)
            miss.setdefault(b, {})[str(n)] = {"missed": share(old) < 1, "truth ahead": bool(share(old) < 1 and best < mine - 1e-6), "truth ahead, learned judge": bool(share(old) < 1 and J[1] < J[0] - 1e-6), "evidence": [round(mine, 4), round(best, 4)]}
    return dict(world=w, op=op, d=int(X.shape[1]), k=int(k), loss=loss, right=right, miss=miss)


def read(*files):
    R = sorted((r for f in files for r in map(json.loads, open(f))), key=lambda r: r["world"])
    W = np.array([r["world"] for r in R])
    assert len(set(W)) == len(W)
    s, ops = W % 6, np.array([r["op"] for r in R])
    tr = np.array([RP.STREAMS[i][0] for i in s])
    L = {a: np.array([[r["loss"][a][str(n)] for n in AT] for r in R]) for a in R[0]["loss"]}

    def I(d, on):
        by = {q: d[on & (s == q)].mean() for q in sorted(set(s[on]))}
        t = {q: tr[s == q][0] for q in by}
        return {"streams": RV.interval(list(by.values())), "trainings": RV.interval([np.mean([v for q, v in by.items() if t[q] == u]) for u in sorted(set(t.values()))])}
    parts = {"all": np.ones(len(R), bool), **{q: np.isin(ops, v) for q, v in SIDES.items()}}
    out = {"problems": {q: int(v.sum()) for q, v in parts.items()}, "loss": {q: {a: dict(zip(map(str, AT), v[on].mean(0).round(4).tolist())) for a, v in L.items()} for q, on in parts.items()}}
    out["right inputs"] = {q: {b: {str(n): {a: round(float(np.mean([r["right"][b][str(n)][a] for r, o in zip(R, on) if o])), 3) for a in R[0]["right"][b]["8"]} for n in AT} for b in ("ripe", "true")} for q, on in parts.items()}
    out["misses, those in which the truth was ahead, ahead for the learned judge"] = {q: {b: {str(n): [int(sum(r["miss"][b][str(n)][v] for r, o in zip(R, on) if o)) for v in ("missed", "truth ahead", "truth ahead, learned judge")] for n in AT} for b in ("ripe", "true")} for q, on in parts.items()}
    pairs = (("wide", "old"), ("averaged", "wide"), ("averaged", "old"), ("learned judge", "averaged"), ("told inputs", "old"), ("told inputs", "averaged"), ("told inputs and word", "told inputs"))
    for b in ("ripe", "true"):
        out[b] = {q: {f"{x} over {y_}": {str(n): I(L[f"{b}: {y_}"][:, i] - L[f"{b}: {x}"][:, i], on) for i, n in enumerate(AT)} for x, y_ in pairs} for q, on in parts.items()}
    g = lambda q, c, n: out["ripe"][q][c][str(n)]["streams"]
    m = out["misses, those in which the truth was ahead, ahead for the learned judge"]["all"]["ripe"]
    both = lambda q, c, n: out["ripe"][q][c][str(n)].values()
    room = g("angle/nearer", "told inputs over old", 1024)
    out["verdicts"] = {"W the word, angle/nearer at 1024": "SUPPORTED" if room[2] < .02 else "UNSUPPORTED" if room[1] > 0 else "INCONCLUSIVE", "S search, 128 or 1024": any(g("all", "wide over old", n)[1] > 0 for n in (128, 1024)),
                       "misranking in more than half of the misses at 32": m["32"][1] < .5 * m["32"][0], "averaging helps at 32": min(v[1] for v in both("all", "averaged over wide", 32)) > 0,
                       "the score was at fault at 32": min(v[1] for v in both("all", "learned judge over averaged", 32)) > 0, "told inputs help at 32": min(v[1] for v in both("all", "told inputs over old", 32)) > 0}
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "run":
        with open(sys.argv[3], "a") as h:
            for w in map(int, sys.argv[4:]):
                h.write(json.dumps(world(sys.argv[2], w)) + "\n")
                h.flush()
    else:
        print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
