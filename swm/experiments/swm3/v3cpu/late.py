"""Words that go on learning in the problem at hand (results/swm3/v3cpu/DESIGN_LATE.md): late.py run OUT.jsonl SALT DIR STREAM ...; late.py read OUT.jsonl DIR; late.py ponder OUT.jsonl SALT DIR STREAM ...; late.py pondered OUT.jsonl DIR"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import founder as FO                                                                         # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import born as BO, deep as DE, fast as FA, lives as LI, pins, recognise as RC, revise as RV, ripen as RI, sharpen as SH, unitbelief as UB   # noqa: E402

N = SH.ROWS


def moved(T, p, Z, y, k, seed, steps=240, lr=2e-3, blank=False):
    """Two tables at two pairs of inputs, each with a correction of its own (one if it is the same table) -> quantities of all rows, kept-back loss before and after"""
    x, t = torch.as_tensor(np.asarray(Z), dtype=torch.float32), torch.as_tensor(np.asarray(y[:N])).long()
    W = {id(q): BO.Word(seed + i) if blank else DE.Moved(q, seed + i) for i, q in enumerate(T)}
    w = [W[id(q)] for q in T]
    see = lambda: BO._see(w, p, x).detach().numpy()
    a, old = BO.held(w, p, x[:N], t, k), see()
    BO.fit(w, p, x[:N], t, k, steps, lr if not blank else 5e-3, seed)
    b = BO.held(w, p, x[:N], t, k)
    return (see() if b < a or blank else old), round(a, 4), round(b, 4)


def run(salt, folder, s, tests):
    F = FO.operations(salt, s)
    LI.UNKNOWN.update(F)
    ops, own = list(F), FO.words(folder, s, "after 16")
    T, true, out = {m: DE.table(w) for m, w in own.items()}, {o: DE.table(f) for o, f in F.items()}, []
    for t in tests:
        op, t0 = ops[t % 2], time.time()
        (X, y, k), made = FO.raw_problem(("v3 founder", salt, s, "test", t), op, E.HELD_FAM)
        Z, a, loss, kept = UB.seen(X, N), y[N:], {}, {}
        cell = lambda V: [round(float(-np.log(np.maximum(r(np.c_[V, Z].astype(np.float32)[:N], y[:N], k, np.c_[V, Z].astype(np.float32)[N:])[np.arange(len(a)), a], 1e-4)).mean()), 4) for r in (SH.readout, FO.strong)]
        found = {}
        for name, tables in (("own", T), ("true", true)):
            words = {m: (lambda u, v, q=q: FO.swap.read(q, u, v)) for m, q in tables.items()}
            unit = {m: RC.units(w) for m, w in words.items()}
            q, _ = FA.explain(words, Z, y, k, rows=256, units=unit)
            loss[name] = cell(np.stack([RC.columns(words[m], Z, [p], unit[m])[0].numpy() for m, p in q], 1))
            found[name] = q
            V, *kept[name] = moved([tables[m] for m, _ in q], tuple(p for _, p in q), Z, y, k, 10 * s + t)
            loss[f"{name}, moved"] = cell(V)
        told = tuple(map(tuple, made))
        q = min(((m, n, a_, b_) for m in T for n in T for a_ in (told[0], told[0][::-1]) for b_ in (told[1], told[1][::-1])),
                key=lambda v: RC.score({m: (lambda u, w, q=q: FO.swap.read(q, u, w)) for m, q in T.items()}, ((v[0], v[2]), (v[1], v[3])), Z[:256], y[:256], k))
        V, *kept["told"] = moved([T[q[0]], T[q[1]]], (q[2], q[3]), Z, y, k, 10 * s + t)
        loss["own, places told, moved"] = cell(V)
        one = np.zeros(1)
        V, *kept["blank"] = moved([one, one], tuple(p for _, p in found["own"]), Z, y, k, 10 * s + t, blank=True)
        loss["blank"] = cell(V)
        out.append(dict(stream=s, test=t, op=op, loss=loss, kept=kept, right=len({frozenset(p) for _, p in found["own"]} & {frozenset(p) for p in made}) / 2, seconds=round(time.time() - t0)))
    return out


def ponder(salt, folder, s, tests=range(8), steps=(800, 3200)):
    """The words after 16 problems and the 16 problems themselves, nothing new: do further steps bring them nearer to the operations?"""
    F = FO.operations(salt, s)
    LI.UNKNOWN.update(F)
    ops = list(F)
    T = {m: DE.table(w) for m, w in FO.words(folder, s, "after 16").items()}
    kin = [(*FO.lived(FO.raw_problem(("v3 founder", salt, s, "live", i), o, E.TRAIN_FAM)), None) for i, o in enumerate(FO.order(salt, s, ops))]
    W, out, log = {0: {m: DE.Moved(t, 100 * s + i) for i, (m, t) in enumerate(T.items())}}, [], {}
    seconds = {}
    for n in steps:
        t0 = time.process_time()
        at = [(X, y, k, FA.explain(W[0], X, y, k, 512)[0]) for X, y, k, _ in kin]
        used = {m for *_, q in at for m, _ in q}
        w, l1 = RI.ripen({m: v for m, v in W[0].items() if m in used}, at, n // 2, seed=s)
        at = [(X, y, k, FA.explain(w, X, y, k, 512)[0]) for X, y, k, _ in kin]
        used = {m for *_, q in at for m, _ in q}
        W[n], l2 = RI.ripen({m: v for m, v in w.items() if m in used}, at, n - n // 2, seed=s + 1)
        log[n], seconds[n] = [l1[0], min(l1), l2[0], min(l2)], round(time.process_time() - t0)
    arms = {**{str(n): {m: DE.table(v) for m, v in w.items()} for n, w in W.items()}, "true": {o: DE.table(f) for o, f in F.items()}}
    for t in tests:
        (X, y, k), made = FO.raw_problem(("v3 founder", salt, s, "test", t), ops[t % 2], E.HELD_FAM)
        a, loss = y[N:], {}
        for n in (128, N):
            Z = UB.seen(X, n)
            for name, tables in arms.items():
                words = {m: (lambda u, v, q=q: FO.swap.read(q, u, v)) for m, q in tables.items()}
                unit = {m: RC.units(w) for m, w in words.items()}
                q, _ = FA.explain(words, Z, y, k, rows=min(n, 256), units=unit)
                V = np.c_[np.stack([RC.columns(words[m], Z, [p], unit[m])[0].numpy() for m, p in q], 1), Z].astype(np.float32)
                loss.setdefault(name, {})[str(n)] = round(float(-np.log(np.maximum(SH.readout(V[:n], y[:n], k, V[N:])[np.arange(len(a)), a], 1e-4)).mean()), 4)
        out.append(dict(op=ops[t % 2], loss=loss))
    return dict(stream=s, tests=out, kept=log, seconds=seconds)


def pondered(f, folder):
    R = [json.loads(q) for q in open(f)]
    v = lambda q, n: np.array([np.mean([t["loss"][q][n] for t in r["tests"]]) for r in R])
    old = lambda n: np.array([np.mean([t["loss"]["after 16"][n] for t in json.load(open(os.path.join(folder, f"test.{r['stream']}.json")))["tests"]]) for r in R])
    names = list(R[0]["tests"][0]["loss"])
    out = {"streams": len(R), "loss at 128, 1024 rows": {q: [round(float(v(q, n).mean()), 4) for n in ("128", "1024")] for q in names}, "difference of 0 steps to the registered loss": [round(float(np.abs(v("0", n) - old(n)).max()), 4) for n in ("128", "1024")]}
    for a, b in [(q, "0") for q in names[1:]] + list(zip(names[2:], names[1:])):
        out[f"{a} over {b}"] = {n: RV.interval(v(b, n) - v(a, n)) for n in ("128", "1024")}
    out["share of the gap to the true operations closed"] = {q: [round(float((v("0", n) - v(q, n)).mean() / (v("0", n) - v("true", n)).mean()), 3) for n in ("128", "1024")] for q in names[1:-1]}
    out["kept-back loss at the start, after the first and the second half"] = {q: np.round(np.mean([r["kept"][q] for r in R], 0), 4).tolist() for q in R[0]["kept"]}
    out["seconds"] = {q: round(float(np.mean([r["seconds"][q] for r in R]))) for q in R[0]["seconds"]}
    return out


def read(f, folder):
    R = [json.loads(q) for q in open(f)]
    S = sorted({r["stream"] for r in R})
    old = {(s, t): r for s in S for t, r in enumerate(json.load(open(os.path.join(folder, f"test.{s}.json")))["tests"])}
    for r in R:
        o = old[r["stream"], r["test"]]["loss"]
        r["loss"]["raw"], r["loss"]["own as registered"] = [o["raw"]["1024"], o["raw, strong"]["1024"]], [o["after 16"]["1024"], o["after 16, strong"]["1024"]]
        r["lead128"] = o["raw, strong"]["128"] - o["after 16, strong"]["128"]
    m = lambda g: np.array([np.mean([g(r) for r in R if r["stream"] == s]) for s in S])
    v = lambda q, i: m(lambda r: r["loss"][q][i])
    out = {"streams": len(S), "problems": len(R), "loss at 1024 rows (plain, strong reader)": {q: [round(float(v(q, i).mean()), 4) for i in (0, 1)] for q in R[0]["loss"]},
           "largest difference to the registered losses": max(abs(r["loss"]["own"][i] - r["loss"]["own as registered"][i]) for r in R for i in (0, 1))}
    for a, b in (("own, moved", "own"), ("true, moved", "true"), ("true", "own"), ("true, moved", "own, moved"), ("own, places told, moved", "own, moved"), ("own, moved", "blank"), ("own, moved", "raw"), ("own", "raw")):
        out[f"{a} over {b}"] = {n: RV.interval(v(b, i) - v(a, i)) for i, n in ((0, "plain"), (1, "strong"))}
    out["change of the lead from 128 to 1024 rows, strong"] = {"frozen": RV.interval(v("raw", 1) - v("own", 1) - m(lambda r: r["lead128"])), "moved at 1024": RV.interval(v("raw", 1) - v("own, moved", 1) - m(lambda r: r["lead128"]))}
    out["right places"] = round(float(np.mean([r["right"] for r in R])), 3)
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "run":
        for s in map(int, a[4:]):
            for r in run(a[2], a[3], s, (0, 1)):
                with open(a[1], "a") as h:
                    h.write(json.dumps(r) + "\n")
    elif a[0] == "ponder":
        for s in map(int, a[4:]):
            r = ponder(a[2], a[3], s)
            with open(a[1], "a") as h:
                h.write(json.dumps(r) + "\n")
    else:
        print(json.dumps({"read_with": receipt, **(read if a[0] == "read" else pondered)(a[1], a[2])}, indent=1))
