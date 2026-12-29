"""Words without a space on drawn operations (results/swm3/v3cpu/DESIGN_POPULATION.md)
  founder.py draw SALT STREAMS           the operations of a salt, two a stream -> results/swm3/v3cpu/POPULATION_<SALT>.json
  founder.py live SALT DIR STREAM ...    the lives: words after 1, 2, 4, 8, 16 problems and after 12 repeats -> DIR/words.<stream>.npz, DIR/life.<stream>.json
  founder.py test SALT DIR STREAM ...    the test problems for all arms -> DIR/test.<stream>.json (needs the words of the next stream too)
  founder.py read DIR"""
import copy
import functools
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import born as BO, fast as FA, lives as LI, panel as PA, pins, population as PO, reader as RD, recognise as RC, revise as RV, rivals, roles as RO, sharpen as SH, stream as ST, swap, unitbelief as UB   # noqa: E402

OUT = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu")
N, FEW, TESTS, AT, STRONG, LOOKS = 16, 4, 8, (8, 16, 32, 64, 128, 1024), (32, 128, 1024), (1, 2, 4, 8, 16)
PLAIN = {"sum": lambda a, b: a + b, "product": lambda a, b: a * b, "larger": np.maximum, "smaller": np.minimum}
GRID = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


@functools.lru_cache(None)                                                                  # once a process, and before any of them has a name here
def drawn(salt):
    told = json.load(open(os.path.join(OUT, f"POPULATION_{salt}.json")))
    F, again, _ = PO.draw(salt, len(told["operations"]))
    assert again == told["operations"]
    return F


def operations(salt, s):
    F = drawn(salt)
    return {n: F[n] for n in list(F)[2 * s:2 * s + 2]}


def raw_problem(key, op, fams):
    """An origin of its own with one problem -> (inputs in units of their own [rows, d], labels, classes), the pairs"""
    dom = LI.made(key, fams, 1, True, (op,))
    X, y = LI.problem(dom, (*key, "rich"), SH.ROWS, SH.ASKED)
    return (np.asarray(X), np.asarray(y), int(dom["k"])), [tuple(p[1:]) for p in dom["made"]]


def lived(P):
    """A problem the learner has seen to its end: units of its 1024 rows"""
    (X, y, k), _ = P
    return UB.seen(X, SH.ROWS), y, k


def order(salt, s, ops):
    return [ops[i] for i in LI.S.rng("v3 founder", salt, s, "order").permutation(np.arange(N) % 2)]


def live(salt, out, s):
    F = operations(salt, s)
    LI.UNKNOWN.update(F)
    ops, t0 = list(F), time.process_time()
    od = order(salt, s, ops)
    L, state, cost, kin = BO.Founder(seed=s), {}, {}, {}

    def keep(name, L):
        state[name] = {m: np.asarray(w(GRID[0].ravel(), GRID[1].ravel())).reshape(GRID[0].shape).astype(np.float32) for m, w in L.words.items()}
        kin[name] = {str(m): [o for (*_, q), o in zip(L.kin, L.lived) for i, _ in q if i == m] for m in L.words}
        cost[name] = round(time.process_time() - t0, 1)
    L.lived, fork = [], None
    for i, o in enumerate(od):
        L.lived.append(o)                                                                    # for the host's table of who used what; the learner never reads it
        L.live(*lived(raw_problem(("v3 founder", salt, s, "live", i), o, E.TRAIN_FAM)))
        if i + 1 in LOOKS:
            keep(f"after {i + 1}", L)
        if i + 1 == FEW:
            fork = copy.deepcopy(L)
    r, t1 = LI.S.rng("v3 founder", salt, s, "repeats"), time.process_time()
    for o in od[FEW:]:
        same = [i for i in range(FEW) if od[i] == o] or list(range(FEW))
        i = int(r.choice(same))
        fork.lived.append(od[i])
        fork.live(*lived(raw_problem(("v3 founder", salt, s, "live", i), od[i], E.TRAIN_FAM)))
    keep("replay", fork)
    cost["replay"] = round(time.process_time() - t1 + cost[f"after {FEW}"], 1)
    np.savez_compressed(os.path.join(out, f"words.{s}.npz"), **{f"{a}|{m}": t for a, W in state.items() for m, t in W.items()})
    json.dump(dict(stream=s, ops=ops, order=od, seconds=cost, kin=kin, log=L.log, replay_log=fork.log), open(os.path.join(out, f"life.{s}.json"), "w"))


def words(out, s, a):
    z = np.load(os.path.join(out, f"words.{s}.npz"))
    return {q.split("|")[1]: (lambda u, v, t=z[q]: swap.read(t, u, v)) for q in z.files if q.split("|")[0] == a}


def strong(V, y, k, A):
    n = len(y)
    return np.mean([RD.networks(V, y, k, A), rivals.forecast(V, y, k, A, PA.chosen("mech", 128 if n >= 128 else 32)[0]), RD.boosted(V, y, k, A), SH.readout(V, y, k, A)], 0)


def test(salt, out, s):
    streams = len(json.load(open(os.path.join(OUT, f"POPULATION_{salt}.json")))["operations"]) // 2
    F = operations(salt, s)
    LI.UNKNOWN.update(F)
    ops = list(F)
    library = {**{n: LI.UNKNOWN[n] for n in ("length", "angle", "wave", "nearer")}, **ST.FRESH, **PLAIN}
    W = {**{f"after {n}": words(out, s, f"after {n}") for n in LOOKS}, "replay": words(out, s, "replay"), "crossed": words(out, (s + 1) % streams, "after 16"), "library": library, "true": F}
    unit, R = {a: {m: RC.units(f) for m, f in q.items()} for a, q in W.items()}, []
    for t in range(TESTS):
        op = ops[t % 2]
        (X, y, k), made = raw_problem(("v3 founder", salt, s, "test", t), op, E.HELD_FAM)
        a, true, loss, right = y[SH.ROWS:], {frozenset(p) for p in made}, {}, {}
        cell = lambda p: round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)
        for n in AT:
            Z = UB.seen(X, n)
            put = lambda q, v: loss.setdefault(q, {}).__setitem__(str(n), v)
            put("raw", cell(SH.readout(Z[:n], y[:n], k, Z[SH.ROWS:])))
            if n in STRONG:
                put("raw, strong", cell(strong(Z[:n], y[:n], k, Z[SH.ROWS:])))
            for b, U in W.items():
                q, _ = FA.explain(U, Z, y, k, rows=min(n, 256), units=unit[b])
                V = np.c_[np.stack([RC.columns(U[m], Z, [p], unit[b][m])[0].numpy() for m, p in q], 1), Z]
                put(b, cell(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])))
                right.setdefault(b, {})[str(n)] = len({frozenset(p) for _, p in q} & true) / len(true)
                if n in STRONG and b in ("after 16", "true", "library", "crossed"):
                    put(f"{b}, strong", cell(strong(V[:n], y[:n], k, V[SH.ROWS:])))
            if n == SH.ROWS:
                B, _ = BO.birth(Z, y, k, 7000 + 10 * s + t)
                _, w, p = B[0]
                V = np.c_[np.stack([w[0](Z[:, i], Z[:, j]) for i, j in p], 1), Z].astype(np.float32)
                put("born here", cell(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])))
                put("born here, strong", cell(strong(V[:n], y[:n], k, V[SH.ROWS:])))
        R.append(dict(op=op, d=int(X.shape[1]), k=k, loss=loss, right=right))
    json.dump(dict(stream=s, tests=R), open(os.path.join(out, f"test.{s}.json"), "w"))


def read(out):
    T = sorted((json.load(open(f)) for f in glob.glob(os.path.join(out, "test.*.json"))), key=lambda r: r["stream"])
    H = {r["stream"]: r for r in (json.load(open(f)) for f in glob.glob(os.path.join(out, "life.*.json")))}
    S, ops = [r["stream"] for r in T], [(r["stream"], o) for r in T for o in H[r["stream"]]["ops"]]
    mean = lambda q, n: np.array([np.mean([t["loss"][q][str(n)] for t in r["tests"]]) for r in T])
    byop = lambda q, n: np.array([np.mean([t["loss"][q][str(n)] for r in T if r["stream"] == s for t in r["tests"] if t["op"] == o]) for s, o in ops])
    have = lambda q: [n for n in AT if str(n) in T[0]["tests"][0]["loss"][q]]
    two = lambda a, b, n: {"streams": RV.interval(mean(b, n) - mean(a, n)), "operations": RV.interval(byop(b, n) - byop(a, n))}
    out_ = {"streams": len(T), "operations": len(ops), "loss": {q: {str(n): round(float(mean(q, n).mean()), 4) for n in have(q)} for q in T[0]["tests"][0]["loss"]},
            "right inputs": {q: {str(n): round(float(np.mean([t["right"][q][str(n)] for r in T for t in r["tests"]])), 3) for n in AT} for q in T[0]["tests"][0]["right"]}}
    pairs = (("after 16", "raw"), ("after 1", "raw"), ("after 16", "after 4"), ("after 16", "replay"), ("replay", "after 4"), ("after 16", "crossed"), ("after 16", "library"), ("after 16", "born here"), ("true", "after 16"), ("library", "raw"), ("crossed", "raw"), ("after 16, strong", "raw, strong"),
             ("after 16", "raw, strong"), ("after 16, strong", "library, strong"), ("after 16, strong", "crossed, strong"), ("after 16, strong", "born here, strong"), ("true, strong", "raw, strong"), ("true, strong", "after 16, strong"), ("born here, strong", "raw, strong"))
    out_["contrasts"] = C = {f"{a} over {b}": {str(n): two(a, b, n) for n in have(a) if n in have(b)} for a, b in pairs}
    lead = lambda n: mean("raw, strong", n) - mean("after 16, strong", n)
    out_["change of the lead over the strongest conventional learner"] = {f"{a} to {b}": RV.interval(lead(b) - lead(a)) for a, b in ((32, 128), (128, 1024), (32, 1024))}
    g = lambda n: mean("raw", n) - mean("after 16", n)
    out_["change of the lead, plain reader on both sides"] = {f"{a} to {b}": RV.interval(g(b) - g(a)) for a, b in ((8, 32), (32, 128), (128, 1024))}
    out_["growth by problems, 128 rows"] = {f"after {b} over after {a}": two(f"after {b}", f"after {a}", 128) for a, b in zip(LOOKS, LOOKS[1:])}
    rows, curve = STRONG, [float(mean("raw, strong", n).mean()) for n in STRONG]
    out_["rows the strongest conventional learner needs for the same loss, times"] = {str(n): round(RD.factor(rows, curve, float(mean("after 16, strong", n).mean())) / n, 2) for n in STRONG}
    lead_op = byop("raw, strong", 128) - byop("after 16, strong", 128)
    room = byop("raw, strong", 128) - byop("true, strong", 128)
    out_["by operation, 128 rows: lead of the founder, of the true operation"] = {f"{o}": [round(float(a), 3), round(float(b), 3)] for (_, o), a, b in zip(ops, lead_op, room)}
    out_["operations with a positive lead at 128"] = [int((lead_op > 0).sum()), len(ops)]
    share = []
    for s in S:
        for m, v in H[s]["kin"]["after 16"].items():
            share.append((max(v.count(o) for o in H[s]["ops"]), len(v)))
    out_["words after 16"] = round(float(np.mean([len(H[s]["kin"]["after 16"]) for s in S])), 2)
    out_["uses of words by their commonest operation"] = round(sum(a for a, _ in share) / sum(b for _, b in share), 3)
    out_["seconds of a life"] = {a: round(float(np.mean([H[s]["seconds"][a] for s in S]))) for a in H[S[0]]["seconds"]}
    low = lambda q, *at: all(C[q][str(n)]["streams"][1] > 0 for n in at)
    out_["verdicts"] = {"1 experience pays on drawn operations, 128 and 1024 rows, strong readers": low("after 16, strong over raw, strong", 128, 1024) and C["after 16, strong over raw, strong"]["128"]["streams"][0] >= .03,
                        "2 growth by new experience, 128 rows: over after 4 and over replay": low("after 16 over after 4", 128) and low("after 16 over replay", 128),
                        "3 its own content: over crossed and over the library, 128 rows": low("after 16 over crossed", 128) and low("after 16 over library", 128),
                        "4 experience, not only the mechanism: over born here, 1024 rows": low("after 16 over born here", 1024),
                        "5 more from additional evidence: the lead grows from 32 to 128 rows": out_["change of the lead over the strongest conventional learner"]["32 to 128"][1] > 0,
                        "declining after 128 rows": out_["change of the lead over the strongest conventional learner"]["128 to 1024"][2] < 0}
    return out_


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "draw":
        F, told, thrown = PO.draw(a[1], 2 * int(a[2]))
        json.dump(dict(salt=a[1], thrown_away=thrown, operations=told), open(os.path.join(OUT, f"POPULATION_{a[1]}.json"), "w"), indent=1)
    elif a[0] in ("live", "test"):
        os.makedirs(a[2], exist_ok=True)
        for s in map(int, a[3:]):
            (live if a[0] == "live" else test)(a[1], a[2], s)
            print("finished", a[0], s, flush=True)
    else:
        print(json.dumps({"read_with": receipt, **read(a[1])}, indent=1))
