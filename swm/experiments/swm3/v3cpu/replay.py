"""New experience against repeats of the first four problems, at equal practice (R000056/F104, results/swm3/v3cpu/DESIGN_REPLAY.md): replay.py run SALT OUT.jsonl WORLD ... ; replay.py read OUT.jsonl ..."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import ripen as RP                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import lives as LI, pins, revise as RV, ripen as RI, sharpen as SH, space as SP   # noqa: E402

AT, TESTS, FEW = (8, 16, 32, 128, 1024), 12, 4


def repeats(order, r):
    """For the places 5 to 16: which of the first four is lived through again; the same operation as the new problem of that place if the four hold one"""
    out = []
    for o in order[FEW:]:
        same = [i for i in range(FEW) if order[i] == o]
        out.append(int(r.choice(same or range(FEW))))
    return out


def world(salt, w, steps):
    space, key = SP.load("space.waves12"), ("v3 ripen", salt, w)
    W0, stands, _ = RP.words(space, w)
    ops = sorted(set(stands.values()))
    order = [ops[i] for i in LI.S.rng(*key, "operations").permutation(np.arange(RP.PROBLEMS) % len(ops))]
    P = [RI.problem((*key, "live", i), o, E.TRAIN_FAM)[0] for i, o in enumerate(order)]
    again = repeats(order, LI.S.rng(*key, "repeats"))
    W, kin, state, trace = W0, [], {"frozen": W0}, {}

    def live(W, kin, which, name):
        for i, p in which:
            X, y, k = P[p]
            kin.append((X, y, k, RI.explain(W, X, y, k)[0]))
            if (i + 1) & i == 0:
                W, log = RI.ripen(W, kin, steps, seed=w)
                trace.setdefault(name, []).append(log)
        return W
    W4 = live(W0, kin, [(i, i) for i in range(FEW)], "four")
    state |= {"four": W4, "new": live(W4, list(kin), [(i, i) for i in range(FEW, RP.PROBLEMS)], "new"), "replay": live(W4, list(kin), [(FEW + j, p) for j, p in enumerate(again)], "replay")}
    loss = {}
    for t in range(TESTS):
        (X, y, k), _ = RI.problem((*key, "replay test", t), ops[t % len(ops)], E.HELD_FAM)
        a = y[SH.ROWS:]
        for scale in ("first eight", "known"):
            Z = X if scale == "known" else np.clip((X - X[:8].mean(0)) / (X[:8].std(0, ddof=1) + 1e-6), -8, 8).astype(np.float32)
            cell = lambda V, n: round(float(-np.log(np.maximum(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])[np.arange(SH.ASKED), a], 1e-4)).mean()), 4)
            loss.setdefault(f"{scale}: raw", []).append([cell(Z, n) for n in AT])
            for s, U in state.items():
                l, l2 = [], []
                for n in AT:
                    q, _ = RI.explain(U, Z, y[:SH.ROWS], k, rows=min(n, 192))
                    V = np.stack([RI.columns(U[m], Z, [p])[0].numpy() for m, p in q], 1)
                    l.append(cell(np.c_[V, Z], n))
                    l2.append(cell(V, n))
                loss.setdefault(f"{scale}: {s} and raw", []).append(l)
                loss.setdefault(f"{scale}: {s}", []).append(l2)
    return dict(world=w, stream=RP.STREAMS[w % 6], ops=ops, order=order, again=again, unmatched=sum(order[p] != order[FEW + j] for j, p in enumerate(again)), loss=loss, trace=trace)


def read(*files):
    R = sorted((r for f in files for r in map(json.loads, open(f))), key=lambda r: r["world"])
    W = [r["world"] for r in R]
    assert len(set(W)) == len(W)
    s, t = np.array([r["world"] % 6 for r in R]), np.array([r["stream"][0] for r in R])
    L = {a: np.array([np.mean(r["loss"][a], 0) for r in R]) for a in R[0]["loss"]}

    def I(d):
        by = {q: d[s == q].mean() for q in sorted(set(s))}
        tr = {q: t[s == q][0] for q in by}
        return {"streams": RV.interval(list(by.values())), "trainings": RV.interval([np.mean([v for q, v in by.items() if tr[q] == u]) for u in sorted(set(t))])}
    out = {"worlds": len(R), "problems without a repeat of the same operation": sum(r["unmatched"] for r in R), "loss": {a: dict(zip(map(str, AT), v.mean(0).round(4).tolist())) for a, v in L.items()}}
    for scale in ("first eight", "known"):
        for tail in (" and raw", ""):
            g = lambda a, b: L[f"{scale}: {b}{tail}"] - L[f"{scale}: {a}{tail}"]
            o = {f"{a} over {b}": {str(n): I(g(a, b)[:, i]) for i, n in enumerate(AT)} for a, b in (("new", "replay"), ("new", "four"), ("replay", "four"), ("new", "frozen"))}
            o["increase of new over replay, 8 to 32"] = I(g("new", "replay")[:, 2] - g("new", "replay")[:, 0])
            out[f"{scale}, words{tail or ' alone'}"] = o
    m = out["first eight, words and raw"]
    low = lambda v: min(v["streams"][1], v["trainings"][1])
    out["verdicts"] = {"1 new over replay at 32": low(m["new over replay"]["32"]) > 0, "2 increase 8 to 32": low(m["increase of new over replay, 8 to 32"]) > 0, "3 no loss at 8": low(m["new over replay"]["8"]) > -.01,
                       "new over replay at 128": low(m["new over replay"]["128"]) > 0, "new over replay at 1024": low(m["new over replay"]["1024"]) > 0,
                       "replay is level at 128 and 1024": all(abs(b) < .01 for n in ("128", "1024") for v in m["new over replay"][n].values() for b in v[1:])}
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "run":
        with open(sys.argv[3], "a") as h:
            for w in map(int, sys.argv[4:]):
                h.write(json.dumps(world(sys.argv[2], w, 400)) + "\n")
                h.flush()
    else:
        print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
