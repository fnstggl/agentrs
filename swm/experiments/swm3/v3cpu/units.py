"""Units as a belief that rows correct (results/swm3/v3cpu/DESIGN_UNITS.md): units.py run SALT OUT.jsonl WORLD ... ; units.py read OUT.jsonl ...     world = stream (mod 6), problem (div 6)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import ripen as RP                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import fast as FA, lives as LI, pins, recognise as RC, revise as RV, ripen as RI, roles as RO, sharpen as SH, swap, unitbelief as UB   # noqa: E402

BANKS = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "WORDS_V6.npz")
AT, HOW = (8, 16, 32, 64, 128, 256, 1024), ("eight", "seen", "labels", "known")


def world(salt, w):
    z, (t, s) = np.load(BANKS), RP.STREAMS[w % 6]
    at = [i for i, q in enumerate(z["kin"]) if tuple(q[2:]) == (s, t)]
    ops = sorted({str(z["names"][i]) for i in at})
    op = ops[(w // 6) % len(ops)]
    (X, y, k), made = RI.problem(("v3 units", salt, w), op, E.HELD_FAM)
    a, true, loss, right = y[SH.ROWS:], {frozenset(p) for p in made}, {}, {}
    a0, b0 = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    T = {"rough": {i: z["tables"][0, i] for i in at}, "ripe": {i: z["tables"][1, i] for i in at}, "true": {o: LI.UNKNOWN[o](a0, b0) for o in ops}}
    W = {b: {m: (lambda u, v, t=t: swap.read(t, u, v)) for m, t in q.items()} for b, q in T.items()}
    W["true"] = {o: LI.UNKNOWN[o] for o in ops}
    unit = {b: {m: RC.units(f) for m, f in q.items()} for b, q in W.items()}
    cell = lambda V, n: round(float(-np.log(np.maximum(SH.readout(V[:n], y[:n], k, V[SH.ROWS:])[np.arange(len(a)), a], 1e-4)).mean()), 4)
    for n in AT:
        Z = {"eight": UB.seen(X, 8), "seen": UB.seen(X, n), "known": UB.seen(X, SH.ROWS)}
        for h in ("eight", "seen", "known"):
            loss.setdefault(f"raw, {h}", {})[str(n)] = cell(Z[h], n)
            for b in W:
                q, _ = FA.explain(W[b], Z[h], y, k, rows=min(n, 256), units=unit[b])
                see = lambda x: np.stack([RC.columns(W[b][m], x, [p], unit[b][m])[0].numpy() for m, p in q], 1)
                loss.setdefault(f"{b}, {h}", {})[str(n)] = cell(np.c_[see(Z[h]), Z[h]], n)
                right.setdefault(f"{b}, {h}", {})[str(n)] = len({frozenset(p) for _, p in q} & true) / len(true)
                if h == "seen":
                    move = UB.moved([UB.Table((T[b][m] - unit[b][m][0]) / unit[b][m][1], RO.GRID) for m, _ in q], [p for _, p in q], Z[h], y, k, n)
                    loss.setdefault(f"{b}, labels", {})[str(n)] = cell(np.c_[see(UB.apply(Z[h], move)), Z[h]], n)
    return dict(world=w, op=op, d=int(X.shape[1]), k=int(k), loss=loss, right=right)


def read(*files):
    R = sorted((r for f in files for r in map(json.loads, open(f))), key=lambda r: r["world"])
    W = np.array([r["world"] for r in R])
    assert len(set(W)) == len(W)
    s, ops = W % 6, np.array([r["op"] for r in R])
    tr = np.array([RP.STREAMS[i][0] for i in s])
    L = {a: np.array([[r["loss"][a][str(n)] for n in AT] for r in R]) for a in R[0]["loss"]}

    def I(d):
        by = [d[s == q].mean() for q in range(6)]
        return {"streams": RV.interval(by), "trainings": RV.interval([np.mean([v for v, q in zip(by, range(6)) if RP.STREAMS[q][0] == u]) for u in sorted(set(tr))])}
    row = lambda f: {str(n): I(f(i)) for i, n in enumerate(AT)}
    out = {"problems": len(R), "loss": {a: dict(zip(map(str, AT), v.mean(0).round(4).tolist())) for a, v in L.items()}, "right inputs": {a: {str(n): round(float(np.mean([r["right"][a][str(n)] for r in R])), 3) for n in AT} for a in R[0]["right"]}}
    for b in ("rough", "ripe", "true"):
        for x, y_ in (("seen", "eight"), ("labels", "seen"), ("known", "seen"), ("known", "eight")):
            out[f"{b}: {x} over {y_}"] = row(lambda i: L[f"{b}, {y_}"][:, i] - L[f"{b}, {x}"][:, i])
    for h in HOW:
        out[f"ripe over rough, {h}"] = row(lambda i: L[f"rough, {h}"][:, i] - L[f"ripe, {h}"][:, i])
        out[f"ripe over raw, {h}"] = row(lambda i: L["raw, seen" if h == "labels" else f"raw, {h}"][:, i] - L[f"ripe, {h}"][:, i])
    out["ripe over rough, seen minus eight"] = row(lambda i: (L["rough, seen"] - L["ripe, seen"] - L["rough, eight"] + L["ripe, eight"])[:, i])
    out["by operation, ripe, seen over eight"] = {o: {str(n): round(float((L["ripe, eight"] - L["ripe, seen"])[ops == o][:, i].mean()), 4) for i, n in enumerate(AT)} for o in sorted(set(ops))}
    low = lambda q, *at: all(v[1] > 0 for n in at for v in out[q][str(n)].values())
    out["verdicts"] = {"1 seen over eight at 32": low("ripe: seen over eight", 32), "2 at 128 and 1024": low("ripe: seen over eight", 128, 1024), "3 ripe over rough is larger with seen, 1024": low("ripe over rough, seen minus eight", 1024), "4 labels over seen at 128 and 1024": low("ripe: labels over seen", 128, 1024)}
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
