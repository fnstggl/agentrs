"""Precision, reader or floor (results/swm3/v3cpu/DESIGN_READER.md): reader.py run SALT OUT.jsonl WORLD ... ; reader.py read OUT.jsonl ...     world = stream (mod 6), problem (div 6)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import ripen as RP                                                                           # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import lives as LI, panel as PA, pins, reader as RD, revise as RV, ripen as RI, rivals, sharpen as SH, swap   # noqa: E402

BANKS = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "WORDS_V6.npz")
AT, MORE, ALL = (32, 128, 512, 1024), (2048, 4096), 4096
READERS = ("readout", "networks", "mixture", "boosting")


def forecasts(V, y, k, A):
    n = len(y)
    out = {"networks": RD.networks(V, y, k, A), "mixture": rivals.forecast(V, y, k, A, PA.chosen("mech", min(n, 128))[0]), "boosting": RD.boosted(V, y, k, A)}
    if n <= 1024:
        out["readout"] = SH.readout(V, y, k, A)
    out["strong"] = np.mean(list(out.values()), 0)
    return out


def world(salt, w):
    z, (t, s) = np.load(BANKS), RP.STREAMS[w % 6]
    at = [i for i, q in enumerate(z["kin"]) if tuple(q[2:]) == (s, t)]
    ops = sorted({str(z["names"][i]) for i in at})
    op = ops[(w // 6) % len(ops)]
    (X, y, k), made = RI.problem(("v3 reader", salt, w), op, E.HELD_FAM, n=ALL)
    A, a = X[ALL:], y[ALL:]
    banks = {"rough": {i: (lambda u, v, i=i: swap.read(z["tables"][0, i], u, v)) for i in at}, "ripe": {i: (lambda u, v, i=i: swap.read(z["tables"][1, i], u, v)) for i in at}, "true": {o: LI.UNKNOWN[o] for o in ops}}
    cell = lambda p: round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)
    loss, right = {}, {}
    for n in AT + MORE:
        for b in ("raw", *(banks if n in AT else ())):
            V = X
            if b != "raw":
                q, _ = RI.explain(banks[b], X, y, k, rows=min(n, 192))
                right.setdefault(b, {})[str(n)] = len({frozenset(p) for _, p in q} & {frozenset(p) for p in made}) / len({frozenset(p) for p in made})
                V = np.c_[np.stack([RI.columns(banks[b][m], X, [p])[0].numpy() for m, p in q], 1), X]
            for r, p in forecasts(V[:n], y[:n], k, V[ALL:]).items():
                loss.setdefault(b, {}).setdefault(r, {})[str(n)] = cell(p)
    return dict(world=w, op=op, loss=loss, right=right)


def read(*files):
    R = [r for f in files for r in map(json.loads, open(f))]
    W = [r["world"] for r in R]
    assert len(set(W)) == len(W)
    S, B = np.array(W) % 6, ("rough", "ripe", "true")
    g = lambda b, r, n: np.array([x["loss"][b][r][str(n)] for x in R])
    I = lambda d: {"streams": RV.interval([d[S == s].mean() for s in sorted(set(S))]), "problems": RV.interval(d)}
    lead = {(b, r): {n: g("raw", "strong", n) - g(b, r, n) for n in AT} for b in B for r in ("strong", "readout")}
    change = {q: v[1024] - v[128] for q, v in lead.items()}
    size, F = AT + MORE, {}
    curve = {s: [g("raw", "strong", n)[S == s].mean() for n in size] for s in sorted(set(S))}
    for b in B:
        F[b] = {str(n): [round(RD.factor(size, curve[s], g(b, "strong", n)[S == s].mean()) / n, 2) for s in curve] for n in AT}
    v = {q: I(d) for q, d in change.items()}
    gain, short = I(change["ripe", "strong"] - change["ripe", "readout"]), I(change["true", "strong"] - change["ripe", "strong"])
    med = {b: {n: float(np.median(f)) for n, f in q.items()} for b, q in F.items()}
    return {"problems": len(R), "loss": {f"{b}, {r}": {n: round(float(np.mean([x["loss"][b][r][n] for x in R])), 4) for n in R[0]["loss"][b][r]} for b in ("raw", *B) for r in R[0]["loss"][b]},
            "right inputs": {b: {str(n): round(float(np.mean([x["right"][b][str(n)] for x in R])), 3) for n in AT} for b in B},
            "lead over raw under strong": {f"{b}, {r}": {str(n): I(d) for n, d in q.items()} for (b, r), q in lead.items()}, "change of the lead, 128 to 1024": {f"{b}, {r}": d for (b, r), d in v.items()},
            "strong minus old reader, change for ripe": gain, "true minus ripe, change under strong": short, "factor of rows by stream": F, "factor of rows, median": med,
            "verdicts (streams as units)": {"R reader": gain["streams"][1] > 0, "P precision": v["true", "strong"]["streams"][2] > 0 and short["streams"][1] > 0, "C floor": v["true", "strong"]["streams"][2] < 0 and med["true"]["1024"] >= med["true"]["128"]}}


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "run":
        with open(sys.argv[3], "a") as h:
            for w in map(int, sys.argv[4:]):
                h.write(json.dumps(world(sys.argv[2], w)) + "\n")
                h.flush()
    else:
        print(json.dumps({"read_with": receipt, **read(*sys.argv[2:])}, indent=1))
