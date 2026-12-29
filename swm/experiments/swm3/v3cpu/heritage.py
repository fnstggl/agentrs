"""Screen: does a belief about functions, learned from 32 earlier operations, make the birth of a different one better? (ledger V90)
  heritage.py run OUT.jsonl [NUMBER ...]; heritage.py read OUT.jsonl"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import born as BO, heritage as HE, lives as LI, pins, population as PO, revise as RV, roles as RO, sharpen as SH   # noqa: E402

GRID = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


def turned(f, c):
    return lambda a, b: f(np.cos(c) * a - np.sin(c) * b, np.sin(c) * a + np.cos(c) * b)


def run(out, *which):
    pool, r = PO.draw("heritage pool", 32)[0], np.random.default_rng(0)                      # the true operations themselves: the best an inventor could ever hand down
    see = lambda fs: np.stack([HE.standard(np.clip(f(*GRID), -50, 50)) for f in fs])
    W, T = see(pool.values()), see([turned(f, r.uniform(0, 2 * np.pi)) for f in pool.values()])
    P = {"guess .5": HE.Prior(width=.5), "guess 1": HE.Prior(width=1.), "guess 2": HE.Prior(width=2.), "learned shares": HE.Prior(W, use_words=False), "learned": HE.Prior(W), "turned words": HE.Prior(T)}
    told = {a: {str(k): v for k, v in p.told.items()} for a, p in P.items()}
    new = PO.draw("heritage new", 16)[0]
    for j, (n, f) in enumerate(new.items()):
        if which and str(j) not in which:
            continue
        LI.UNKNOWN[n] = f
        (X, y, k), (X2, y2, k2) = SH.problem(("heritage", j), n, E.TRAIN_FAM), SH.problem(("heritage", "fresh", j), n, E.HELD_FAM)
        a = y2[SH.ROWS:]

        def worth(w):
            V = np.c_[X2, np.stack([w(torch.as_tensor(X2[:, :2])).numpy(), w(torch.as_tensor(X2[:, 2:])).numpy()], 1)].astype(np.float32)
            return [round(float(-np.log(np.maximum(SH.readout(V[:m], y2[:m], k2, V[SH.ROWS:])[np.arange(len(a)), a], 1e-4)).mean()), 3) for m in (128, 1024)]
        row = dict(op=n, told=told if j == 0 else None)
        for m in (256, 1024):
            for q, make, lr in [("network", lambda s: BO.Word(s), 5e-3)] + [(q, lambda s, p=p: HE.Drawn(p, s), .05) for q, p in P.items()]:
                e, w, o = HE.born(make, X[:m], y[:m], k, lr=lr, steps=300, rows=128, starts=1)
                row[f"{q}, {m}"] = dict(kept=round(e, 3), like=round(HE.likeness(w, f), 3), fresh=worth(w))
        row["true"] = dict(fresh=worth(lambda z: torch.as_tensor(np.nan_to_num(f(z[..., 0].numpy(), z[..., 1].numpy())).astype(np.float32))))
        row["none"] = dict(fresh=worth(lambda z: z[..., 0]))
        with open(out, "a") as h:
            h.write(json.dumps(row) + "\n")


def read(f):
    R = [json.loads(q) for q in open(f)]
    arms = [q for q in R[0] if q not in ("op", "told")]
    v = lambda q, i: np.array([r[q]["fresh"][i] for r in R])
    out = {"operations": len(R), "told": next(r["told"] for r in R if r.get("told")), "arms (likeness to the true operation, loss of a fresh problem at 128 and 1024 rows)": {q: [round(float(np.mean([r[q].get("like", np.nan) for r in R])), 3), round(float(v(q, 0).mean()), 3), round(float(v(q, 1).mean()), 3)] for q in arms}}
    for m in (256, 1024):
        for b in ("network", "guess 1", "learned shares", "turned words"):
            out[f"born from {m} rows: learned over {b}, fresh problem at 128 and 1024 rows"] = [RV.interval(v(f"{b}, {m}", i) - v(f"learned, {m}", i)) for i in (0, 1)]
    out["room at 1024 rows: true operation over network"] = [RV.interval(v("network, 1024", i) - v("true", i)) for i in (0, 1)]
    return out


if __name__ == "__main__":
    receipt = pins.preflight()
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        print(json.dumps({"read_with": receipt, **read(sys.argv[2])}, indent=1))
