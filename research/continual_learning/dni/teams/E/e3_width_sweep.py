"""E3 add-on: how many bytes of RANDOM features buy the accuracy that learned features buy? Exact ridge heads over
the first k random families (k = 8, 12, 16, 24; same construction and seeds as e3_lab), final row only (the exact head
is joint-equivalent, so the final accuracy needs only the final statistics), plus unseen rotations for MNIST.

    PYTHONPATH=. taskset -c 53 python dni/teams/E/e3_width_sweep.py mnist 0
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cls_lab as L  # noqa: E402
import e3_lab as E  # noqa: E402

KS = (8, 12, 16, 24)


def main(kind, seed):
    t0 = time.process_time()
    tasks, n_train, n_out = E.load_stream(kind, seed)
    fn = E.families(kind, seed, tasks, max(KS))
    R = E.Ridge(256 * max(KS), n_out)
    for t in range(n_train):
        R.add(E.feats(fn, tasks[t]["X"]), tasks[t]["y_train"])
    classes = np.unique(np.concatenate([tasks[t]["y_train"] for t in range(n_train)]))
    Zva = [E.feats(fn, tasks[k]["Xv"]) for k in range(n_train)]
    out = {"kind": kind, "seed": seed, "widths": {}}
    grid = None
    if kind.startswith("mnist"):
        from dni.lab.data import load
        d = load("mnist")
        sel = np.random.default_rng([seed, 31]).permutation(len(d["y_val"]))[:500]
        xv, yv = d["x_val"][sel], d["y_val"][sel]
        trained = np.array([T["transform"][1] for T in tasks[:n_train]])
        grid = []
        for a in range(0, 360, 10):
            dist = float(np.min(np.abs((trained - a + 180) % 360 - 180)))
            grid.append((dist, E.feats(fn, L.to_tensor(E.rotate_fn(kind)(xv, float(a)), "mnist"))))
    for k in KS:
        D = 256 * k
        idx = np.arange(0, 1 + D)
        W = R.solve(classes, idx)
        acc = [float((classes[E.scores(W, Zva[j][:, :D]).argmax(1)] == tasks[j]["y_val"]).mean()) for j in range(n_train)]
        r = {"final_avg": float(np.mean(acc)), "bytes": (D + 1) ** 2 * 4 + (D + 1) * n_out * 4}
        if grid is not None:
            accs = [(dist, float((classes[E.scores(W, Z[:, :D]).argmax(1)] == yv).mean())) for dist, Z in grid]
            r["unseen"] = float(np.mean([a for dd, a in accs if dd >= 5]))
            r["far"] = float(np.mean([a for dd, a in accs if dd >= 15]))
        out["widths"][D] = r
        print(kind, seed, D, {kk: round(v, 4) if isinstance(v, float) else v for kk, v in r.items()}, flush=True)
    out["cpu_s"] = time.process_time() - t0
    json.dump(out, open(os.path.join(HERE, "res_e3", f"width_{kind}_s{seed}.json"), "w"))
    print("cpu", out["cpu_s"])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
