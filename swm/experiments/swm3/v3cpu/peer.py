"""Answers of the GPU worker to a packet of kinds, judged beside mine by the same loss: every pair of arms at every number of labels, intervals over kinds.
peer.py PUBLIC PRIVATE GPU.npz MY_FOLDER"""
import glob
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import kinds as KP                                                                           # noqa: E402
from swm2.v3cpu import pins, revise as RV                                                    # noqa: E402


def read(prv, gpu, folder):
    """-> {arm: losses [kinds, labels]}"""
    y, L = prv["asked_y"], {}
    z = np.load(gpu)
    for a in z.files:
        if a.startswith("arm:"):
            L["gpu " + a[4:]] = {int(i): KP.loss(p.astype(np.float64), y[int(i)]).mean(-1) for i, p in zip(z["kinds"], z[a])}
    P = {}
    for f in glob.glob(os.path.join(folder, "kind.*.npz")):
        m = np.load(f)
        i = int(f.split(".")[-2])
        for a in ("maker, own 1024", "covariance, own 1024", "maker, mixed", "covariance, mixed"):
            P[a, i] = m[a].astype(np.float64)
            L.setdefault("cpu " + a, {})[i] = KP.loss(P[a, i], y[i]).mean(-1)
    for i, p in zip(z["kinds"], z["arm:maker, own"]):                                        # two makers of one past, learned apart: their even mixture
        if ("maker, own 1024", int(i)) in P:
            L.setdefault("both makers, even", {})[int(i)] = KP.loss(.5 * p.astype(np.float64) + .5 * P["maker, own 1024", int(i)], y[int(i)]).mean(-1)
    whole = [i for i in range(len(y)) if all(i in v for v in L.values())]
    return {a: np.array([v[i] for i in whole]) for a, v in L.items()}


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    V = read(dict(np.load(a[1])), a[2], a[3])
    say = lambda d: [round(float(q), 4) for q in RV.interval(d)] + [int((d > 0).sum())]
    out = {"read_with": receipt, "kinds": len(next(iter(V.values()))), "labels": KP.AT, "loss": {q: np.round(v.mean(0), 4).tolist() for q, v in V.items()},
           "a over b [mean, low, high, kinds for it]": {f"{p} over {q}": {str(m): say(V[q][:, j] - V[p][:, j]) for j, m in enumerate(KP.AT) if m in (8, 24, 48)} for p, q in itertools.permutations(V, 2) if ("maker, own" in p or p.startswith(("both", "gpu maker, mixed", "gpu span, own")))}}
    print(json.dumps(out, indent=1).replace("\n    ", " "))
