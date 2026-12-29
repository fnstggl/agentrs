"""Where the finding of an unknown operation's inputs fails (diagnosis on development operations, V71). One origin, T problems of 32 rows, two hidden quantities made by one unknown operation, 15 to 66 pairs of inputs.
Every pair gets a number of nats from four readers of the same rows:

  given      the best of the operations people gave (what the learner uses today to choose its six pairs)
  kernel     any smooth function of the two inputs: similarity in both together
  space      average over 48 points of the prior of operations, both orders: the exact pair test if the operation came from that prior
  true       the operation itself: what could be known

  pairs.py run OUT.jsonl FROM TO     pairs.py read OUT.jsonl"""
import collections
import itertools
import json
import math
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import cultures as CU                                                        # noqa: E402
from swm2.v3cpu import invent as IN                                                          # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import programs as PG                                                        # noqa: E402
from swm2.v3cpu import space as SP                                                           # noqa: E402

AT = (2, 4, 8)


@torch.no_grad()
def scores(X, y, k, space, op, Z):
    """X [problems, rows, inputs] in the frame of the origin -> pairs, reader -> [pairs, problems] nats (``space``: [points and orders, pairs, problems])"""
    T, n, d = X.shape
    pairs = list(itertools.combinations(range(d), 2))
    x = torch.stack([X[:, :, list(p)] for p in pairs])                                       # [pairs, problems, rows, 2]
    P = len(pairs)
    yy, kk = y[None].expand(P, -1, -1).flatten(0, 1), k[None].expand(P, -1).flatten()
    ev = lambda v: IN.evidence(v.flatten(0, 1), yy, kk).view(P, T)
    a, b = x[..., 0].double().numpy(), x[..., 1].double().numpy()
    two = lambda f: torch.stack([ev(torch.as_tensor(np.clip(f(*q), -1e6, 1e6), dtype=torch.float32)) for q in ((a, b), (b, a))])
    out = {"given": torch.cat([two(f) for f in PG.BINARY.values()]), "kernel": ev(x)[None], "true": two(op)}
    s = []
    for z in Z:
        for w in (x, x.flip(-1)):
            s.append(ev(space(w.flatten(0, 1), z.expand(P * T, -1)).view(P, T, n)))
    out["space"] = torch.stack(s)
    return pairs, out


def number(way, v, T):
    """Nats of every pair over the first T problems: the best operation, or the average over the points"""
    s = v[:, :, :T].sum(2)
    return (torch.logsumexp(s, 0) - math.log(len(s)) if way == "space" else s.max(0).values).numpy()


def run(out, a, b):
    space, Z = SP.load("space.waves12"), torch.randn(48, 12, generator=torch.Generator().manual_seed(5))
    with open(out, "a") as h:
        for i in range(int(a), int(b)):
            for name in ("length", "wave", "angle", "nearer"):
                P, dom = LI.life(("pairs", 1, name, i), 1, max(AT), fams=E.HELD_FAM, steps=1, unknown=True, taste=(name,))[:2]
                true = [tuple(sorted(p[1:])) for p in dom[0]["made"]]
                live = np.flatnonzero(P[0]["sd"][0].numpy() > 0)
                raw = np.stack([p["raw"][0] for p in P])[:, :, live]
                r = dict(origin=i, operation=name, inputs=len(live), true=[[int(np.flatnonzero(live == q)[0]) for q in t] for t in true])
                for T in AT:                                                                 # the frame of the origin as the library sets it: rows of the problems so far
                    m, s = raw[:T].reshape(-1, len(live)).mean(0), raw[:T].reshape(-1, len(live)).std(0)
                    X = torch.as_tensor(np.clip((raw[:T] - m) / np.where(s > 1e-9, s, 1), -8, 8), dtype=torch.float32)
                    pairs, v = scores(X, torch.stack([p["y"][0] for p in P[:T]]), torch.stack([p["k"][0] for p in P[:T]]), space, LI.UNKNOWN[name], Z)
                    at = [pairs.index(tuple(sorted(t))) for t in r["true"]]
                    r[str(T)] = {w: dict(rank=[int((n > n[j]).sum()) for j in at], nats=[round(float(n[j]), 1) for j in at], best_other=round(float(np.delete(n, list(set(at))).max()), 1)) for w in v for n in [number(w, v[w], T)]}
                h.write(json.dumps(r) + "\n")
                h.flush()


def read(f):
    R, o = [json.loads(l) for l in open(f)], {}
    for T in map(str, AT):
        for w in ("given", "kernel", "space", "true"):
            for q in ("length", "wave", "angle", "nearer"):
                S = [r[T][w] for r in R if r["operation"] == q]
                o[f"{T} problems, {w}, {q}"] = {"first is right": round(np.mean([min(s["rank"]) == 0 for s in S]), 2), "one among six": round(np.mean([min(s["rank"]) < 6 for s in S]), 2), "both among six": round(np.mean([max(s["rank"]) < 6 for s in S]), 2),
                                                "nats of the better": round(np.mean([max(s["nats"]) for s in S]), 1), "best other": round(np.mean([s["best_other"] for s in S]), 1)}
    return {"origins of an operation": len(R) // 4, **o}


if __name__ == "__main__":
    pins.preflight()
    torch.set_num_threads(1)
    run(*sys.argv[2:]) if sys.argv[1] == "run" else print("\n".join(f"{k:36s} {v}" for k, v in read(sys.argv[2]).items()))
