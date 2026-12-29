"""Words a learner found in unlabelled streams, as tables, for packet V5 (R000050/F97, DESIGN_LINKED.md). Streams of their own keys; nothing of a packet is seen here. Which word stands for which operation is said by the
host afterwards (the commonest operation among the origins of the word); the learner was never told.

  words.py grow TRAINING OUT.npz      one world of two partner streams of 16 origins, memory with the long search
  words.py show FILE ...              how well a word stands for its operation"""
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src")]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import lives as LI                                                           # noqa: E402
from swm2.v3cpu import pins                                                                  # noqa: E402
from swm2.v3cpu import practice as PR                                                        # noqa: E402
from swm2.v3cpu import roles as RO                                                           # noqa: E402
from swm2.v3cpu import space as SP                                                           # noqa: E402
from swm2.v3cpu import stream as ST                                                          # noqa: E402


def grow(s, out):
    space, s, a = SP.load("space.waves12"), int(s), np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    _, logs, M = ST.live(PR.load(f"rel.learned.{s}", True), space, ("words for V5", s), ST.PAIRS[s % 2], N=16, T=9, fams=E.HELD_FAM, D=E.D, arms=("within", "long"), keep=True, say=lambda g, r: print(g, flush=True))
    names, tables, kin = [], [], []
    for i, m in enumerate(M):
        for n, w in m.words.items():
            k = logs[len(M) + i]["kin"][n]
            names.append(max(set(k), key=k.count))
            kin.append([len(k), k.count(names[-1]), i, s])
            tables.append(w(a[0].ravel(), a[1].ravel()).reshape(a[0].shape))
    np.savez_compressed(out, names=np.array(names), tables=np.array(tables, np.float32), kin=np.array(kin))


def like(t, op):
    """Rank correlation with the operation on normal inputs, sign and order of the inputs free: any monotone rewriting is as good"""
    from scipy import stats
    a, b = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    r = np.random.default_rng(0)
    p = np.exp(-(a ** 2 + b ** 2) / 2).ravel()
    i = r.choice(len(p), 4000, p=p / p.sum())
    v = LI.UNKNOWN[op](a, b).ravel()[i]
    return max(abs(stats.spearmanr(q.ravel()[i], v)[0]) for q in (t, t.T))


if __name__ == "__main__":
    pins.preflight()
    torch.set_num_threads(1)
    if sys.argv[1] == "grow":
        grow(*sys.argv[2:])
    else:
        for f in sys.argv[2:]:
            z = np.load(f)
            for n, t, k in zip(z["names"], z["tables"], z["kin"]):
                print(os.path.basename(f), n, "origins, of them of this operation, stream, training", k.tolist(), "alike", {o: round(like(t, o), 2) for o in ("length", "wave", "angle", "nearer")})
