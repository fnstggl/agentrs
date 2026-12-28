"""Practice worlds of one kind in the form of ``packs``, for the tests of ``laws``, ``recall`` and ``sorting``."""
import numpy as np

from swm2.discovery2 import labs as L
from swm2.discovery2 import laws as W
from swm2.discovery2.labs import rng


def pack(family, n, runs=6, first=0):
    """Practice worlds of one kind in the form of ``packs``."""
    out = []
    for i in L.usable("train", family, n, first=first, limit=100)[0]:
        w, _, _ = L.cached("train", family, i)
        lab, r = L.Lab(w, 1e9), rng("test recall", *w.key)
        out.append((lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(runs)]))
    N, M = out[0][0]["N"], out[0][0]["M"]
    q = [W.pad(o, s) for s, o in out]
    full = lambda x, T: np.concatenate([x, np.repeat(x[:, -1:], T - x.shape[1], 1)], 1)
    return {"family": np.array([family] * n), "N": np.array([N] * n), "M": np.array([M] * n), "dt": np.array([s["dt"] for s, _ in out]), "n": np.array([[o["T"] for o in b] for _, b in out]),
            "y": np.stack([full(a[0].numpy(), 25) for a in q]), "U": np.stack([np.concatenate([a[1].numpy(), np.zeros((runs, 24 - a[1].shape[1], M))], 1) for a in q]), "sig": np.stack([np.repeat(a[2].numpy()[None], runs, 0) for a in q])}
