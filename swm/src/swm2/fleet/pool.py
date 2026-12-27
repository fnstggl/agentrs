"""Problems drawn beforehand by the CPU code of ``investigation.episodes`` and kept on the device as one block of tensors.

Every entry is one problem of its own named stream with its own number ``n`` of learning rows; classes, inputs, means and scales come from these n rows only
(``episodes.pack``). Which entries an experiment uses is decided by index streams named by keys (``index``), so arms that share a key see identical problems and
no order of calls matters. The sealed split ``final`` cannot be built here."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

from ..investigation import episodes as E
from ..investigation import sources as S

DIR = os.path.join(S.CACHE, "pools")
N, Q = 256, 128
SIZES = (32, 48, 64, 96, 128, 192, 256)
KIND = {"practice": dict(split="train", part=0, fams=E.TRAIN_FAM, count=49152), "near": dict(split="train", part=1, fams=E.TRAIN_FAM, count=12288),
        "develop": dict(split="held", part=0, fams=E.HELD_FAM, count=12288), "unseen": dict(split="held", part=1, fams=E.HELD_FAM, count=24576)}


def _one(kind, i, bank):
    c = KIND[kind]
    for attempt in range(20):                                                                # small tables cannot give many rows from one part; a smaller problem is drawn then
        r = S.rng("fleet pool", kind, i, attempt)
        n = int(r.choice(SIZES))
        try:
            it = E.items(("fleet", kind, i, attempt), 1, n, Q, 0.5, bank, c["part"], c["fams"])
        except RuntimeError:
            continue
        p = E.pack(it, n)
        return n, p["X"][0], p["y"][0], p["Xq"][0], p["yq"][0], int(p["k"][0]), int(p["d"][0]), p["tag"][0]
    raise RuntimeError("no problem")


def _part(a):
    kind, lo, hi = a
    bank = E.Bank(KIND[kind]["split"])
    out = {"X": np.zeros((hi - lo, N, E.D), np.float32), "y": np.zeros((hi - lo, N), np.int64), "Xq": np.zeros((hi - lo, Q, E.D), np.float32), "yq": np.zeros((hi - lo, Q), np.int64),
           "n": np.zeros(hi - lo, np.int64), "k": np.zeros(hi - lo, np.int64), "d": np.zeros(hi - lo, np.int64)}
    tag = []
    for j, i in enumerate(range(lo, hi)):
        n, X, y, Xq, yq, k, d, t = _one(kind, i, bank)
        out["X"][j, :n], out["y"][j, :n], out["Xq"][j], out["yq"][j], out["n"][j], out["k"][j], out["d"][j] = X, y, Xq, yq, n, k, d
        tag.append(t)
    return out, tag


def build(kind, procs=6, chunk=512):
    import multiprocessing as mp
    c = KIND[kind]["count"]
    with mp.get_context("fork").Pool(procs) as p:
        parts = p.map(_part, [(kind, a, min(a + chunk, c)) for a in range(0, c, chunk)], chunksize=1)
    d = {k: torch.as_tensor(np.concatenate([x[0][k] for x in parts])) for k in parts[0][0]}
    tags = [t for x in parts for t in x[1]]
    names = sorted(set(tags))
    d["origin"], d["names"] = torch.tensor([names.index(t) for t in tags]), names
    d["digest"] = hashlib.sha256(b"".join(d[k].numpy().tobytes() for k in ("X", "y", "Xq", "yq", "n", "k"))).hexdigest()[:16]
    d["novel"] = torch.as_tensor(novelty(d))
    os.makedirs(DIR, exist_ok=True)
    torch.save(d, os.path.join(DIR, kind + ".pt.tmp"))
    os.replace(os.path.join(DIR, kind + ".pt.tmp"), os.path.join(DIR, kind + ".pt"))
    return d


def novelty(d):
    """Per problem: how many DIFFERENT judging rows (inputs and answer) do not occur among its learning rows. Known to the evaluator only (R000006/F19)."""
    out = np.zeros(len(d["n"]), np.int64)
    X, y, Xq, yq, n = (d[k].numpy() for k in ("X", "y", "Xq", "yq", "n"))
    for i in range(len(out)):
        row = lambda A, b: {r.tobytes() for r in np.column_stack([A, b.astype(np.float32)]) + 0.0}
        out[i] = len(row(Xq[i], yq[i]) - row(X[i, :n[i]], y[i, :n[i]]))
    return out


LEAST = 32                                                                                   # problems with fewer novel judging rows are not used for judging; their number is reported


class Pool:
    def __init__(self, kind, device="cuda", dtype=torch.float32):
        d = torch.load(os.path.join(DIR, kind + ".pt"), map_location="cpu", weights_only=True)
        self.kind, self.names, self.digest, self.size = kind, d["names"], d["digest"], len(d["n"])
        self.cpu_n, self.origin, self.novel = d["n"].numpy(), d["origin"].numpy(), d["novel"].numpy()
        self.judging = kind != "practice"
        self.t = {k: v.to(device, dtype if v.is_floating_point() else None) for k, v in d.items() if torch.is_tensor(v)}

    def index(self, *key, shape, least=0, most=10 ** 9):
        """Problems for one named stream; ``least``/``most`` restrict the number of learning rows."""
        ok = np.flatnonzero((self.cpu_n >= least) & (self.cpu_n <= most) & (not self.judging or self.novel >= LEAST))
        return ok[S.rng("pool index", self.kind, *key).integers(len(ok), size=shape)]


if __name__ == "__main__":
    import sys
    import time
    for k in sys.argv[1:] or KIND:
        t = time.time()
        d = build(k)
        print(k, len(d["n"]), d["digest"], len(d["names"]), "origins", round(time.time() - t), "s", flush=True)
