"""Owner of the judging rows for specialists. Hands out the learning rows, takes weights or forecasts, returns losses.

``Exam(kind, B)`` fixes problems once with ``POOL`` learning rows; ``public(n)`` is the same problem with its first n rows (nested, so a curve over n is a
curve and not a sequence of different problems). Judging answers never leave this object. Problems of the final split open only when the code
below and the raw files still have the digests written down in a freeze.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

from . import child as CH
from . import episodes as E
from . import sources as S

FREEZE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation", "FREEZE_FINAL.json"))
KINDS = {"known": ("train", 1, 1.0, E.TRAIN_FAM), "tables": ("held", "all", 1.0, E.TRAIN_FAM), "final": ("final", "all", 1.0, E.TRAIN_FAM), "mech": ("held", "all", 0.0, E.TRAIN_FAM), "newmech": ("held", "all", 0.0, E.HELD_FAM)}


_HERE = os.path.dirname(os.path.abspath(__file__))
CODE = (_HERE, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "experiments", "swm3", "investigation")))


def digest(split="final"):
    """Everything that can change a result: the whole package with every policy, and the runners (R000006/F19), not only the files that make and judge problems."""
    return {"code": {f"{os.path.basename(d)}{i}/{f}": hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() for i, d in enumerate(CODE) for f in sorted(os.listdir(d)) if f.endswith(".py")},
            "raw": E.manifest(split)}


def freeze(path=FREEZE, **note):
    if os.path.exists(path):
        raise RuntimeError("a freeze exists and is not replaced")
    json.dump(dict(digest(), note=note), open(path, "w"), indent=1)


def signature(X):
    """Content of one problem whatever the order of its rows and columns."""
    A = np.sort(np.nan_to_num(np.asarray(X, float), nan=-9.87e30).round(6), 1)
    return hashlib.sha1(A[np.lexsort(A.T[::-1])].tobytes()).hexdigest()[:16]


class Exam:
    _banks = {}

    def __init__(self, kind, B=128, salt=0, q=128, freeze_path=FREEZE, bank=None):
        split, part, mix, fams = KINDS[kind]
        if kind == "final":
            f = json.load(open(freeze_path)) if os.path.exists(freeze_path) else None
            if f is None or {k: f[k] for k in ("code", "raw")} != digest():
                raise RuntimeError("final problems stay closed: no freeze, or code or raw data differ from it")
        if mix and bank is None:
            bank = Exam._banks.get(split) or Exam._banks.setdefault(split, E.Bank(split))
        self.kind, self.B, self.salt = kind, B, salt
        self.__items = E.items(("eval", kind, salt), B, E.POOL, q, mix, bank, part, fams)
        self.tag = [t["tag"] for t in self.__items]
        self.overlap = E.overlap(self.__items, E.POOL)                                       # travels with the scores, never with ``public``
        self.unit = [f"{t['table']}|{t['target']}" for t in self.__items]                     # problems of one table are not independent
        self.each = [signature(t["X"]) for t in self.__items]                                # content; ``ids`` below are row numbers only and say nothing about invented problems (ledger V37)
        self.content = hashlib.sha1("".join(self.each).encode()).hexdigest()[:16]
        self.ids = hashlib.sha1(b"".join(np.asarray(t["ids"][:E.POOL]).tobytes() for t in self.__items)).hexdigest()[:12]

    def _all(self, n):
        return {k: (torch.as_tensor(v) if k != "tag" else v) for k, v in E.pack(self.__items, E.POOL, n).items()}

    def public(self, n):
        e = self._all(n)
        return {k: e[k] for k in ("X", "y", "d", "k", "tag")}

    def _score(self, lp, y):
        return -torch.gather(lp, 2, y[..., None])[..., 0].mean(1).numpy(), (lp.argmax(-1) == y).float().mean(1).numpy()

    @torch.no_grad()
    def grade(self, n, P, w):
        """Weights of K networks per problem [B*K, ...] and their log shares [B, K] -> (log loss [B], accuracy [B]) of the averaged forecast."""
        e, K = self._all(n), w.shape[1]
        have = (torch.arange(E.C)[None] < e["k"][:, None]).repeat_interleave(K, 0)
        z = torch.log_softmax(CH.forward([p.detach() for p in P], e["Xq"].repeat_interleave(K, 0), have), -1).reshape(self.B, K, -1, E.C)
        return self._score(torch.logsumexp(z + w.detach()[:, :, None, None], 1), e["yq"])

    @torch.no_grad()
    def grade_forecast(self, n, f):
        """``f(i, X)`` -> class probabilities [q, k] for the inputs of problem i."""
        e = self._all(n)
        lp = torch.full((*e["yq"].shape, E.C), -1e9)
        for i in range(self.B):
            p = np.clip(f(i, e["Xq"][i].numpy()), 1e-4, 1)
            lp[i, :, :p.shape[1]] = torch.as_tensor(np.log(p / p.sum(1, keepdims=True)), dtype=torch.float32)
        return self._score(lp, e["yq"])
