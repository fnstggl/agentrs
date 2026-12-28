"""Nested acquisition episodes for training: rows in a fixed order, coordinates of the first eight rows for everything (as in the forks), disjoint questions that are scored after every chunk.
Only the training tables (their experience part) and the training mechanisms; every episode depends on its key alone."""
import numpy as np
import torch

from ..investigation import episodes as E
from . import coords as CO

_BANK = []


def bank():
    if not _BANK:
        _BANK.append(E.Bank("train"))
    return _BANK[0]


def pack8(items, N, first=8):
    """[items] with N learning rows -> arrays in the coordinates of the first ``first`` rows"""
    B, q = len(items), len(items[0]["y"]) - N
    X, y = np.zeros((B, N + q, E.D), np.float32), np.zeros((B, N + q), np.int64)
    for i, it in enumerate(items):
        X[i], y[i] = CO.apply(it["X"], *CO.fit(it["X"][:first]), E.D), it["y"]
    return {"X": torch.as_tensor(X[:, :N]), "y": torch.as_tensor(y[:, :N]), "Xq": torch.as_tensor(X[:, N:]), "yq": torch.as_tensor(y[:, N:]), "d": torch.tensor([it["X"].shape[1] for it in items]),
            "k": torch.tensor([it["k"] for it in items]), "tag": [it["tag"] for it in items]}


def draw(key, B, N=64, q=64, mix=0.5, wrong=False):
    """``wrong``: labels of another problem, in the same places (nothing to learn but shares and habits)"""
    it = E.items(("v3 stream", *key), B, N, q, mix, bank() if mix else None, 0)
    if wrong:
        it = [dict(t, y=it[(i + 1) % B]["y"], k=it[(i + 1) % B]["k"]) for i, t in enumerate(it)]
    return pack8(it, N)
