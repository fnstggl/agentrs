"""Learner factories for clr.evalx (called in the learner process): factory(public_spec, **kwargs) -> Learner."""
from __future__ import annotations

from typing import Any


def build(public_spec: dict, key: str = "txn", seed: int = 0, **kw: Any):
    """key "txn": clr.protect.constrained.TransactionalLearner(in_dim, out_dim, kind, seed=seed, **kw)."""
    import torch
    torch.set_num_threads(1)
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    if key == "txn":
        from .constrained import TransactionalLearner
        kw = dict(kw)
        if "hidden" in kw:
            kw["hidden"] = tuple(kw["hidden"])
        return TransactionalLearner(in_dim, out_dim, kind, seed=seed, **kw)
    raise KeyError(key)
