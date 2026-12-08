"""Learner factories callable in the learner process: factory(public_spec, **kwargs) -> clr.core.Learner.

public_spec = {"in_dim", "out_dim", "kind"} (the only facts about the episode a learner may use to size itself).
"""
from __future__ import annotations

from typing import Any


def build(public_spec: dict, key: str, seed: int = 0, **kw: Any):
    """key "analytic": clr.analytic.AnalyticLearner over FeatureMap(kind, in_dim, width, seed) (kw: kind, width, lam,
    gamma); any other key: clr.neural.REGISTRY[key](in_dim, out_dim, kind, seed=seed, **kw)."""
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    if key == "analytic":
        from ..analytic import AnalyticLearner, FeatureMap
        fm = FeatureMap(kw.get("kind", "relu"), in_dim, int(kw.get("width", 1024)), seed=seed,
                        scale=float(kw.get("scale", 1.0)))
        return AnalyticLearner(fm, out_dim, lam=float(kw.get("lam", 1.0)), gamma=float(kw.get("gamma", 1.0)),
                               classification=kind == "classification")
    from ..neural import REGISTRY
    from ..neural_base import set_threads
    set_threads(1)
    kw = dict(kw)
    for k in ("hidden", "col_hidden"):
        if k in kw:
            kw[k] = tuple(kw[k])
    return REGISTRY[key](in_dim, out_dim, kind, seed=seed, **kw)
