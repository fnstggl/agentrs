"""Learner factory for clr.evalx: factory(public_spec, **kwargs) -> RoutedLearner (the oracle router is refused)."""
from __future__ import annotations


def build(public_spec: dict, router: str = "bayes", seed: int = 0, **kw):
    if router == "oracle":
        raise ValueError("the oracle router is a diagnostic upper bound and cannot run end to end")
    from .routers import RoutedLearner
    return RoutedLearner(int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"],
                         router=router, seed=seed, **kw)
