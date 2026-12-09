"""clr.evalx learner factories for RES-E (called in the learner process as factory(public_spec, **kwargs))."""
from __future__ import annotations


def build(public_spec: dict, learner: str = "mech", seed: int = 0, layout=None, **cfg):
    """learner "mech": clr.mech.MechLearner(in_dim, out_dim, layout, seed, **cfg). ``layout`` must be derived from
    PUBLIC information only (the manifest states how)."""
    in_dim, out_dim = int(public_spec["in_dim"]), int(public_spec["out_dim"])
    if learner == "mech":
        from .learner import MechLearner
        return MechLearner(in_dim, out_dim, layout=layout, seed=seed, **cfg)
    raise KeyError(learner)
