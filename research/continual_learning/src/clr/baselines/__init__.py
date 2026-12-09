"""clr.baselines — Round-5 baseline arms as clr.evalx learner factories (owner EVAL-P5).

    factory "clr.baselines:build", kwargs {"arm": <name>, ...knobs..., ...hyper-parameters}

Arms (DIRECTIVE Part 5 §27; reviews/R5/PLAN.md "Arms"):
  replay      MLP + reservoir experience replay            clr.neural_replay.Replay (unchanged)
  derpp       DER++ (Buzzega et al. 2020)                  clr.neural_replay.DERpp (unchanged)
  ridge       exact RF ridge, no protection (gamma = 1)    clr.analytic.AnalyticLearner via learners.RFRidge
  ridge_disc  discounted RF ridge (per-sample gamma < 1)    idem, gamma tuned on dev seeds
  knn         k-NN over a reservoir of raw samples          memory.KNN (retrieval, E-B11 memory-only control)
  hashmap     plain LSH-signature hash map ("dict")         memory.HashMap (E-B2 / E-B12-capacity only)
  fresh       MLP re-initialised at every boundary          learners.FreshPerTask (plasticity reference, uses
                                                            boundaries: run in setting "boundaries")
  joint       retrain from scratch on all stored data       learners.JointEvery (upper-bound reference, uses
                                                            boundaries, unbounded memory)
  mech        RES-E label-free mechanism learner            clr.mech.learner.MechLearner; layout parsed from the
                                                            PUBLIC x_layout string (or None) by layouts.py
Every size knob (RF width D, MLP hidden width + buffer rows, kNN / hash-map capacity) is fixed by the byte rule in
``sizing.py`` from the public spec and a byte budget, using the evaluator's own measurement (clr.evalx.accounting)
of a filled state; the evaluator re-measures at every row and flags a cell over budget. Tuning grids
(``grids.py``) have at most 4 configurations per arm (equal tuning budget, ADV-FAIR on REX/VCEN) and are evaluated
on dev seeds only (R5-TUNE-* manifests).
"""
from __future__ import annotations

from typing import Any

ARMS = ("replay", "derpp", "ridge", "ridge_disc", "knn", "hashmap", "fresh", "joint", "mech")
NEEDS_BOUNDARIES = ("fresh", "joint")


def build(public_spec: dict, arm: str, seed: int = 0, **kw: Any):
    """Learner-process factory: factory(public_spec, arm=..., seed=..., **kw)."""
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    kw = dict(kw)
    for k in ("hidden",):
        if k in kw:
            kw[k] = tuple(int(h) for h in kw[k])
    if arm in ("ridge", "ridge_disc"):
        from .learners import RFRidge
        return RFRidge(in_dim, out_dim, kind, seed=seed, **kw)
    if arm == "knn":
        from .memory import KNN
        return KNN(in_dim, out_dim, kind, seed=seed, **kw)
    if arm == "hashmap":
        from .memory import HashMap
        return HashMap(in_dim, out_dim, kind, seed=seed, **kw)
    if arm == "mech":
        from .layouts import build_mech
        return build_mech(public_spec, seed=seed, **kw)
    from ..neural_base import set_threads
    set_threads(1)
    if arm == "replay":
        from ..neural_replay import Replay
        return Replay(in_dim, out_dim, kind, seed=seed, **kw)
    if arm == "derpp":
        from ..neural_replay import DERpp
        return DERpp(in_dim, out_dim, kind, seed=seed, **kw)
    if arm == "fresh":
        from .learners import FreshPerTask
        return FreshPerTask(in_dim, out_dim, kind, seed=seed, **kw)
    if arm == "joint":
        from .learners import JointEvery
        return JointEvery(in_dim, out_dim, kind, seed=seed, **kw)
    raise KeyError(f"unknown baseline arm {arm!r}; known: {ARMS}")


__all__ = ["ARMS", "NEEDS_BOUNDARIES", "build"]
