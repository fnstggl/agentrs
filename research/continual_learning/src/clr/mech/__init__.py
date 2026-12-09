"""clr.mech — label-free mechanism discovery, versioning, change detection and recurrence (RES-E, workstream E).

  nig        conjugate NIG statistics, Student-t predictive, FreshTracker (run-length predictive)
  features   immutable per-parent-set feature maps (RES-G content-hashed random families)
  structure  sparse parent-set search (exact Bayesian evidence + sparsity prior)
  detect     GLR / BOCPD / CUSUM / PPC monitors
  learner    MechLearner (six-step protocol, provisional/confirmed versions, merges, re-splits, context association)
  labelled   LabelledMechLearner (E-B10 level 1 upper bound: declared parents + ids)
  identify   causal-vs-predictive labelling of learned parent sets (identification assumptions + checks)
  baselines  X3 VFML prototype wrapper (end-to-end, no evaluator windows), discounted ridge, oracle-segmented ridge
  factory    evalx learner factories
Progress: PROGRESS.md; proposed KB lines: KB_ENTRIES.md.
"""
from .learner import MechConfig, MechLearner
from .nig import NIG, FreshTracker

__all__ = ["MechConfig", "MechLearner", "NIG", "FreshTracker"]
