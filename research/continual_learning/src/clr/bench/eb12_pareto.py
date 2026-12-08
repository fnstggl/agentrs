"""E-B12 — fixed-memory Pareto frontier counting ALL persistent state (DIRECTIVE Part 5 §25 E-B12, §27 matching).

A budget-sweep SPECIFICATION around a base family (default E-B4; E-B2 for pure capacity; E-B8 for long horizons).
The generator returns the base episode re-labelled "E-B12" with ``protocol["memory"]``; the hidden structure is the
base family's.

Accounting rule (normative)
---------------------------
persistent_bytes(t) = bytes of EVERYTHING the learner needs to resume training and to predict after a restart at
event t (E-B11 procedure): model parameters; optimiser state (Adam moments, step counters); sufficient statistics
(S, B, counts); replay buffers / raw archives (inputs AND targets, at their stored dtype); routing / gating state;
mechanism / feature registries; indexes; retained checkpoints or snapshots; Fisher matrices, bases, projections;
RNG states. Arrays regenerated from a seed count as zero ONLY if regenerated bit-identically and verified by a
content hash at load time (as clr.analytic.FeatureMap does); they are then reported as "regenerable" and the frontier
is drawn twice: "strict" (everything counted) and "regenerable-excluded". The budget constraint is on the MAXIMUM of
persistent_bytes over the whole run (not the final value).

Sweep: for every budget B in ``budgets_bytes`` each architecture is configured (by its own documented rule, fixed
before the run, tuned only on dev seeds) so that max_t persistent_bytes(t) <= B; a run exceeding B is EXCLUDED at
that budget (recorded, not silently reconfigured). Report per budget: final mean sealed score, worst-capability
forgetting, new-capability acquisition, novel-combination score; the Pareto set over (bytes, score); and compute
(train FLOPs, inference FLOPs) alongside, since memory and compute cannot both be matched.
"""
from __future__ import annotations

import copy

from .contract import Episode, resolve

FAMILY, VERSION = "E-B12", "1"

DEFAULTS = dict(base="E-B4", base_config={}, budgets_bytes=[16384, 65536, 262144, 1048576, 4194304])
KNOBS = {"base": "base family id", "base_config": "base family config",
         "budgets_bytes": "persistent-memory budgets (bytes, max over the run)"}
PRESETS = {"calib": {}, "capacity": dict(base="E-B2"), "long": dict(base="E-B8")}

ACCOUNTED = ["parameters", "optimizer_state", "sufficient_statistics", "replay_or_archive", "routing_state",
             "registries", "indexes", "checkpoints", "fisher_bases_projections", "rng_state"]


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    from . import FAMILIES
    base = FAMILIES[cfg["base"]].make(dict(cfg["base_config"]), seed)
    ep = copy.copy(base)
    ep.family, ep.version, ep.config = FAMILY, VERSION, {**cfg, "base_resolved": base.config}
    ep.protocol = {**base.protocol, "metrics": ["C", "D", "G"],
                   "memory": {"budgets_bytes": list(cfg["budgets_bytes"]), "constraint": "max over run",
                              "accounted": ACCOUNTED, "frontiers": ["strict", "regenerable-excluded"],
                              "over_budget": "exclude and record", "also_report": ["train_flops", "infer_flops"]}}
    ep.private = {**base.private, "base_family": cfg["base"]}
    return ep
