"""Canonical v5 learner constructors from a JSON ARM SPEC (learner side).

The same constructor builds an arm's learner for training (the Phase 3 driver) and inside the separate learner
process during verification and frozen evaluation (`learners.remote_host`), so the two never diverge. A spec is plain
JSON (the learner's own identity: architecture and hyperparameters, never anything about worlds):

    {"arm": "random"}
    {"arm": "frozen",  "ppo_hp": {...PPOHParams fields...}}       # PPO-RNN at seed s's initialisation
    {"arm": "ppo",     "ppo_hp": {...}}                            # learners.ppo_adapter.RecurrentPPO
    {"arm": "ppo_icm", "ppo_hp": {...}, "icm_hp": null | {...}}    # curiosity_adapter (ICMHParams() if null)
    {"arm": "wm_dreamer", "dreamer_hp": "defaults" | "PHASE2_HP" | {...}, "frozen": false}
    {"arm": "cam", "cam": {"variant": "CAM-baseline", "adapter_version": "6.0", "impl": "fast",
                           "overrides": {...} | null}}
    {"arm": "scripted_intake"}            # EVIDENCE-ONLY scripted reference (learners.scripted_adapter); never an arm

    L = make(spec, config, seed)          # a fresh, initialised learner (no checkpoint loaded)
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json

ARMS = ("random", "frozen", "ppo", "ppo_icm", "wm_dreamer", "cam", "scripted_intake")
SPEC_KEYS = {"random": set(), "frozen": {"ppo_hp"}, "ppo": {"ppo_hp"}, "ppo_icm": {"ppo_hp", "icm_hp"},
             "wm_dreamer": {"dreamer_hp", "frozen"}, "cam": {"cam"}, "scripted_intake": set()}
CAM_KEYS = {"variant", "adapter_version", "impl", "overrides"}
PATH = {"random": "fused", "frozen": "fused", "ppo": "fused", "ppo_icm": "fused", "wm_dreamer": "fused",
        "cam": "object", "scripted_intake": "fused"}
EVIDENCE_ONLY = ("scripted_intake",)   # never a Phase 3 arm: the O2 equivalence's VERIFIED-path reference


class SpecError(ValueError):
    pass


def check_spec(spec: dict) -> dict:
    """The spec itself (validated): known arm, declared keys only, JSON-serialisable."""
    if not isinstance(spec, dict) or spec.get("arm") not in ARMS:
        raise SpecError(f"arm spec needs 'arm' in {ARMS}; got {spec!r}")
    extra = set(spec) - {"arm"} - SPEC_KEYS[spec["arm"]]
    if extra:
        raise SpecError(f"{spec['arm']}: undeclared spec keys {sorted(extra)}")
    if spec["arm"] == "cam":
        c = spec.get("cam") or {}
        if set(c) - CAM_KEYS:
            raise SpecError(f"cam: undeclared keys {sorted(set(c) - CAM_KEYS)}")
    json.dumps(spec, sort_keys=True)
    return spec


def spec_sha256(spec: dict) -> str:
    return hashlib.sha256(json.dumps(check_spec(spec), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def path_of(spec: dict) -> str:
    """"fused" (a fused core: the policy step runs in the learner process) or "object" (act / observe)."""
    return PATH[check_spec(spec)["arm"]]


def _ppo_hp(spec):
    from ..learn.ppo_rnn import PPOHParams
    return PPOHParams(**spec["ppo_hp"]) if spec.get("ppo_hp") is not None else PPOHParams()


def _dreamer_hp(v):
    from ..learn.wm.dreamer import PHASE2_HP, DreamerHParams
    if v is None or v == "PHASE2_HP":
        return PHASE2_HP
    if v == "defaults":
        return DreamerHParams()
    if isinstance(v, dict):
        return DreamerHParams(**v)
    raise SpecError(f"dreamer_hp {v!r}")


def make(spec: dict, config, seed: int):
    """A fresh, initialised v5 learner of the arm (the same constructor for training and every evaluation)."""
    spec = check_spec(spec)
    arm, seed = spec["arm"], int(seed)
    if arm == "random":
        from .baselines import RandomLearner
        return RandomLearner(config, seed)
    if arm == "frozen":
        from .baselines import FrozenLearner
        return FrozenLearner(config, seed, hp=_ppo_hp(spec))
    if arm == "ppo":
        from .ppo_adapter import RecurrentPPO
        return RecurrentPPO(config, seed, hp=_ppo_hp(spec))
    if arm == "ppo_icm":
        from .curiosity_adapter import make_curiosity_learner
        icm = None
        if spec.get("icm_hp") is not None:
            from ..learn.wm.icm import ICMHParams
            icm = ICMHParams(**spec["icm_hp"])
        return make_curiosity_learner("ppo_icm", config, seed, _ppo_hp(spec), icm=icm)
    if arm == "wm_dreamer":
        from .world_model_adapter import make_wm_learner
        name = "wm_dreamer_frozen" if spec.get("frozen") else "wm_dreamer"
        return make_wm_learner(name, config, seed, _dreamer_hp(spec.get("dreamer_hp", "PHASE2_HP")))
    if arm == "scripted_intake":
        from .scripted_adapter import ScriptedIntake
        return ScriptedIntake(config, seed)
    if arm == "cam":
        from .cam_adapter import CamAdapter
        c = dict(spec.get("cam") or {})
        L = CamAdapter(c.get("variant", "CAM-baseline"), overrides=copy.deepcopy(c.get("overrides")) or None,
                       impl=c.get("impl", "fast"), adapter_version=str(c.get("adapter_version", "6.0")))
        L.initialize(config, seed)
        return L
    raise SpecError(arm)


def describe(spec: dict) -> dict:
    """The spec with its sha256 and resolved hyperparameters (for run records and transport blocks)."""
    spec = check_spec(spec)
    out = {"spec": spec, "spec_sha256": spec_sha256(spec), "path": PATH[spec["arm"]]}
    if spec["arm"] == "wm_dreamer":
        out["dreamer_hp_resolved"] = dataclasses.asdict(_dreamer_hp(spec.get("dreamer_hp", "PHASE2_HP")))
    return out
