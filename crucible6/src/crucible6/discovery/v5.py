"""v5 learners in the discovery engine (docs/INTERFACE_CONTRACTS_v5.md, WS-LI; protocol section 10). EVALUATOR-SIDE.

* `arm_from_v5(name, learners)`: a verifier Arm from v5 learners (one per learner seed). Each learner is held only
  through `learners.interface.FrozenView` (update / load_checkpoint / consolidate raise EvaluationViolation; observe
  is forwarded for episode state after the D6-90 ruling), its checkpoint bytes are taken with save_checkpoint() and
  re-hashed after verification, and
  its acting runs through its `fused_core()` (the learn.base functional API) in the jitted engine with the frozen
  ``policy_params(learner.state)``. Object-path learners (no fused core) are refused for now (protocol O6).
* `applicability(learner, level)`: D1 / D2 need the declared capabilities (levels.applicability over
  learner.capabilities()); UNAVAILABLE is distinct from a FAILED verification.
* `capability_probe(learner, name, *args)`: learners.interface.call_capability on a FrozenView (ok / unavailable /
  failed), for the D1 / D2 predictor adapters.
* `trajectory_from_evaluator_records(...)`: a PARTIAL detector record from the harness's evaluator-side
  EvaluatorRecord stream (env.experience; VecEnv info: valid, chem_step) and the actions taken. Fields the stream does
  not carry (attributed reaction, per-reaction counts, positions, carried units) are listed in
  header["missing_fields"] and the detector skips the analyses that need them.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .. import schema


def _frozen(learner):
    from ..learners.interface import FrozenView
    return learner if isinstance(learner, FrozenView) else FrozenView(learner)


def arm_from_v5(name: str, learners: dict, tag: str | None = None):
    from .verifier import Arm
    if not learners:
        raise ValueError("no learners")
    cores, params, blobs = {}, {}, {}
    for seed, L in sorted(learners.items()):
        fv = _frozen(L)
        core = fv.fused_core()
        if core is None:
            raise NotImplementedError(f"{name} seed {seed}: object-path learner (no fused_core); the discovery engine "
                                      "runs fused cores only for now (protocol O6)")
        blobs[seed] = fv.save_checkpoint()
        params[seed] = core.policy_params(fv.state)
        cores[seed] = core
    first = next(iter(cores.values()))
    for seed, c in cores.items():
        if type(c) is not type(first) or (hasattr(c, "header") and c.header().get("hparams") != first.header().get(
                "hparams")):
            raise ValueError(f"{name}: seed {seed} has a different architecture; one arm = one architecture")
    return Arm(name, first, params, tag=tag or f"v5/{name}", checkpoint_bytes=blobs,
               checkpoint_sha256={s: hashlib.sha256(b).hexdigest() for s, b in blobs.items()})


def applicability(learner, level: str) -> str:
    from . import levels as LV
    return LV.applicability(level, learner.capabilities())


def capability_probe(learner, name: str, *args, **kw):
    from ..learners.interface import call_capability
    return call_capability(_frozen(learner), name, *args, **kw)


def trajectory_from_evaluator_records(cfg, actions: list, records: list, run_id: str, learner_id: str,
                                      checkpoint: dict | None, transition_offset: int | None = None):
    """actions: per step int [B, A]; records: per step env.experience.EvaluatorRecord. With `transition_offset` (the
    learner's lifetime transitions before the first step) the record carries exact transition indices (active
    agent transitions, contract v5 section 4 / Part III section 11)."""
    from .trajectory import TRAJ_SCHEMA, TrajectoryRecord
    acts = np.stack([np.asarray(a, np.int32) for a in actions])                  # [T, B, A]
    valid = np.stack([np.asarray(r.info["valid"], bool) for r in records])
    if "chem_step" not in records[0].info:
        raise ValueError("the evaluator records carry no chem_step (credited chemistry per agent)")
    cred = np.stack([np.rint(np.asarray(r.info["chem_step"], np.float64)).astype(np.int32) for r in records])
    T, B, A = acts.shape
    rec = {"actions": acts, "valid": valid, "credited": np.where(valid, cred, 0),
           "ok": np.zeros((T, B, A), np.int8), "r_star": np.full((T, B, A), -1, np.int16),
           "react_tried": valid & (acts == schema.a_react(cfg)),
           "denergy": np.zeros((T, B, A), np.int32), "energy": np.zeros((T, B, A), np.int32),
           "pos": np.zeros((T, B, A, 2), np.int16), "dir": np.zeros((T, B, A), np.int8),
           "carry_units": np.zeros((T, B, A), np.int16), "obs_proj": np.zeros((T, B, A, 2))}
    exact = transition_offset is not None
    if exact:
        per_step = valid.reshape(T, -1).sum(1)
        start = int(transition_offset) + np.concatenate([[0], np.cumsum(per_step)[:-1]])
        rec["transition_index"] = np.repeat(start[:, None], B, axis=1).astype(np.int64)
    header = {"schema": TRAJ_SCHEMA, "run_id": run_id, "learner_id": learner_id, "checkpoint": checkpoint,
              "source": "training", "exact_transitions": exact, "aliases": [f"slot{b}" for b in range(B)],
              "missing_fields": ["ok", "r_star", "denergy", "energy", "pos", "dir", "carry_units", "obs_proj",
                                 "rx_cell", "rx_agent", "params"]}
    return TrajectoryRecord(header, rec, {}, [], cfg)
