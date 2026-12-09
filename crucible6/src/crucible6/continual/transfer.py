"""Phase-boundary transfer operators (docs/CONTINUAL_PROTOCOL.md section 7). HARNESS SIDE.

    L_next, info = apply("weight_only", L_prev, make_learner, seed, initial_checkpoint, phase=k)

Each operator maps the learner at the end of phase k-1 to the learner that starts phase k. Episode state is always
reset by the harness when the new environment starts. `info` records what was carried, what was reset, and whether
prior experience is inherited (accounting, section 1). An operator that a learner cannot support raises
OperatorUnavailable (reported as UNAVAILABLE, never approximated).

* continual      the same object (weights, optimiser, replay, RNG, accounting meta);
* fresh          a fresh learner restored from the seed's RECORDED initial checkpoint (L4-T SCRATCH); prior 0;
* weight_only    fresh learner + the weights and weight-like statistics (target networks, normalisers: WS-WM `extra`
                 except the replay buffer); optimiser, recurrent state, replay, update count and update RNG fresh;
* permuted       weight_only, then every weight tensor permuted (L4-T PERM rule per leaf, phase-salted);
* replay_flush   the same object with its replay buffer emptied (learners whose `extra` holds a replay buffer `rb`).
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np

OPERATORS = ("continual", "fresh", "weight_only", "permuted", "replay_flush")
RUN_CONDITIONS = OPERATORS          # conditions with their own training runs; frozen_weights / joint are derived / other
PERM_BASE = 70_000                  # L4-T: np.random.default_rng(70_000 + 100 * seed + leaf_index); + 1e6 * phase here


class OperatorUnavailable(NotImplementedError):
    pass


def _is_core_adapter(L) -> bool:
    """A v5 adapter over a learn.base functional core with a dict learner state (learners.baselines.CoreAdapter:
    PPO, random, frozen; learners.world_model_adapter.CoreLearner: WS-WM Dreamer / MPC, PPO + curiosity)."""
    return getattr(L, "core", None) is not None and isinstance(getattr(L, "state", None), dict) and \
        callable(getattr(L.core, "hparams", None))


def _is_cam(L) -> bool:
    try:
        from ..learners.cam_adapter import CamAdapter
    except Exception:  # noqa: BLE001 - torch / vendored sl absent
        return False
    return isinstance(L, CamAdapter)


def restore_initial(make_learner, seed: int, initial: bytes):
    """A fresh learner restored from the recorded initial checkpoint (and checked against a regeneration)."""
    L = make_learner(int(seed))
    regen = hashlib.sha256(L.save_checkpoint()).hexdigest()
    if regen != hashlib.sha256(initial).hexdigest():
        raise RuntimeError("the learner's regenerated initial state differs from the recorded initial checkpoint")
    L.load_checkpoint(initial)
    return L


def _weights_core(prev, new) -> list:
    """Copy weights (state["params"]) and the weight-like part of state["extra"] (everything but the replay buffer
    "rb", which stays fresh) from prev into new (both CoreAdapters of the same core class). Returns the reset keys."""
    if type(prev.core) is not type(new.core) or prev.core.hparams() != new.core.hparams():
        raise OperatorUnavailable("weight transfer needs the same core class and hyperparameters")
    if "params" not in prev.state:
        raise OperatorUnavailable(f"{prev.name}: no trainable parameters (state['params'])")
    st = dict(new.state)
    st["params"] = prev.state["params"]
    reset = [k for k in new.state if k not in ("params", "extra")]
    if "extra" in prev.state:
        ex = dict(prev.state["extra"])
        if isinstance(ex, dict) and "rb" in ex:
            ex["rb"] = new.state["extra"]["rb"]
            reset.append("extra.rb")
        st["extra"] = ex
    new.state = st
    return reset


def _weights_cam(prev, new) -> list:
    if prev.variant != new.variant:
        raise OperatorUnavailable("weight transfer needs the same CAM variant")
    new.model.load_state_dict(prev.model.state_dict())
    return ["optimiser", "experience chunks (open / ready)", "rng", "belief / episodic memory / skill (episode state)",
            "dt_ref (running discount reference)"]


def _permute_core(new, seed: int, phase: int) -> int:
    import jax
    leaves, treedef = jax.tree_util.tree_flatten(new.state["params"])
    out = []
    for i, x in enumerate(leaves):
        a = np.asarray(x)
        rng = np.random.default_rng(PERM_BASE + 100 * int(seed) + i + 1_000_000 * int(phase))
        out.append(jax.numpy.asarray(a.reshape(-1)[rng.permutation(a.size)].reshape(a.shape), dtype=a.dtype))
    new.state = dict(new.state, params=jax.tree_util.tree_unflatten(treedef, out))
    return len(leaves)


def _permute_cam(new, seed: int, phase: int) -> int:
    import torch
    sd = new.model.state_dict()
    out = {}
    for i, (k, v) in enumerate(sd.items()):
        rng = np.random.default_rng(PERM_BASE + 100 * int(seed) + i + 1_000_000 * int(phase))
        if v.dtype.is_floating_point:
            flat = v.reshape(-1)
            out[k] = flat[torch.as_tensor(rng.permutation(flat.numel()))].reshape(v.shape).clone()
        else:
            out[k] = v
    new.model.load_state_dict(out)
    return len(sd)


def _inherit_meta(prev, new) -> None:
    exp = copy.deepcopy((getattr(prev, "meta", None) or {}).get("experience"))
    if isinstance(getattr(new, "meta", None), dict):
        new.meta["experience"] = exp
    else:                                  # adapters without accounting meta (WS-WM CoreLearner): attach it
        new.meta = {"experience": exp}


def apply(condition: str, prev, make_learner, seed: int, initial: bytes, phase: int):
    """(learner for phase `phase`, info). `prev` is the learner at the end of phase-1 (None for phase 1, where
    every condition starts from the recorded initial checkpoint)."""
    if condition not in OPERATORS:
        raise ValueError(f"unknown condition {condition!r}; operators: {OPERATORS}")
    if prev is None:
        return restore_initial(make_learner, seed, initial), {"operator": "initial", "prior_inherited": False,
                                                              "carried": [], "reset": ["everything (phase 1)"]}
    if condition == "continual":
        return prev, {"operator": "identity", "prior_inherited": True, "carried": ["the learner object"],
                      "reset": ["episode state (harness, new environment)"]}
    if condition == "fresh":
        return restore_initial(make_learner, seed, initial), {"operator": "fresh (recorded initial state)",
                                                              "prior_inherited": False, "carried": [],
                                                              "reset": ["everything"]}
    if condition == "replay_flush":
        if not _is_core_adapter(prev) or not isinstance(prev.state.get("extra"), dict) or \
                "rb" not in prev.state["extra"]:
            raise OperatorUnavailable(f"{prev.name}: no cross-update replay buffer (state['extra']['rb'])")
        fresh = make_learner(int(seed))
        prev.state = dict(prev.state, extra=dict(prev.state["extra"], rb=fresh.state["extra"]["rb"]))
        return prev, {"operator": "replay_flush", "prior_inherited": True, "carried": ["everything but replay"],
                      "reset": ["extra.rb"]}
    # weight_only / permuted
    new = restore_initial(make_learner, seed, initial)
    if _is_core_adapter(prev):
        reset = _weights_core(prev, new)
    elif _is_cam(prev):
        reset = _weights_cam(prev, new)
    else:
        raise OperatorUnavailable(f"{getattr(prev, 'name', type(prev).__name__)}: weight transfer not implemented")
    _inherit_meta(prev, new)
    info = {"operator": condition, "prior_inherited": True, "carried": ["weights (and weight-like statistics)"],
            "reset": reset}
    if condition == "permuted":
        n = _permute_core(new, seed, phase) if _is_core_adapter(new) else _permute_cam(new, seed, phase)
        info["permuted_leaves"] = n
        info["perm_rule"] = (f"np.random.default_rng({PERM_BASE} + 100 * seed + leaf_index + 1e6 * phase)"
                             ".permutation over each flattened leaf (jax tree_flatten / torch state_dict order)")
    return new, info
