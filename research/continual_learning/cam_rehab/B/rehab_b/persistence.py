"""Full-state persistence through the learning operator (DIRECTIVE Part 6 item 8).

``save_full`` exports EVERYTHING the operator governs (parameters, persistent and non-persistent buffers, optimiser
moments and step counts of every optimiser incl. the consequence-refresh one, auxiliary learned state such as the fast
Bayesian state, anchors, analytic statistics, evidence trackers, schedules, RNG states) after a bypass check, and
writes it with ``clr.verify.save_state`` (no pickle; per-array sha256 + zip CRC32 + whole-file sha256 sidecar; atomic).
``load_full`` verifies the checksums and restores the state in place through a declared ``restore`` pathway, so the
load itself is an audited transaction. CAM Live's own checkpoint (credit/checkpoint.py) keeps model weights and the
learner optimisers but not the consequence-refresh optimiser, non-persistent buffers or RNG states, and its warm start
resets the fast state (audit §3-§4); ``cam_checkpoint_loss`` lists what a CAM-style checkpoint would drop.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from .operator import LearningOperator, obj_digest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
from clr.verify import load_state, save_state  # noqa: E402


def save_full(op: LearningOperator, path: str, extra: Dict[str, Any] = None) -> str:
    st = op.export_state()
    st["extra"] = extra or {}
    return save_state(st, path)


def load_full(op: LearningOperator, path: str, pathway: str = "restore") -> Dict[str, Any]:
    sd = load_state(path, verify=True)
    snap = {k: sd[k] for k in ("params", "buffers", "opt", "aux", "rng")}
    op.apply(pathway, op.import_snapshot, snap, context={"source": os.path.basename(path),
                                                         "saved_log_head": sd["meta"]["log_head"]})
    return sd


def cam_checkpoint_loss(op: LearningOperator, model: Any) -> Dict[str, List[str]]:
    """Which governed state entries a CAM Live-style checkpoint (persistent state_dict of the model + the two learner
    optimisers + schedules) does not carry."""
    persistent = set(model.state_dict().keys())
    reg = op.registry
    out = {"non_persistent_buffers": [k for k in reg.named_buffers() if k.startswith("buffer:model.")
                                      and k[len("buffer:model."):] not in persistent],
           "optimisers_not_checkpointed": [n for n in reg.optimizers if n not in ("experiential", "heads")],
           "aux_not_checkpointed": [n for n in reg.aux if n not in ("sched", "fast")],
           "aux_reset_at_warm_start": ["fast"],
           "rng_not_checkpointed": list(reg.rngs)}
    return out


def full_digest(op: LearningOperator) -> str:
    return obj_digest(op.registry.digests(include_unsealed=True))
