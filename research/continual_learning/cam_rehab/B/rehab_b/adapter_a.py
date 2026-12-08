"""REHAB-B's learning operator on REHAB-A's research copy (cam_rehab/common/camrehab, INTERFACE.md v1).

REHAB-A states that every parameter write of its copy goes through ``CamLearner.apply_step`` (plus ``rollback`` and
``load_state_dict``). This adapter (i) registers ALL learned state of a ``CamAgent`` with the operator — model
parameters and buffers, both AdamW optimisers, the fast Bayesian state, schedules, anchors, retention sets, the
promotion manager (its promoted baseline), the LCL betting-test state that grants decision authority, and every RNG
the learner / providers / store / agent use — and (ii) wraps the learner's public write entry points and the agent's
event methods so that the seal check attributes any write to the event method in which it happened.

Modes
    census     entry points run as accept-all transactions (logged, write sets recorded); after every agent event
               method the seal is checked; writes outside the learner's entry points are recorded and adopted.
    governed   every agent event method is one transaction (learner entry points called inside it are part of it):
               no learned state can change outside a logged transaction; a write between events raises
               BypassError. (Write sets are recorded per event, not enforced, at this granularity.)
Nothing in cam_rehab/A or cam_rehab/common is modified: the governed learner is a subclass injected into
``camrehab.agents`` of THIS process only.
"""
from __future__ import annotations

import copy
import functools
import os
import sys
from typing import Any, Dict, List, Optional

from .operator import BypassError, LearningOperator, StateRegistry, primitive_view

A_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "common"))

LEARNER_ENTRY = ("frequent_update", "fast_update", "reset_fast", "promote", "rollback", "warm_start",
                 "load_state_dict")
AGENT_EVENTS = ("begin_run", "begin_episode", "decide", "result", "verified", "end_episode", "end_run", "set_mode")


def import_camrehab():
    if A_PATH not in sys.path:
        sys.path.insert(0, A_PATH)
    import camrehab.agents as agents
    import camrehab.learner as learner
    return agents, learner


def _attr_aux(obj_getter, exclude=()):
    def get():
        o = obj_getter()
        return {k: copy.deepcopy(v) for k, v in vars(o).items() if k not in exclude}

    def set_(v):
        o = obj_getter()
        for k in list(vars(o)):
            if k not in exclude:
                delattr(o, k)
        for k, x in v.items():
            setattr(o, k, copy.deepcopy(x))

    def digest():
        o = obj_getter()
        return primitive_view({k: v for k, v in vars(o).items() if k not in exclude})
    return get, set_, digest


def registry_for_agent(agent: Any) -> StateRegistry:
    L = agent.learner
    R = StateRegistry()
    R.add_module("model", lambda: agent.model)
    for g in list(L.optimizers):
        R.add_optimizer(g, lambda g=g: L.optimizers[g])
    R.add_aux("fast", lambda: L.fast_state.state_dict(), lambda v: L.fast_state.load_state_dict(v))
    R.add_aux("sched", lambda: dict(L.sched_step), lambda v: setattr(L, "sched_step", dict(v)))
    g, s, d = _attr_aux(lambda: L.anchors, exclude=("records",))
    R.add_aux("anchors", g, s, digest=d)
    R.add_aux("retention_sets", lambda: copy.deepcopy(L.retention_sets),
              lambda v: setattr(L, "retention_sets", copy.deepcopy(v)), digest=lambda: primitive_view(L.retention_sets))
    g, s, d = _attr_aux(lambda: L.ckpt)
    R.add_aux("promotion", g, s, digest=d)
    g, s, d = _attr_aux(lambda: agent.lcl_state, exclude=("c",))
    R.add_aux("lcl_state", g, s, digest=d)
    R.add_rng("learner_rng", L._rng)
    R.add_rng("store_rng", agent.store.rng)
    for name, p in L.providers.items():
        if hasattr(p, "rng"):
            R.add_rng(f"provider_{name}", p.rng)
        if hasattr(p, "_gen"):
            R.add_rng(f"provider_{name}_gen", p._gen)
    R.add_rng("agent_rng", agent.rng)
    R.add_rng("torch", "torch")
    return R


class Governor:
    """Owns the operator for one CamAgent; wraps learner entry points and agent event methods."""

    def __init__(self, agent: Any, mode: str = "census", log_path: Optional[str] = None):
        assert mode in ("census", "governed")
        self.agent, self.mode = agent, mode
        self.op = LearningOperator(registry_for_agent(agent), log_path)
        for name in LEARNER_ENTRY:
            self.op.declare(f"learner.{name}", ("*",), description=f"camrehab CamLearner.{name}")
        if mode == "governed":
            for ev in AGENT_EVENTS:      # agent-event granularity: every write of the event is inside one transaction
                self.op.declare(f"agent.{ev}", ("*",), description=f"CamAgent.{ev} (incl. learner calls inside it)")
        self.census: Dict[str, Dict[str, Any]] = {}
        self.entry_writes: Dict[str, set] = {}
        self._wrap()

    # ------------------------------------------------------------------------------------------------ wrapping
    def _wrap(self) -> None:
        L, ag = self.agent.learner, self.agent
        for name in LEARNER_ENTRY:
            fn = getattr(L, name)
            setattr(L, name, self._governed(f"learner.{name}", fn))
        for ev in AGENT_EVENTS:
            if hasattr(ag, ev):
                setattr(ag, ev, self._event(ev, getattr(ag, ev)))

    def _governed(self, pathway: str, fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            if self.op.in_tx:                      # nested call (e.g. rollback inside promote): part of the outer tx
                return fn(*a, **kw)
            if self.mode == "census":
                self._check(f"before {pathway}")
            tx = self.op.apply(pathway, fn, *a, **kw)
            self.entry_writes.setdefault(pathway, set()).update(
                k if k.startswith(("aux:", "rng:")) else k.split(".")[0] + "." + (k.split(".")[1] if "." in k else "")
                for k in tx.changed)
            return tx.result
        return wrapper

    def _event(self, ev: str, fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            if self.mode == "governed":
                tx = self.op.apply(f"agent.{ev}", fn, *a, **kw)
                self.entry_writes.setdefault(f"agent.{ev}", set()).update(
                    k if k.startswith(("aux:", "rng:")) else k.split(".")[0] + "." + (k.split(".")[1] if "." in k else "")
                    for k in tx.changed)
                return tx.result
            out = fn(*a, **kw)
            self._check(f"agent.{ev} (outside the learner's entry points)")
            return out
        return wrapper

    def _check(self, label: str) -> None:
        try:
            self.op.verify_sealed(label)
        except BypassError as e:
            c = self.census.setdefault(label, {"detections": 0, "entries": set()})
            c["detections"] += 1
            c["entries"].update(k if k.startswith(("aux:", "rng:", "opt:")) else
                                k.split(".")[0] + "." + (k.split(".")[1] if "." in k else "") for k in e.changed)
            self.op.adopt(f"census: {label}")


def make_governed_agent(condition: str, mode: str, **agent_kw) -> Governor:
    agents, _ = import_camrehab()
    agent = agents.make_agent(condition, **agent_kw)
    return Governor(agent, mode)
