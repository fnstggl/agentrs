"""Backends the artifact system runs on: a world (cfg, params) plus its transition and invariant check.

* ``ref_backend(cfg, params)``: the reference backend ``crucible6.ref`` (the semantic source of truth). On a v2
  world (``cfg.m2`` set) its results are evidence-grade.
* ``store_backend(store, backend)``: the same, built from a kernel run store's cfg and params.
* ``prototype_backend(cfg, params)``: the architect's M2 prototype world (docs/research/M2_PROTOTYPES/m2world.py),
  which implements the contract v2 DRAFT without the lead rulings L1-L15. **Development only, never evidence**
  (``evidence_grade = False``; evidence writers refuse it).

Everything in the artifact system takes a ``Backend``, so the same tracker, probe and Track D controllers run on
whichever backend produced the states.
"""
from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .spec import ArtifactSpec

PROTOTYPE_DIR = Path(__file__).resolve().parents[3] / "docs" / "research" / "M2_PROTOTYPES"


@dataclass
class Backend:
    name: str
    cfg: Any
    params: dict
    step_fn: Callable                       # (state, actions) -> (state, events)
    invariants_fn: Callable | None          # (state0, state) -> dict with "ok"
    spec: ArtifactSpec
    evidence_grade: bool
    semantics: str                          # human-readable provenance of the transition semantics

    def step(self, state, actions, utter=None):
        """One tick. ``actions`` may be an int[A] vector, or a pair (actions, utter) for v3/v4 parallel-speech worlds
        (utter int[A, B]); without utterances every agent is silent."""
        if isinstance(actions, tuple) and len(actions) == 2 and utter is None:
            actions, utter = actions
        return self.step_fn(state, np.asarray(actions, dtype=np.int32), utter)

    def invariants(self, state0, state) -> dict:
        if self.invariants_fn is None:
            return {"ok": True, "checked": False}
        return self.invariants_fn(state0, state)

    @property
    def ex_energy(self) -> int:
        return int(np.asarray(self.params.get("ex_energy", 0)))

    def describe(self) -> dict:
        return {"backend": self.name, "evidence_grade": self.evidence_grade, "semantics": self.semantics}


def ref_v2_available() -> bool:
    """True when the reference backend can run v2 worlds: the lead's ``WorldConfig.m2`` exists, or CD's staged
    schema (``crucible6.gen.schema2``) and ``ref.step2`` are importable."""
    from ..config import WorldConfig
    if any(f.name == "m2" for f in dataclasses.fields(WorldConfig)):
        return True
    try:
        from ..gen import schema2  # noqa: F401
        from ..ref import step2  # noqa: F401
    except ImportError:
        return False
    return True


def ref_backend(cfg, params) -> Backend:
    from .. import ref
    v2 = getattr(cfg, "m2", None) is not None
    return Backend(
        name="ref", cfg=cfg, params=params,
        step_fn=_with_speech(cfg, lambda s, a, u: ref.step(cfg, params, s, a, utter=u) if u is not None or
                             _bandwidth(cfg) else ref.step(cfg, params, s, a)),
        invariants_fn=lambda s0, s1: ref.invariants(cfg, params, s0, s1),
        spec=ArtifactSpec.from_config(cfg), evidence_grade=v2,
        semantics="crucible6.ref (contract v2 + rulings L1-L15)" if v2 else "crucible6.ref (contract v1.1)")


def _bandwidth(cfg) -> int:
    """v3 parallel speech bandwidth (0 in emit mode and in v1/v2 worlds)."""
    if getattr(cfg, "m3", None) is None:
        return 0
    from ..gen import schema3
    return int(schema3.bandwidth(cfg))


def _with_speech(cfg, fn):
    """(state, actions, utter) -> step; silent utterances when a parallel-speech world gets none."""
    B = _bandwidth(cfg)

    def step(s, a, u=None):
        if B and u is None:
            u = np.zeros((cfg.n_agents, B), np.int32)
        return fn(s, a, u)
    return step


def store_backend(store, backend: str = "ref") -> Backend:
    cfg, params = store.cfg, store.params
    if backend == "ref":
        return ref_backend(cfg, params)
    from ..kernel.store import resolve_step
    step = resolve_step(backend)
    from .. import ref
    return Backend(name=backend, cfg=cfg, params=params, step_fn=lambda s, a, u=None: step(cfg, params, s, a),
                   invariants_fn=lambda s0, s1: ref.invariants(cfg, params, s0, s1),
                   spec=ArtifactSpec.from_config(cfg), evidence_grade=getattr(cfg, "m2", None) is not None,
                   semantics=f"crucible6.{backend} (bit-equal to ref by the equivalence suite)")


def load_prototype():
    """Import the architect's prototype world module (m2world) from docs/research/M2_PROTOTYPES."""
    p = str(PROTOTYPE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import m2world  # noqa: E402
    return m2world


def prototype_backend(cfg, params) -> Backend:
    mw = load_prototype()

    def inv(s0, s1):
        r = dict(mw.check_invariants(cfg, params, s0, s1))
        r["ok"] = all(bool(v) for v in r.values())
        return r
    return Backend(name="prototype", cfg=cfg, params=params, step_fn=lambda s, a, u=None: mw.step(cfg, params, s, a),
                   invariants_fn=inv, spec=ArtifactSpec.from_config(cfg), evidence_grade=False,
                   semantics="M2 prototype m2world.py (contract v2 DRAFT, no rulings L1-L15): development only")
