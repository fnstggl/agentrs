"""Named ablations of the knowledge a frozen ``EnsembleCarcLearner`` brings to a NEW task (swm3/transfer, Phase 2).

Routes by which prior experience can reach a task the learner has never met (``swm2.carc.ensemble``):

  R1 ``_open``            ``w.lib = stores.lib_source()``: every admitted helper is DEFINED in the namespace of every
                          program derived on the instance (whether or not the prompt mentions it);
  R2 ``_first_message``   ``stores.render_knowledge()``: concepts and helper signatures in the prompt;
  R3 ``_first_message``   ``stores.related(features)``: up to 2 verified programs of other tasks, by grid features;
  R4 ``_try_transfer``    every verified program of another task run on the new suite (exact recognition);
  R5 ``_strong_round``    the escalated proposer's first message is ``_first_message``: R2 and R3 again;
  (``_wave`` copies ``w.lib`` into each new member; ``_consolidate`` and ``end_round`` learning are off when frozen.)

``apply(name, state) -> (state, hook)``: the transformed state (a deep copy) and ``hook(learner)``, which must be
called on the learner at start and after every ``reset`` (``reset`` rebuilds the stores). The unit tests
(tests/swm2/carc/test_ablate.py) check every arm's claim route by route.
"""
from __future__ import annotations

import copy
from typing import Any, Callable

TASK_LOCAL = ("skills", "ens", "demos", "negs", "status", "esc")


def _empty_knowledge(st: dict[str, Any], helpers: bool = True, concepts: bool = True) -> None:
    kn = st.setdefault("knowledge", {"helpers": {}, "concepts": {}})
    if helpers:
        kn["helpers"] = {}
    if concepts:
        kn["concepts"] = {}


def _drop_task_local(st: dict[str, Any]) -> None:
    for k in TASK_LOCAL:
        st[k] = {}


def _no_render(L: Any) -> None:
    L.stores.render_knowledge = lambda: ""


def _no_related(L: Any) -> None:
    L.stores.related = lambda *a, **k: []


def _no_transfer(L: Any) -> None:
    L._try_transfer = lambda w: False


def _chain(*fs: Callable[[Any], None]) -> Callable[[Any], None]:
    def hook(L: Any) -> None:
        for f in fs:
            f(L)
    return hook


def apply(name: str, state: dict[str, Any] | None) -> tuple[dict[str, Any] | None, Callable[[Any], None]]:
    st = copy.deepcopy(state) if state is not None else None
    nop = _chain()
    if name == "none":
        return st, nop
    if st is None:
        raise ValueError("an ablation needs a loaded state")
    if name == "noknow_full":            # B with EVERY route closed (R1-R5): must behave exactly as the empty state
        _empty_knowledge(st)
        def off(L: Any) -> None:
            L.use_knowledge = False
        return st, _chain(off, _no_render, _no_related, _no_transfer)
    if name == "noknow_prompt":           # the old --no-knowledge: R2-R5 closed, R1 (helpers defined) still open
        def off(L: Any) -> None:
            L.use_knowledge = False
        return st, off
    if name == "C_knowledge":             # helpers + concepts only (R1, R2); no task-local state at all
        _drop_task_local(st)
        return st, nop
    if name == "E_helpers":               # helpers only (R1, R2 without concepts)
        _drop_task_local(st)
        _empty_knowledge(st, helpers=False, concepts=True)
        return st, nop
    if name == "F_concepts":              # concepts only (R2 without helpers; R1 empty)
        _drop_task_local(st)
        _empty_knowledge(st, helpers=True, concepts=False)
        return st, nop
    if name == "D_programs":              # stored programs only: R3 + R4 (each program keeps its own lib); no R1, R2
        _empty_knowledge(st)
        return st, _no_render
    if name == "no_related":              # everything of B except R3 (related-program retrieval): R1, R2, R4 open
        return st, _no_related
    if name == "H_related":               # related-program retrieval only: R3; no R1, R2, R4
        _empty_knowledge(st)
        return st, _chain(_no_render, _no_transfer)
    raise ValueError(f"unknown ablation {name!r}")


NAMES = ("none", "no_related", "noknow_full", "noknow_prompt", "C_knowledge", "E_helpers", "F_concepts", "D_programs", "H_related")

__all__ = ["apply", "NAMES", "TASK_LOCAL"]
