"""Hook for generated reaction CONDITION expressions (INTERFACE_CONTRACTS_v2 ruling L15).

A cell reaction r fires only where its condition expression is true (non-zero), in addition to the v1/v2 tests.
The expression language, bytecode and evaluator belong to workstream D2 (``crucible6.law``, contract amendment
v2.1); this module only routes the call:

* no ``rx_cond`` param, or reaction r's program is empty (all no-op) -> no mask (the condition is true everywhere);
* otherwise ``evaluator(program_row, ctx) -> int/bool array[H, W]`` decides, with ``ctx`` the local physical
  quantities of the current working state (``heat``, ``excite``, ``matter``, ``bond_count``, ``bond_deg``,
  ``terrain``; neighbour sums are the evaluator's business). The evaluator defaults to ``crucible6.law.eval_np``
  (imported lazily) and can be replaced with ``set_evaluator`` (tests, D2 integration).
"""
from __future__ import annotations

import numpy as np

COND_PARAM = "rx_cond"       # proposed params field name (D2 decides the final name and layout in v2.1)
NOOP = 0                     # proposed padding opcode

_evaluator = None


def set_evaluator(fn) -> None:
    """Install ``fn(program_row, ctx) -> array[H, W]`` (None restores the default ``crucible6.law.eval_np``)."""
    global _evaluator
    _evaluator = fn


def _default_evaluator():
    try:
        from .. import law  # noqa: F401  (workstream D2)
    except ImportError as e:  # pragma: no cover - depends on D2 being merged
        raise RuntimeError("params carry reaction condition programs but crucible6.law is not available") from e
    return law.eval_np


def has_conditions(params: dict) -> bool:
    code = params.get(COND_PARAM)
    return code is not None and np.asarray(code).size > 0 and bool(np.any(np.asarray(code) != NOOP))


def cell_condition(params: dict, r: int, ctx: dict):
    """Boolean mask [H, W] of cells where reaction r's condition holds, or None when r has no condition."""
    code = params.get(COND_PARAM)
    if code is None:
        return None
    row = np.asarray(code)[r]
    if not np.any(row != NOOP):
        return None
    fn = _evaluator if _evaluator is not None else _default_evaluator()
    return np.asarray(fn(row, ctx)) != 0
