"""Generated reaction CONDITIONS in the reference backend (ruling L15; contract amendment v2.1 section 1.2; decision
D6-20 M-V2-2).

Every reaction r of a v2 world carries a condition program ``params["rx_cond"][r]`` (postfix bytecode of the
crucible6.law language; the all-NOP row is "no condition" = true). At the START of step 5.4 (after the excitation
update 5.3) the conditions are evaluated ONCE on a snapshot of the working state:

    fields = law.cell_fields(np, heat_after_5.3, excite_after_5.3, law.bond_degree(np, cell_bond), matter_planes)
    cond[r, c] = law.eval_np(rx_cond, fields)[r, c] != 0

and reaction r fires in cell c only if every v1/v2 test passes AND cond[r, c]; conditions are not re-evaluated after
earlier reactions of the same tick. ``excite`` / ``bond`` read 0 when the excitation / bond layer is off. Agent REACT
ignores conditions. Conditions carry no energy, so the invariants are untouched.
"""
from __future__ import annotations

import numpy as np

from .. import law

COND_PARAM = "rx_cond"


def has_conditions(params: dict) -> bool:
    """True if some reaction has a non-empty condition program."""
    code = params.get(COND_PARAM)
    return code is not None and np.asarray(code).size > 0 and bool(np.any(np.asarray(code) != 0))


def snapshot(cfg, params: dict, heat, excite, bond, matter):
    """bool [R, H, W]: every condition evaluated once on the given working-state snapshot (int arrays: heat [H, W],
    excite [H, W], bond [H, W, 2], matter [H, W, K]); None when the world has no non-empty condition."""
    if not has_conditions(params):
        return None
    m2 = cfg.m2
    H, W = heat.shape
    ex = np.asarray(excite, np.int32) if m2.excitation else np.zeros((H, W), np.int32)
    deg = (law.bond_degree(np, np.asarray(bond, np.int32)) if m2.bonds else np.zeros((H, W), np.int32))
    fields = law.cell_fields(np, np.asarray(heat, np.int32), ex, deg, np.moveaxis(np.asarray(matter, np.int32), -1, 0))
    return law.eval_np(np.asarray(params[COND_PARAM], np.int32), fields) != 0
