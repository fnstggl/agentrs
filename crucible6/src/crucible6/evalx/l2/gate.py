"""EVALUATOR-SIDE: how close a cell is to the target mechanism's gate (contract v4 7.2: query states are forks "set up
so that the target mechanism is near its gate (within +-25% of the condition's critical value, computed
evaluator-side)").

The condition of reaction r is a program over local quantities (law language: heat, excitation, bond degree,
matter[k] and their 4-neighbour sums). For a cell, every quantity j the program READs is varied alone over
[0, max(spec.scan_max, 2 x_j + 64)], all other quantities held at the cell's current values, and the program is
evaluated at each value. A critical value of j is a point where the condition changes: c = v - 1/2 for every integer
v with cond(v) != cond(v - 1). The cell's critical value along j is the one nearest the current x_j, and

    rel_j = |x_j - c_j| / c_j,      near the gate  <=>  min_j rel_j <= spec.near_gate_rel.

So the definition holds for any M4 family: thermal conditions are scanned along heat and nsum(heat), regulatory
ones along the regulator's matter and its neighbour sum, mixed ones along every quantity they read. Quantities are
the working-state fields the simulator uses (ref.conditions: excitation and bonds read 0 when their layer is off),
taken from the fork state at the start of the next tick. Nothing here is ever given to a predictor: gate records stay
in the evaluator's query records.
"""
from __future__ import annotations

import numpy as np

from ... import law
from ...law import lang
from ...law.evaluate import eval_tree
from ...schema import TERRAIN_ROCK
from .spec import DEFAULT_SPEC, QuerySpec


def cell_fields(cfg, state) -> np.ndarray:
    """int64 [F, H, W]: the condition evaluator's input on `state` (as ref.conditions.snapshot builds it)."""
    m2 = getattr(cfg, "m2", None)
    heat = np.asarray(state["cell_heat"], np.int32)
    H, W = heat.shape
    ex = (np.asarray(state["cell_excite"], np.int32) if (m2 is not None and m2.excitation)
          else np.zeros((H, W), np.int32))
    deg = (law.bond_degree(np, np.asarray(state["cell_bond"], np.int32)) if (m2 is not None and m2.bonds)
           else np.zeros((H, W), np.int32))
    planes = np.moveaxis(np.asarray(state["cell_matter"], np.int32), -1, 0)
    return np.asarray(law.cell_fields(np, heat, ex, deg, planes), np.int64)


def read_fields(program, K: int) -> list[int]:
    """Field indices the program READs (ascending)."""
    t = lang.decode(np.asarray(program), K)
    if t is None:
        return []
    return sorted({int(arg) for op, arg, _ in lang.iter_nodes(t) if op == lang.READ})


def gate_info(cfg, params, r: int, state, y: int, x: int, spec: QuerySpec = DEFAULT_SPEC,
              fields: np.ndarray | None = None) -> dict:
    """{"ok": cell usable, "near": bool, "field": j*, "value": x_j*, "critical": c_j*, "rel": rel_j*, "cond": current
    condition value, "per_field": [(j, x_j, c_j or None, rel_j or None)]} for reaction r at world cell (y, x).
    Not ok (never near): out of bounds, ROCK, or r has no condition."""
    H, W = cfg.height, cfg.width
    out = {"ok": False, "near": False, "field": -1, "value": 0, "critical": float("nan"), "rel": float("inf"),
           "cond": -1, "per_field": []}
    if not (0 <= y < H and 0 <= x < W) or int(np.asarray(state["cell_terrain"])[y, x]) == TERRAIN_ROCK:
        return out
    K = cfg.chemistry.n_species
    prog = np.asarray(params["rx_cond"])[int(r)]
    tree = lang.decode(prog, K)
    if tree is None:
        return out
    f = cell_fields(cfg, state) if fields is None else fields
    here = f[:, y, x].astype(np.int64)
    out["ok"] = True
    out["cond"] = int(eval_tree(tree, here[:, None])[0] != 0)
    best = (float("inf"), -1, 0, float("nan"))
    for j in read_fields(prog, K):
        xj = int(here[j])
        top = max(int(spec.scan_max), 2 * xj + 64)
        vals = np.arange(0, top + 1, dtype=np.int64)
        fs = np.repeat(here[:, None], vals.shape[0], axis=1)
        fs[j] = vals
        c = eval_tree(tree, fs) != 0
        flips = np.nonzero(c[1:] != c[:-1])[0] + 1            # v with cond(v) != cond(v - 1)
        if flips.size == 0:
            out["per_field"].append((j, xj, None, None))
            continue
        crit = flips.astype(np.float64) - 0.5
        k = int(np.argmin(np.abs(crit - xj)))
        cj = float(crit[k])
        rel = abs(xj - cj) / cj if cj > 0 else float("inf")
        out["per_field"].append((j, xj, cj, rel))
        if rel < best[0]:
            best = (rel, j, xj, cj)
    if best[1] >= 0:
        out.update(field=best[1], value=best[2], critical=best[3], rel=best[0],
                   near=bool(best[0] <= spec.near_gate_rel))
    return out


def front_cell(cfg, state, slot: int) -> tuple[int, int]:
    from ...schema import DIRS
    y, x = (int(v) for v in np.asarray(state["agent_pos"])[slot])
    dy, dx = DIRS[int(np.asarray(state["agent_dir"])[slot])]
    return y + dy, x + dx


def primed(cfg, params, r: int, state, y: int, x: int) -> bool:
    """EVALUATOR-SIDE report flag: the cell holds reaction r's reactants (and catalyst), so its condition can matter."""
    H, W = cfg.height, cfg.width
    if not (0 <= y < H and 0 <= x < W):
        return False
    m = np.asarray(state["cell_matter"])[y, x]
    reac = np.asarray(params["rx_reactants"])[int(r)]
    cat = int(np.asarray(params["rx_catalyst"])[int(r)])
    return bool(np.all(m >= reac) and (cat < 0 or m[cat] >= 1))
