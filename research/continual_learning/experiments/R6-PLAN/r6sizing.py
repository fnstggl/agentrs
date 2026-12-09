"""Byte rule for the R6 layout-given baselines (r6lb: ridgeL / replayL / knnL) — the SAME rule as
clr.baselines.sizing (EVAL-P5, registered with the R5 manifests), applied to the layout-given learners:

  ridgeL   RF width D = largest with measured_state(D) <= B   (tensor features F = (D+1)(d_ctx+1); S is (F x F))
  replayL  hidden width h = largest of (16, 32, 64, 128) whose network + Adam state (buffer empty) is <= 0.4 B; then
           buffer rows M = largest with measured_state(h, M) <= B (reservoir storage preallocated at the first event)
  knnL     capacity (slot samples) = largest with measured_state(capacity) <= B (preallocated)
with B = budget - max(1 KiB, 0.2% of budget) (slack for scalar leaves that lengthen during a run), measured exactly as
the evaluator measures (clr.evalx.accounting.measure_state of the serialised state after observing synthetic
public-shaped events through the real observe path). Unchanged R5 baselines keep using clr.baselines.sizing.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "learners"))

import r6lb  # noqa: E402
from clr.baselines.sizing import HIDDEN_LADDER, _events  # noqa: E402
from clr.evalx.accounting import measure_state  # noqa: E402


def measured(ps: dict, arm: str, kw: dict, x_layout: str, n_fill: int = 32) -> int:
    L = r6lb.build(ps, arm=arm, seed=0, x_layout=x_layout, **kw)
    for x, y in _events(ps, n_fill):
        L.observe(x, y)
    return int(measure_state(L.state_dict())["state_bytes"])


def _largest(ps, arm, base, knob, budget, x_layout, lo=16, hi=64) -> int:
    b_lo = measured(ps, arm, {**base, knob: lo}, x_layout)
    b_hi = measured(ps, arm, {**base, knob: hi}, x_layout)
    slope = (b_hi - b_lo) / (hi - lo)
    k = max(int((budget - (b_lo - slope * lo)) // max(slope, 1e-9)), 0)
    while k > 0 and measured(ps, arm, {**base, knob: k}, x_layout) > budget:
        k -= max(1, k // 200)
    return k


def _ridge_width(ps: dict, budget: int, x_layout: str) -> int:
    lay = r6lb.parse_layout(x_layout, ps["in_dim"], ps["out_dim"])
    dg, k = len(lay["slots"][0]["ctx"]), len(lay["slots"][0]["out"])
    F_of = lambda D: (D + 1) * (dg + 1)  # noqa: E731
    D = int(np.sqrt(max(budget, 0) / 8.0) / (dg + 1)) + 2
    while D > 1 and 8 * (F_of(D) ** 2 + F_of(D) * k) > budget:
        D -= 1
    while D > 1 and measured(ps, "ridgeL", {"width": D, "lam": 1.0}, x_layout) > budget:
        D -= 1
    return D


def _hidden(ps: dict, budget: int, x_layout: str) -> int:
    ok = [h for h in HIDDEN_LADDER
          if measured(ps, "replayL", {"hidden": (h, h), "budget": 0}, x_layout, n_fill=16) <= 0.4 * budget]
    return max(ok) if ok else HIDDEN_LADDER[0]


def size_for_budget_L(ps: dict, arm: str, budget: int, x_layout: str) -> dict:
    budget = int(budget - max(1024, 0.002 * budget))
    if arm == "ridgeL":
        return {"width": _ridge_width(ps, budget, x_layout)}
    if arm == "replayL":
        h = _hidden(ps, budget, x_layout)
        return {"hidden": [h, h], "budget": _largest(ps, arm, {"hidden": (h, h)}, "budget", budget, x_layout)}
    if arm == "knnL":
        return {"capacity": _largest(ps, arm, {}, "capacity", budget, x_layout)}
    raise KeyError(arm)
