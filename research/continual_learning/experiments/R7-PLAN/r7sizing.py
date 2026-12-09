"""Byte rule for the R7 layout-given learners (r7lb) — the R5 rule (clr.baselines.sizing; R6's r6sizing.py),
applied to the new arms:

  routeL   RF width D = largest with measured_state(D) <= B; the statistics of all ``max_routes`` routes are
           preallocated, so the measured state is the same at every point of the stream.
  pooledL  NOT sized on its own: it takes routeL's width at the same budget (the routing ablation changes routing
           only; its state is ``max_routes`` times smaller and therefore within the budget).
  derppL   as replayL: hidden width h = largest of (16, 32, 64, 128) whose network + Adam state (buffer empty)
           is <= 0.4 B; then buffer rows M = largest with measured_state(h, M) <= B.
with B = budget - max(1 KiB, 0.2% of budget), measured exactly as the evaluator measures
(clr.evalx.accounting.measure_state of the serialised state after observing synthetic public-shaped events through
the real observe path). replayL / knnL keep r6sizing; R5 baselines keep clr.baselines.sizing.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "experiments", "R6-PLAN", "learners"))
sys.path.insert(0, os.path.join(HERE, "learners"))

import r7lb  # noqa: E402
from clr.baselines.sizing import HIDDEN_LADDER, _events  # noqa: E402
from clr.evalx.accounting import measure_state  # noqa: E402


def measured(ps: dict, arm: str, kw: dict, x_layout: str, n_fill: int = 32) -> int:
    L = r7lb.build(ps, arm=arm, seed=0, x_layout=x_layout, **kw)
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


def _route_width(ps: dict, budget: int, x_layout: str, max_routes: int) -> int:
    lay = r7lb.r6lb.parse_layout(x_layout, ps["in_dim"], ps["out_dim"])
    k = len(lay["slots"][0]["out"])
    D = 2
    while 8 * max_routes * ((D + 2) ** 2 + (D + 2) * k) <= budget:
        D += 1
    while D > 1 and measured(ps, "routeL", {"width": D, "max_routes": max_routes}, x_layout) > budget:
        D -= 1
    return D


def _hidden(ps: dict, budget: int, x_layout: str) -> int:
    ok = [h for h in HIDDEN_LADDER
          if measured(ps, "derppL", {"hidden": (h, h), "budget": 0}, x_layout, n_fill=16) <= 0.4 * budget]
    return max(ok) if ok else HIDDEN_LADDER[0]


def size_for_budget_R7(ps: dict, arm: str, budget: int, x_layout: str, max_routes: int = 16) -> dict:
    budget = int(budget - max(1024, 0.002 * budget))
    if arm in ("routeL", "pooledL"):
        return {"width": _route_width(ps, budget, x_layout, max_routes), "max_routes": max_routes}
    if arm == "derppL":
        h = _hidden(ps, budget, x_layout)
        return {"hidden": [h, h], "budget": _largest(ps, arm, {"hidden": (h, h)}, "budget", budget, x_layout)}
    raise KeyError(arm)
