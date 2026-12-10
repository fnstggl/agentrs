"""Byte rule for every sized baseline arm (EVAL-P5; registered with the R5 manifests).

Rule (one number, the budget B in bytes, measured exactly as the evaluator measures: clr.evalx.accounting, i.e.
array leaves at their stored dtype + scalar leaves of the SERIALISED state):
  ridge / ridge_disc  D = largest RF width with measured_state(D) <= B (S is (D+1)^2 float64, B is (D+1) x k)
  replay / derpp      hidden width h = largest of (16, 32, 64, 128) whose network + Adam state (buffer empty) is
                      <= 0.4 B; then buffer rows M = largest with measured_state(h, M) <= B (reservoir storage is
                      preallocated at the first event, so the state never grows afterwards)
  knn                 capacity = largest with measured_state(capacity) <= B (preallocated)
  hashmap             capacity = largest with measured_state(capacity) <= B (preallocated)
  fresh               h as replay (no buffer)
  joint, mech         not sized (references / candidate-like arm: bytes measured and reported, Pareto)
The affine dependence of the measured bytes on the knob is fitted from two measured points and then verified (and
decremented until it holds) by a third measurement, so the result is exact for the measured quantity. The state is
"filled" by observing synthetic public-shaped events (random inputs, random targets) through the real observe path.
"""
from __future__ import annotations

import numpy as np

from ..evalx.accounting import measure_state

HIDDEN_LADDER = (16, 32, 64, 128)


def _events(ps: dict, n: int, seed: int = 0, batch: int = 16) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for s in range(0, n, batch):
        b = min(batch, n - s)
        x = rng.standard_normal((b, ps["in_dim"]))
        y = (rng.integers(0, ps["out_dim"], b) if ps["kind"] == "classification"
             else rng.standard_normal((b, ps["out_dim"])))
        out.append((x, y))
    return out


def measured(ps: dict, arm: str, kw: dict, n_fill: int = 32) -> int:
    from . import build
    L = build(ps, arm=arm, seed=0, **kw)
    for x, y in _events(ps, n_fill):
        L.observe(x, y)
    return int(measure_state(L.state_dict())["state_bytes"])


def _largest(ps: dict, arm: str, base: dict, knob: str, budget: int, lo: int = 16, hi: int = 64) -> int:
    b_lo, b_hi = measured(ps, arm, {**base, knob: lo}), measured(ps, arm, {**base, knob: hi})
    slope = (b_hi - b_lo) / (hi - lo)
    k = int((budget - (b_lo - slope * lo)) // max(slope, 1e-9))
    k = max(k, 0)
    while k > 0 and measured(ps, arm, {**base, knob: k}) > budget:
        k -= max(1, k // 200)
    return k


def _ridge_width(ps: dict, budget: int) -> int:
    d_k = ps["out_dim"]
    D = int(np.sqrt(max(budget, 0) / 8.0)) + 2
    while D > 1 and 8 * ((D + 1) ** 2 + (D + 1) * d_k) > budget:
        D -= 1
    while D > 1 and measured(ps, "ridge", {"width": D, "lam": 1.0}) > budget:
        D -= 1
    return D


def _hidden(ps: dict, arm: str, budget: int) -> int:
    ok = [h for h in HIDDEN_LADDER
          if measured(ps, "fresh", {"hidden": (h, h)}, n_fill=16) <= 0.4 * budget]
    return max(ok) if ok else HIDDEN_LADDER[0]


def size_for_budget(ps: dict, arm: str, budget: int) -> dict:
    """Knob kwargs for `arm` under byte budget `budget` (public spec only). The knob is sized against
    budget - slack (slack = max(1 KiB, 0.2% of B)): scalar leaves (step counters, sample counts) grow by a few bytes
    as their decimal encoding lengthens during a run."""
    budget = int(budget - max(1024, 0.002 * budget))
    if arm in ("ridge", "ridge_disc"):
        return {"width": _ridge_width(ps, budget)}
    if arm in ("replay", "derpp"):
        h = _hidden(ps, arm, budget)
        return {"hidden": [h, h], "budget": _largest(ps, arm, {"hidden": (h, h)}, "budget", budget)}
    if arm == "fresh":
        return {"hidden": [_hidden(ps, arm, budget)] * 2}
    if arm in ("knn", "hashmap"):
        return {"capacity": _largest(ps, arm, {}, "capacity", budget)}
    return {}


# ---------------------------------------------------------------------------------------------------------------------
# R8 vision arms (clr.vision): same byte rule, uint8 images, measured through the real observe / end_task path
# ---------------------------------------------------------------------------------------------------------------------
VISION_KNOB = {"replay": "budget", "derpp": "budget", "mir": "budget", "clear_sup": "budget", "gdumb": "budget",
               "replay_l2init": "budget", "replay_snp": "budget", "replay_cbp": "budget", "replay_redo": "budget",
               "widen_replay": "budget", "knn": "budget", "agem": "mem_per_task", "prog": "replay_budget"}


def measured_vision(ps: dict, key: str, kw: dict, n_fill_events: int = 3, batch: int = 10) -> int:
    """Evaluator-measured state bytes of a clr.vision learner after its storage is allocated: `n_fill_events` uint8
    events, one boundary (allocates GDumb's / LwF's / EWC's boundary state), one more event."""
    from ..vision import build
    L = build(ps, key, seed=0, **kw)
    rng = np.random.default_rng(0)

    def ev():
        x = rng.integers(0, 256, (batch, ps["in_dim"])).astype(np.uint8)
        return x, rng.integers(0, ps["out_dim"], batch)

    for _ in range(n_fill_events):
        L.observe(*ev())
    L.end_task()
    L.observe(*ev())
    return int(measure_state(L.state_dict())["state_bytes"])


def size_vision_for_budget(ps: dict, key: str, budget: int, base: dict) -> dict:
    """Largest storage knob (VISION_KNOB[key]) whose measured state fits budget - slack (slack as size_for_budget).
    Returns {knob: value, "measured_bytes": ..., "budget_bytes": ...}; the knob is 0 if even the empty learner does not
    fit (then the arm cannot be run at this budget and is reported over budget)."""
    knob = VISION_KNOB[key]
    target = int(budget - max(1024, 0.002 * budget))
    lo, hi = 16, 64
    b_lo, b_hi = measured_vision(ps, key, {**base, knob: lo}), measured_vision(ps, key, {**base, knob: hi})
    slope = (b_hi - b_lo) / (hi - lo)
    k = max(int((target - (b_lo - slope * lo)) // max(slope, 1e-9)), 0)
    m = measured_vision(ps, key, {**base, knob: k}) if k > 0 else None
    while k > 0 and m > target:
        k -= max(1, k // 200)
        m = measured_vision(ps, key, {**base, knob: k})
    return {knob: int(k), "measured_bytes": m, "budget_bytes": int(budget)}
