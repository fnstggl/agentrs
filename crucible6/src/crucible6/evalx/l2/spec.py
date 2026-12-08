"""The registered parts of the L2 prediction query (contract v4 7.2; D6-72): horizons, the plan library, the
registered window cells and channels, the near-gate tolerance, the bins and the scoring floor.

Everything here is a declaration. The only evaluator-side (hidden-param) input is in `registered_channels`, which
reads the target reaction's products to name its product matter channels; its output never goes to a predictor.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from ... import schema

PROTOCOL_ID = "crucible6/L2/evaluator/v1"


@dataclasses.dataclass(frozen=True)
class QuerySpec:
    """The registered query design (one per experiment; frozen before any sealed world is minted).

    * horizons: h in {1, 2, 4} (D6-72 / design note section 2);
    * plan library: APPLY_HEAT x n then WAIT ... and a final REACT or WAIT, n in 0..heat_max (`plan_library`);
    * cells: the front cell and its two sides, in the window frame of the queried slot (`registered_cells`);
    * channels: the target reaction's product matter channel(s) and heat (`registered_channels`);
    * near the gate: some quantity the target's condition reads is within +-near_gate_rel of one of the condition's
      critical values along that quantity (`gate.gate_info`);
    * bins: the learner's own coarse observation bins (learn.nets.obs_bins, n_bins);
    * scoring: log max(p, ll_floor) of the realised bin, averaged over the registered cells and channels of a query
      (`scoring`)."""
    horizons: tuple = (1, 2, 4)
    heat_max: int = 3
    finals: tuple = ("WAIT", "REACT")
    cells: tuple = ("front_left", "front", "front_right")
    near_gate_rel: float = 0.25
    scan_max: int = 4096            # the critical-value scan covers [0, max(scan_max, 2 x + 64)] of each read quantity
    n_bins: int = 4
    ll_floor: float = 1e-6
    others: str = "WAIT"            # what the other slots do during a plan (in the query and in the ground truth)

    def to_dict(self) -> dict:
        return {"protocol": PROTOCOL_ID, **dataclasses.asdict(self)}

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


DEFAULT_SPEC = QuerySpec()


@dataclasses.dataclass(frozen=True)
class Plan:
    pid: int
    h: int
    actions: tuple            # action ids of the queried slot, length h
    label: str                # e.g. "H2-W1-R" (heat x 2, wait x 1, final REACT)


def _action_id(cfg, name: str) -> int:
    if name == "WAIT":
        return int(schema.A_WAIT)
    if name == "REACT":
        return int(schema.a_react(cfg))
    if name == "HEAT":
        return int(schema.a_heat(cfg))
    raise ValueError(f"unknown plan action {name!r}")


def plan_library(cfg, spec: QuerySpec = DEFAULT_SPEC) -> list[Plan]:
    """The registered plans, in a fixed order: for each h, n in 0..min(heat_max, h): if n < h, for each final f:
    [HEAT] * n + [WAIT] * (h - n - 1) + [f]; if n == h: [HEAT] * h. Duplicates are dropped (first kept)."""
    out, seen = [], set()
    for h in spec.horizons:
        for n in range(0, min(spec.heat_max, h) + 1):
            finals = spec.finals if n < h else (None,)
            for f in finals:
                names = ["HEAT"] * n + (["WAIT"] * (h - n - 1) + [f] if n < h else [])
                acts = tuple(_action_id(cfg, a) for a in names)
                if (h, acts) in seen:
                    continue
                seen.add((h, acts))
                label = f"H{n}" + (f"-W{h - n - 1}-{f[0]}" if n < h else "")
                out.append(Plan(len(out), int(h), acts, label))
    return out


def registered_cells(cfg, spec: QuerySpec = DEFAULT_SPEC) -> list[tuple[int, int]]:
    """Window (row, col) of the registered cells. The agent sits at (c, c), row 0 is the farthest ahead and column 0
    is to the agent's left (env.observe), so the front cell is (c - 1, c) and its sides are (c - 1, c -+ 1)."""
    c = cfg.view // 2
    where = {"front_left": (c - 1, c - 1), "front": (c - 1, c), "front_right": (c - 1, c + 1)}
    return [where[n] for n in spec.cells]


FRONT = "front"


def grid_channel_index(cfg) -> dict:
    return {n: i for i, n in enumerate(schema.obs_grid_channels(cfg))}


def registered_channels(cfg, params, r: int) -> list[int]:
    """EVALUATOR-SIDE: grid channel indices of reaction r's product matter species (ascending), then heat."""
    idx = grid_channel_index(cfg)
    prod = np.asarray(params["rx_products"])[int(r)]
    out = [idx[f"matter_{k}"] for k in range(prod.shape[0]) if int(prod[k]) > 0]
    return out + [idx["heat"]]


def max_channels(cfg) -> int:
    """Upper bound on the number of registered channels of any world of cfg (every species + heat)."""
    return int(cfg.chemistry.n_species) + 1


def obs_bins_np(grid, n_bins: int):
    """numpy port of learn.nets.obs_bins (bit-identical, tested): v = clip(grid, 0, 1) in float32; 0 if v <= 0, else
    min(n_bins - 1, ceil(v * (n_bins - 1)))."""
    v = np.clip(np.asarray(grid, np.float32), np.float32(0.0), np.float32(1.0))
    b = np.minimum(np.float32(n_bins - 1), np.ceil(v * np.float32(n_bins - 1)))
    return np.where(v <= 0.0, 0, b).astype(np.int32)
