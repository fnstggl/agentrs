"""Crucible worlds for GML-CRU (Generalizable Mechanism Learning on Crucible hidden-mechanism facilities).

What may be used, and how:

* EXPERIENCE comes only from families of split ``train`` (seeds in the training range 0 .. 999_999);
* EVALUATION uses only families of split ``val`` (seeds from ``VAL_SEED0``);
* families of split ``test`` are a SEALED set (``crucible.research.sealed``): every entry point here refuses them.

The agent's view of a world is PUBLIC ONLY: the lever names and ranges, the gauge names, the brief, and per tick the
readings, revenue and cost a facility report shows. ``World`` keeps the mechanism dict and the task (with the private
reference used by the experimenter to normalise a score) in private attributes; ``collect`` returns plain records with
nothing but public fields, and never touches ``StepResult.info``, ``truth()`` or the evaluator.

The exploration design is FIXED and identical for every arm of a comparison (``design``): which settings are applied at
which tick depends only on the public lever ranges and a design seed, never on the agent. A world's trajectory is a pure
function of (mechanism, world seed, settings), so every arm sees bit-identical data and the arms differ ONLY in the
predictive model they build from it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TRAIN_FAMILIES = ("abm_congestion", "abm_utility", "abm_wom", "scm_additive", "scm_delay", "scm_gate")
EVAL_FAMILIES = {"scm_delay_gate": "compositional", "scm_invu": "structural", "abm_trust_gate": "structural",
                 "tech_pipeline": "cross_impl"}
TRAIN_SEED_MAX = 999_999
VAL_SEED0 = 1_000_000
TARGET_EXTRA = ("revenue", "cost")     # money quantities a facility report shows, predicted like gauges


class SealedFamilyError(PermissionError):
    """A family of the sealed test split (or of the wrong split for the purpose) was requested."""


def _registry():
    from crucible.mechanisms.sim import ensure_engines
    ensure_engines()
    from crucible.mechanisms.base import MECH_FAMILIES
    return MECH_FAMILIES


def check_family(family: str, purpose: str) -> Any:
    """``purpose``: "experience" (train split only) or "evaluation" (val split only). Test families always refused."""
    fams = _registry()
    if family not in fams:
        raise ValueError(f"unknown family {family!r}")
    fam = fams[family]
    if fam.split == "test":
        raise SealedFamilyError(f"{family!r} belongs to the sealed test split: never used here")
    want = {"experience": "train", "evaluation": "val"}[purpose]
    if fam.split != want:
        raise SealedFamilyError(f"{family!r} is a {fam.split} family; {purpose} uses {want} families only")
    if fam.seats != 1:
        raise ValueError(f"{family!r} has {fam.seats} seats; this experiment is single-seat")
    return fam


def _h(*parts: Any) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


@dataclass
class World:
    wid: str                 # e.g. "train/scm_delay/1003"
    family: str
    split: str
    transfer: str
    seed: int
    world_seed: int
    _mech: dict = field(repr=False)
    _task: Any = field(default=None, repr=False)        # crucible Task (val worlds): private reference nets

    def public_spec(self) -> dict:
        """What the agent may know: lever names/ranges/defaults/integer flags, gauge names, brief, targets."""
        from crucible.mechanisms.base import build_engine
        eng = build_engine(self._mech)
        sp = eng.public_spec(0)
        gauges = [g["name"] for g in sp["gauges"]]
        return {"levers": [{k: lv[k] for k in ("name", "min", "max", "default", "integer")} for lv in sp["levers"]],
                "gauges": gauges, "targets": gauges + list(TARGET_EXTRA), "brief": sp["brief"]}


def train_world(family: str, seed: int) -> World:
    check_family(family, "experience")
    if not 0 <= int(seed) <= TRAIN_SEED_MAX:
        raise ValueError("training worlds use seeds of the training range")
    from crucible.research.tasks import make_task
    t = make_task(family, int(seed), validate=False)
    return World(f"train/{family}/{int(seed)}", family, "train", "base", int(seed), int(t.world_seed), t.mechanism(), t)


def eval_world(family: str, seed: int) -> World:
    fam = check_family(family, "evaluation")
    if int(seed) < VAL_SEED0:
        raise ValueError("evaluation worlds use seeds of the validation range")
    from crucible.research.tasks import build_tasks
    t = build_tasks([(family, int(seed))])[0]           # validated (private reference for the score), cached
    return World(f"val/{family}/{int(seed)}", family, "val", fam.transfer, int(seed), int(t.world_seed),
                 t.mechanism(), t)


# ====================================================================== the fixed exploration design
def design(spec: dict, seed: int, ticks: int, base: int = 2, blocks: tuple[int, ...] = (1, 2, 3, 4),
           p_change: float = 0.5) -> list[dict[str, float]]:
    """Settings per tick. Ticks 0..base-1 at the defaults; then blocks of 1-4 ticks (uniform), each block re-drawing every lever
    with probability ``p_change`` uniformly over its public range (at least one lever changes per block).
    A function of (public spec, seed) only: identical for every arm."""
    rng = np.random.default_rng([int(seed) % (2 ** 32), 4242])
    levers = spec["levers"]
    cur = {lv["name"]: float(lv["default"]) for lv in levers}
    out: list[dict[str, float]] = []
    while len(out) < min(base, ticks):
        out.append(dict(cur))
    while len(out) < ticks:
        n = int(rng.choice(blocks))
        new = dict(cur)
        changed = False
        while not changed:
            for lv in levers:
                if rng.random() < p_change:
                    v = float(lv["min"]) + float(rng.random()) * (float(lv["max"]) - float(lv["min"]))
                    v = float(round(v)) if lv["integer"] else round(v, 4)
                    if v != cur[lv["name"]]:
                        new[lv["name"]] = v
                        changed = True
        cur = new
        for _ in range(n):
            if len(out) < ticks:
                out.append(dict(cur))
    return out


def collect(world: World, settings: list[dict[str, float]], world_seed: int | None = None) -> list[dict]:
    """Run the facility (kernel-free twin, single seat, no money limits) under ``settings`` and return the PUBLIC
    record of every tick: {"t", "settings", "readings", "revenue", "cost"}. Nothing private is read."""
    from crucible.mechanisms.sim import MechSim
    sim = MechSim(world._mech, int(world.world_seed if world_seed is None else world_seed), "r1")
    out = []
    for t, x in enumerate(settings):
        r = sim.step(dict(x))
        out.append({"t": t, "settings": {k: float(v) for k, v in sim.settings[0].items()},
                    "readings": {k: float(v) for k, v in r.readings[0].items()},
                    "revenue": float(r.revenue[0]), "cost": float(r.cost[0])})
    return out


def probe_seed(world: World) -> int:
    """World seed of the experimenter's held-out probe trajectory (same mechanism, independent noise)."""
    return _h("gml_cru-probe", world.wid, world.world_seed) % (2 ** 31)


def design_seed(world: World, which: str = "main") -> int:
    return _h("gml_cru-design", which, world.wid) % (2 ** 31)


def decouple(history: list[dict], other_settings: list[dict[str, float]]) -> list[dict]:
    """The irrelevant-source control: the readings of ``history`` shown with the settings of an INDEPENDENT design, so
    that no lever is related to any gauge (gauge dynamics, noise and scales are kept)."""
    out = []
    for rec, x in zip(history, other_settings):
        r = dict(rec)
        r["settings"] = {k: float(x[k]) for k in rec["settings"]}
        out.append(r)
    return out


__all__ = ["TRAIN_FAMILIES", "EVAL_FAMILIES", "World", "SealedFamilyError", "check_family", "train_world",
           "eval_world", "design", "collect", "probe_seed", "design_seed", "decouple"]
