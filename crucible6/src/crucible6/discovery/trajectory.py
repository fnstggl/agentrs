"""EVALUATOR-SIDE trajectory records: what the untargeted detector reads (protocol section 6).

A record is the event provenance of one rollout of one policy over a WorldSet (rollout.Episode) or of a stretch of a
training stream, plus the evaluator-side world params needed to fingerprint mechanisms. It is written to an
evaluator-private directory; it never contains learner internals (no hidden states, logits, values or losses) and is
never read by a learner.

    tr = from_episode(ep, ws, run_id=..., learner_id=..., checkpoint={"id", "transitions"}, source="evaluation")
    save(tr, dir); tr = load(dir)

Header fields: schema, run_id, learner_id, checkpoint (id and lifetime training transitions at the checkpoint, or
None), source ("evaluation" | "training"), exact_transitions (True only when ``rec["transition_index"]`` [T, B] gives
the learner's exact lifetime transition count at the start of each tick: training streams), cfg (json), aliases,
world_set (provenance + content hash), development flag.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np

TRAJ_SCHEMA = "crucible6/discovery-trajectory/v1"


@dataclasses.dataclass
class TrajectoryRecord:
    header: dict
    rec: dict           # per tick [T, B, A(, ...)]: actions, valid, ok, credited, r_star, react_tried, denergy, energy,
    #                     pos, dir, carry_units, obs_proj (+ optional transition_index [T, B])
    world: dict         # per tick [T, B, R]: rx_cell, rx_agent
    params: list        # evaluator-side unpadded params per world (fingerprinting only)
    cfg: object = None

    @property
    def T(self) -> int:
        return int(self.rec["actions"].shape[0])

    @property
    def B(self) -> int:
        return int(self.rec["actions"].shape[1])

    @property
    def A(self) -> int:
        return int(self.rec["actions"].shape[2])

    def n_reactions(self, b: int) -> int:
        return int(np.asarray(self.params[b]["rx_reactants"]).shape[0])

    def exact_transition(self, t: int, b: int) -> int | None:
        if not self.header.get("exact_transitions") or "transition_index" not in self.rec:
            return None
        return int(self.rec["transition_index"][t, b])


def from_episode(ep, ws, run_id: str, learner_id: str, checkpoint: dict | None, source: str = "evaluation",
                 development: bool = True, transition_index=None) -> TrajectoryRecord:
    if source not in ("evaluation", "training"):
        raise ValueError("source is 'evaluation' or 'training'")
    rec = dict(ep.rec)
    exact = transition_index is not None
    if exact:
        rec["transition_index"] = np.asarray(transition_index, np.int64)
    header = {"schema": TRAJ_SCHEMA, "run_id": run_id, "learner_id": learner_id, "checkpoint": checkpoint,
              "source": source, "exact_transitions": exact, "cfg": json.loads(ws.cfg.to_json()),
              "aliases": list(ws.aliases), "world_set": {"provenance": ws.provenance,
                                                         "content_sha256": ws.content_sha256()},
              "development": bool(development), "T": ep.T, "checks": ep.checks}
    return TrajectoryRecord(header, rec, dict(ep.world), [dict(p) for p in ws.params], ws.cfg)


def save(tr: TrajectoryRecord, d) -> Path:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    arrays = {f"rec/{k}": v for k, v in tr.rec.items()}
    arrays.update({f"world/{k}": v for k, v in tr.world.items()})
    for b, p in enumerate(tr.params):
        arrays.update({f"params/{b}/{k}": np.asarray(v) for k, v in p.items()})
    np.savez_compressed(d / "trajectory.npz", **arrays)
    (d / "header.json").write_text(json.dumps(tr.header, indent=1, sort_keys=True, default=_default))
    return d


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load(d) -> TrajectoryRecord:
    from ..config import WorldConfig
    d = Path(d)
    header = json.loads((d / "header.json").read_text())
    if header.get("schema") != TRAJ_SCHEMA:
        raise ValueError(f"{d}: not a {TRAJ_SCHEMA} record")
    z = np.load(d / "trajectory.npz")
    rec = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("rec/")}
    world = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("world/")}
    B = rec["actions"].shape[1]
    params = [{k.split("/", 2)[2]: z[k] for k in z.files if k.startswith(f"params/{b}/")} for b in range(B)]
    cfg = WorldConfig.from_json(json.dumps(header["cfg"]))
    return TrajectoryRecord(header, rec, world, params, cfg)
