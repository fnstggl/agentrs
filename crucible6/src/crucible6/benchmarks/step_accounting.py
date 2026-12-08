"""Experience accounting and the append-only run record (contract v5 sections 6-7; Part III section 11, Part IV 26.1).

    ledger = ExperienceLedger(world_id="ladder-L0/...", prior=checkpoint_meta.get("experience"))
    ledger.record_rollout(env_ticks=..., active=..., slot_steps=..., episodes=...)
    ledger.record_update(gradient_updates=..., replayed=..., imagined=...)
    ledger.record_evaluation(transitions=..., env_ticks=...)
    ledger.snapshot()   # {"run", "current_world", "lifetime", "prior_environmental", "pretraining", "world_id"}

    w = RunRecordWriter(path, run_id)             # append-only JSONL, one file per run
    w.write("run_start", ...); w.write("progress", ...); ...; read_run_record(path) verifies it

Definitions (contract v5 6): a real transition is one ACTIVE agent taking an action and receiving its resulting
observation (dead agents, slots awaiting respawn and padding are never counted; they are reported separately as
inactive slot-steps); environment ticks are world-slot steps; evaluation, imagined and replayed transitions are
separate counters and never real experience. `lifetime` = prior environmental experience (inherited with the weights
from a checkpoint) + this run; `current_world` = since entering the current world distribution; pretraining (data
outside Crucible) is declared separately and is None for Track A learners.

Run record: every line is a JSON object with schema "crucible6.run_record", schema_version, run_id, seq (0, 1, ...),
record_type, time_utc and prev_sha256 (sha256 of the previous line's bytes; 64 zeros for the first line), so
truncation, reordering or in-place edits are detected by read_run_record. Files are opened in append mode only.
Fields of Part IV 26.1 that a run does not measure are present with the value None and listed under
"not_measured" (honestly empty, never estimated).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "crucible6.run_record"
SCHEMA_VERSION = 1
RECORD_TYPES = ("run_start", "progress", "checkpoint", "evaluation", "schedule", "run_end", "failure", "resume")

# log-spaced cumulative real-transition budgets (Part III section 12)
LOG_BUDGETS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000,
               100_000_000)

# Part IV 26.1 fields this harness does not measure (other workstreams fill them in their own records)
NOT_MEASURED_26_1 = ("verified_discoveries", "unverified_discoveries", "learned_skill_statistics",
                     "causal_prediction_scores", "intervention_scores", "generalization", "retention")


def budget_schedule(max_transitions: int, budgets=LOG_BUDGETS) -> list[int]:
    """The log-spaced budgets that fit within max_transitions (the cut to measured throughput is the caller's
    choice of max_transitions; see cut_to_throughput)."""
    return [int(b) for b in budgets if int(b) <= int(max_transitions)]


def cut_to_throughput(transitions_per_second: float, wall_budget_seconds: float, hard_max: int = LOG_BUDGETS[-1],
                      already: int = 0) -> int:
    """Largest cumulative budget reachable: already + rate x remaining wall time, capped at hard_max."""
    return int(min(hard_max, already + max(0.0, transitions_per_second) * max(0.0, wall_budget_seconds)))


@dataclass
class StepCounters:
    environment_ticks: int = 0
    agent_environment_transitions: int = 0       # active only
    inactive_slot_steps: int = 0                 # dead / awaiting respawn / padding: never experience
    episodes_completed: int = 0
    terminated: int | None = 0                   # None where the path cannot split done (fused PPO path)
    truncated: int | None = 0
    evaluation_transitions: int = 0
    evaluation_environment_ticks: int = 0
    imagined_model_transitions: int = 0
    replayed_transitions: int = 0
    gradient_updates: int = 0
    learner_updates: int = 0

    def add(self, other: "StepCounters") -> "StepCounters":
        out = {}
        for f in dataclasses.fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            out[f.name] = None if a is None or b is None else a + b
        return StepCounters(**out)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "StepCounters":
        if not d:
            return cls()
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class ExperienceLedger:
    def __init__(self, world_id: str, prior: dict | None = None, pretraining: dict | None = None):
        self.prior = StepCounters.from_dict((prior or {}).get("lifetime"))
        self.prior_worlds = list((prior or {}).get("worlds", []))
        self.pretraining = pretraining                 # None: no data from outside Crucible (Track A)
        self.run = StepCounters()
        self.world_id = str(world_id)
        self.current_world = StepCounters()
        self.worlds = [self.world_id]

    def enter_world(self, world_id: str) -> None:
        """The learner moves to a new world distribution: current-world counters restart, lifetime continues."""
        self.world_id = str(world_id)
        self.current_world = StepCounters()
        self.worlds.append(self.world_id)

    def _add(self, **kw) -> None:
        delta = StepCounters(**kw)
        for name in ("run", "current_world"):
            setattr(self, name, getattr(self, name).add(delta))

    def record_rollout(self, env_ticks: int, active: int, slot_steps: int, episodes: int,
                       terminated: int | None = None, truncated: int | None = None) -> None:
        active, slot_steps = int(active), int(slot_steps)
        if not 0 <= active <= slot_steps:
            raise ValueError(f"active transitions {active} outside [0, slot steps {slot_steps}]")
        self._add(environment_ticks=int(env_ticks), agent_environment_transitions=active,
                  inactive_slot_steps=slot_steps - active, episodes_completed=int(episodes),
                  terminated=None if terminated is None else int(terminated),
                  truncated=None if truncated is None else int(truncated))

    def record_update(self, gradient_updates: int = 0, replayed: int = 0, imagined: int = 0,
                      learner_updates: int = 1) -> None:
        self._add(gradient_updates=int(gradient_updates), replayed_transitions=int(replayed),
                  imagined_model_transitions=int(imagined), learner_updates=int(learner_updates))

    def record_evaluation(self, transitions: int, env_ticks: int) -> None:
        self._add(evaluation_transitions=int(transitions), evaluation_environment_ticks=int(env_ticks))

    def lifetime(self) -> StepCounters:
        return self.prior.add(self.run)

    def snapshot(self) -> dict:
        return {"run": self.run.to_dict(), "current_world": dict(self.current_world.to_dict(), world_id=self.world_id),
                "lifetime": self.lifetime().to_dict(), "prior_environmental": self.prior.to_dict(),
                "pretraining": self.pretraining, "worlds": self.prior_worlds + self.worlds}

    def to_meta(self) -> dict:
        """What a checkpoint carries so the next run can account lifetime experience."""
        return {"lifetime": self.lifetime().to_dict(), "worlds": self.prior_worlds + self.worlds,
                "pretraining": self.pretraining}


# ------------------------------------------------------------------------------------------------ run record
def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


class RunRecordError(ValueError):
    pass


class RunRecordWriter:
    """Append-only JSONL writer of one run's record. Opening an existing file requires resume=True and the same
    run_id; the writer then continues the sequence and hash chain with a `resume` record."""

    def __init__(self, path, run_id: str, resume: bool = False):
        self.path = Path(path)
        self.run_id = str(run_id)
        self.seq = 0
        self.prev = "0" * 64
        if self.path.exists() and self.path.stat().st_size > 0:
            if not resume:
                raise RunRecordError(f"{self.path} exists; pass resume=True to append to it")
            lines = read_run_record(self.path)
            if lines[0]["run_id"] != self.run_id:
                raise RunRecordError(f"{self.path} belongs to run {lines[0]['run_id']!r}")
            self.seq = lines[-1]["seq"] + 1
            raw = self.path.read_bytes().rstrip(b"\n").split(b"\n")[-1]
            self.prev = hashlib.sha256(raw).hexdigest()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.write("resume", note="writer reopened; previous lines verified")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record_type: str, **fields) -> dict:
        if record_type not in RECORD_TYPES:
            raise RunRecordError(f"unknown record type {record_type!r}")
        rec = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "run_id": self.run_id, "seq": self.seq,
               "record_type": record_type, "time_utc": _utc(), "prev_sha256": self.prev}
        clash = set(rec) & set(fields)
        if clash:
            raise RunRecordError(f"reserved keys {sorted(clash)}")
        rec.update(fields)
        line = json.dumps(rec, sort_keys=True, default=_json_default, allow_nan=False).encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)
        self.prev = hashlib.sha256(line).hexdigest()
        self.seq += 1
        return rec


def read_run_record(path) -> list[dict]:
    """Parse and verify a run record: schema, contiguous seq from 0, one run_id, and the prev_sha256 chain."""
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise RunRecordError("truncated last line")
    out, prev = [], "0" * 64
    for i, line in enumerate(raw.split(b"\n")[:-1] if raw else []):
        rec = json.loads(line)
        if rec.get("schema") != SCHEMA or rec.get("seq") != i or rec.get("prev_sha256") != prev:
            raise RunRecordError(f"line {i}: schema / sequence / hash chain broken")
        if out and rec["run_id"] != out[0]["run_id"]:
            raise RunRecordError(f"line {i}: run_id changed")
        out.append(rec)
        prev = hashlib.sha256(line).hexdigest()
    if not out:
        raise RunRecordError("empty run record")
    return out


def not_measured_block() -> dict:
    return {k: None for k in NOT_MEASURED_26_1}
