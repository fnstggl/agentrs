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

Run record: defined ONCE in crucible6.telemetry (WS-OBS; schema "crucible6.run_record", v1 = this harness's original
record, v2 = v1 + optional fields): every line carries schema, schema_version, run_id, seq, record_type, time_utc and
prev_sha256 (hash chain), so truncation, reordering or edits are detected; files are append-only. RunRecordWriter /
read_run_record are re-exported here from crucible6.telemetry. Fields of Part IV 26.1 a run does not measure are
present as None and listed under "not_measured" (never estimated).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

# The run record has ONE definition: crucible6.telemetry (WS-OBS; lead decision 2026-12-08). v1 of that schema is
# this harness's original record; the names below are re-exported for compatibility.
from ..telemetry import (NOT_MEASURED_26_1, RECORD_TYPES, SCHEMA, SCHEMA_VERSION, RunRecordError,  # noqa: E402,F401
                         RunRecordWriter, not_measured_block, read_run_record)

# log-spaced cumulative real-transition budgets (Part III section 12)
LOG_BUDGETS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000,
               100_000_000)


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
    terminated: int | None = 0                   # None only where a caller cannot split episode ends
    truncated: int | None = 0
    evaluation_transitions: int = 0
    evaluation_environment_ticks: int = 0
    imagined_model_transitions: int | None = 0   # never experience (model-generated)
    replayed_transitions: int | None = 0         # never experience (re-presented stored transitions)
    gradient_updates: int | None = 0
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

    def record_update(self, gradient_updates: int | None = 0, replayed: int | None = 0, imagined: int | None = 0,
                      learner_updates: int = 1) -> None:
        """None = not measurable for this learner: the counter becomes null (NOT MEASURED) from then on."""
        def i(x):
            return None if x is None else int(x)
        self._add(gradient_updates=i(gradient_updates), replayed_transitions=i(replayed),
                  imagined_model_transitions=i(imagined), learner_updates=int(learner_updates))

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
