"""Exact experience accounting of a Mode B universe (docs/UNIVERSE_MODE_B.md section 6; RECOVERY_DIRECTIVE 14;
contract v5 section 6). HARNESS side: it reads only the per-tick masks the harness already has (valid = alive at the
start of the tick, born, died) and the learners' update reports.

Definitions:
* world_ticks: main-line ticks; slot_steps = world_ticks x n_agents;
* agent_environment_transitions (active): agents alive at the start of a tick (their action was taken and they receive
  the resulting observation); dead slots and slots awaiting respawn are inactive_slot_steps, never experience;
* per mind (the learner state driving a slot): lifetime active transitions (all experience its weights acted on),
  consumed (rows its updates learned from), discarded (rows dropped when a newcomer replaced it), updates, gradient
  updates, replayed transitions (PPO: (update_epochs - 1) x consumed; never new experience), bodies inhabited,
  created / retired tick;
* evaluation transitions (evaluator branches) are never part of these counters.
Every counter is an exact Python int; `snapshot()` and `delta(prev)` give the cumulative and incremental views.
"""
from __future__ import annotations

import copy
import json

import numpy as np

ACCOUNTING_FORMAT = "crucible6.universe.accounting/1"
MIND_KEYS = ("active", "consumed", "discarded", "updates", "gradient_updates", "replayed", "bodies")


class Accounting:
    def __init__(self, kinds, newborn: str):
        self.kinds = tuple(kinds)
        self.A = len(self.kinds)
        self.newborn = newborn
        self.world_ticks = 0
        self.active = 0
        self.inactive = 0
        self.slot = {k: [0] * self.A for k in ("active", "births", "deaths")}
        self.minds: dict[int, dict] = {}
        self.slot_mind = [0] * self.A
        self.next_mind = 1
        for s in range(self.A):
            self.slot_mind[s] = self.new_mind(s, 0)

    def new_mind(self, slot: int, tick: int) -> int:
        mid = self.next_mind
        self.next_mind += 1
        self.minds[mid] = {"id": mid, "kind": self.kinds[slot], "slot": int(slot), "created_tick": int(tick),
                           "retired_tick": None, **{k: 0 for k in MIND_KEYS}}
        self.minds[mid]["bodies"] = 1
        return mid

    def tick(self, tick: int, valid, born, died) -> list[int]:
        """Count one main-line tick (``tick`` = the tick of the new state). Returns the slots born this tick."""
        valid = np.asarray(valid, bool).reshape(self.A)
        born = np.asarray(born, bool).reshape(self.A)
        died = np.asarray(died, bool).reshape(self.A)
        self.world_ticks += 1
        n = int(valid.sum())
        self.active += n
        self.inactive += self.A - n
        for s in range(self.A):
            if valid[s]:
                self.slot["active"][s] += 1
                self.minds[self.slot_mind[s]]["active"] += 1
            if died[s]:
                self.slot["deaths"][s] += 1
            if born[s]:
                self.slot["births"][s] += 1
        return [int(s) for s in np.flatnonzero(born)]

    def birth(self, slot: int, tick: int) -> int | None:
        """A body is born in `slot`: `inherit` keeps the slot's mind (one more body), `newcomer` retires it and creates
        a new mind (returned)."""
        m = self.minds[self.slot_mind[slot]]
        if self.newborn == "inherit":
            m["bodies"] += 1
            return None
        m["retired_tick"] = int(tick)
        mid = self.new_mind(slot, tick)
        self.slot_mind[slot] = mid
        return mid

    def record_update(self, report: dict) -> None:
        for s, r in report["per_slot"].items():
            m = self.minds[self.slot_mind[int(s)]]
            m["consumed"] += int(r["consumed"])
            m["gradient_updates"] += int(r["gradient_updates"])
            m["replayed"] += int(r["replayed"])
            m["updates"] += int(bool(r["updated"]))

    def record_discard(self, mind_id: int, n: int) -> None:
        self.minds[int(mind_id)]["discarded"] += int(n)

    # ------------------------------------------------------------------ views
    def population(self) -> dict:
        out = {"all": {k: 0 for k in MIND_KEYS}}
        for kind in sorted(set(self.kinds)):
            out[kind] = {k: 0 for k in MIND_KEYS}
        for m in self.minds.values():
            for k in MIND_KEYS:
                out["all"][k] += m[k]
                out[m["kind"]][k] += m[k]
        out["all"]["minds"] = len(self.minds)
        out["all"]["minds_alive_slots"] = len(set(self.slot_mind))
        return out

    def snapshot(self) -> dict:
        return {"format": ACCOUNTING_FORMAT, "world_ticks": self.world_ticks, "slot_steps": self.world_ticks * self.A,
                "agent_environment_transitions": self.active, "inactive_slot_steps": self.inactive,
                "slots": copy.deepcopy(self.slot), "slot_mind": list(self.slot_mind),
                "minds": {str(k): dict(v) for k, v in sorted(self.minds.items())}, "population": self.population(),
                "newborn": self.newborn}

    @staticmethod
    def delta(cur: dict, prev: dict | None) -> dict:
        """Incremental experience between two snapshots (per population kind and per mind)."""
        if prev is None:
            prev = {"world_ticks": 0, "agent_environment_transitions": 0, "inactive_slot_steps": 0, "minds": {},
                    "population": {k: {kk: 0 for kk in MIND_KEYS} for k in cur["population"]}}
        out = {k: cur[k] - prev[k] for k in ("world_ticks", "agent_environment_transitions", "inactive_slot_steps")}
        out["population"] = {kind: {k: cur["population"][kind][k] - prev["population"].get(kind, {}).get(k, 0)
                                    for k in MIND_KEYS} for kind in cur["population"]}
        out["minds"] = {mid: {k: m[k] - prev["minds"].get(mid, {}).get(k, 0) for k in MIND_KEYS}
                        for mid, m in cur["minds"].items()}
        return out

    def step_counters(self) -> dict:
        """The run's StepCounters (telemetry.schema.STEP_COUNTER_KEYS) of the main line (population totals)."""
        pop = self.population()["all"]
        return {"environment_ticks": self.world_ticks, "agent_environment_transitions": self.active,
                "inactive_slot_steps": self.inactive, "episodes_completed": int(sum(self.slot["deaths"])),
                "terminated": int(sum(self.slot["deaths"])), "truncated": 0, "evaluation_transitions": 0,
                "evaluation_environment_ticks": 0, "imagined_model_transitions": 0,
                "replayed_transitions": pop["replayed"], "gradient_updates": pop["gradient_updates"],
                "learner_updates": pop["updates"]}

    # ------------------------------------------------------------------ persistence
    def to_json(self) -> str:
        return json.dumps({"format": ACCOUNTING_FORMAT, "kinds": list(self.kinds), "newborn": self.newborn,
                           "world_ticks": self.world_ticks, "active": self.active, "inactive": self.inactive,
                           "slot": self.slot, "slot_mind": self.slot_mind, "next_mind": self.next_mind,
                           "minds": [self.minds[k] for k in sorted(self.minds)]}, sort_keys=True,
                          separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "Accounting":
        d = json.loads(text)
        if d.get("format") != ACCOUNTING_FORMAT:
            raise ValueError("not a universe accounting state")
        a = cls.__new__(cls)
        a.kinds, a.A, a.newborn = tuple(d["kinds"]), len(d["kinds"]), d["newborn"]
        a.world_ticks, a.active, a.inactive = int(d["world_ticks"]), int(d["active"]), int(d["inactive"])
        a.slot = {k: [int(x) for x in v] for k, v in d["slot"].items()}
        a.slot_mind = [int(x) for x in d["slot_mind"]]
        a.next_mind = int(d["next_mind"])
        a.minds = {int(m["id"]): dict(m) for m in d["minds"]}
        return a


__all__ = ["Accounting", "MIND_KEYS"]
