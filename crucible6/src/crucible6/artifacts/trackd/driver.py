"""Track D world driver: runs scripted per-agent action generators against a backend, tracking artifacts online.

TRACK D (MASTER_SPEC Part 16): scripted controllers with privileged knowledge (they read the true state and the
hidden params). They show what the world PERMITS; their output is never evidence that a learner invents anything.

Scripts act only through the elementary action ids of the contract (``backend.spec``); the driver never edits the
world state after the scenario's setup (``TrackDWorld.state_edits`` stays empty and is part of the evidence).
"""
from __future__ import annotations

import copy

import numpy as np

from ..tracker import Tracker

TRACK = "D"


class ScriptError(RuntimeError):
    pass


class TrackDWorld:
    def __init__(self, backend, state, check_invariants: bool = True, track: bool = True):
        self.be = backend
        self.spec = backend.spec
        self.state = {k: np.array(v, copy=True) for k, v in state.items()}
        self.s0 = {k: np.array(v, copy=True) for k, v in state.items()}
        self.check = check_invariants
        self.tracker = Tracker(self.spec) if track else None
        self.ts = self.tracker.init(self.state) if track else None
        self.records = list(self.ts.init_records) if track else []
        self.actions_log: list[list[int]] = []
        self.ok_log: list[list[int]] = []
        self.inv_failures: list[dict] = []
        self.last_events = None
        self.state_edits: list[str] = []            # must stay empty after setup (evidence of "actions only")
        self.ticks = 0
        self.watch_cells: list = []                 # optional per-tick heat monitor (E5/v4 preconditions)
        self.watch_log: list = []                   # (tick, max heat over watch_cells)

    # ------------------------------------------------------------------ stepping
    def tick(self, actions) -> dict:
        acts = np.asarray(actions, np.int32)
        if acts.shape != (self.spec.A,) or (acts < 0).any() or (acts >= self.spec.n_actions).any():
            raise ScriptError(f"invalid action vector {acts.tolist()}")
        s1, ev = self.be.step(self.state, acts)
        if self.check:
            r = self.be.invariants(self.s0, s1)
            if not r.get("ok", False):
                self.inv_failures.append({"tick": int(s1["tick"]),
                                          "failed": sorted(k for k, v in r.items() if k.endswith("_ok") and not v)})
        self.state = s1
        if self.watch_cells:
            self.watch_log.append((int(s1["tick"]), max(int(s1["cell_heat"][tuple(c)]) for c in self.watch_cells)))
        if self.tracker is not None:
            self.ts, recs = self.tracker.step(self.ts, s1, ev)
            self.records.extend(recs)
        self.actions_log.append(acts.tolist())
        self.ok_log.append(np.asarray(ev["ok"]).astype(int).tolist())
        self.last_events = ev
        self.ticks += 1
        return ev

    def last_ok(self, i: int) -> bool:
        return bool(self.last_events is not None and int(self.last_events["ok"][i]))

    def fork(self) -> "TrackDWorld":
        """An exact copy (the world is deterministic, so a fork's future equals the original's for equal actions).
        Logs start empty; the tracker state and records are carried over."""
        w = copy.copy(self)
        w.state = {k: np.array(v, copy=True) for k, v in self.state.items()}
        w.records = list(self.records)
        w.actions_log, w.ok_log, w.inv_failures = [], [], []
        w.ticks = 0
        w.watch_cells, w.watch_log = [], []
        return w

    def run(self, scripts: dict, max_ticks: int = 20000, idle: int = 0) -> int:
        """Advance until every script (agent -> generator of action ids) is exhausted; agents without a script (or
        whose script finished) WAIT. Returns the number of ticks run."""
        gens = dict(scripts)
        n = 0
        while gens:
            if n >= max_ticks:
                raise ScriptError(f"scripts did not finish within {max_ticks} ticks")
            acts = [idle] * self.spec.A
            done = []
            for i, g in gens.items():
                try:
                    acts[i] = int(next(g))
                except StopIteration:
                    done.append(i)
            for i in done:
                del gens[i]
            if not gens and all(a == idle for a in acts):
                break
            self.tick(acts)
            n += 1
        return n

    def record(self, scripts: dict, n_ticks: int, idle: int = 0) -> np.ndarray:
        """Run scripts for exactly ``n_ticks`` (WAIT after they finish) and return the int[n, A] action sequence
        (used to build open-loop probe sequences in a fork)."""
        gens = dict(scripts)
        seq = []
        for _ in range(int(n_ticks)):
            acts = [idle] * self.spec.A
            for i in list(gens):
                try:
                    acts[i] = int(next(gens[i]))
                except StopIteration:
                    del gens[i]
            self.tick(acts)
            seq.append(acts)
        return np.asarray(seq, np.int32).reshape(int(n_ticks), self.spec.A)

    # ------------------------------------------------------------------ queries
    def art_at(self, cell) -> int:
        return int(self.ts.art[tuple(cell)]) if self.ts is not None else 0

    def pos(self, i: int) -> tuple[int, int]:
        return tuple(int(v) for v in self.state["agent_pos"][i])
