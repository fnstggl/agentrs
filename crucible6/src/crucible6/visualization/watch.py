"""Milestone detection for automatic report regeneration (directive 26.5: regenerate after completed evaluation
checkpoints and experiment milestones).

`MilestoneWatcher.poll()` returns the milestones that appeared since the previous poll. It tails every run-record
file under the telemetry roots READ-ONLY, from the byte offset it reached last time, and only complete lines count.
It also tracks the size and mtime of the WS-DX registry stores. A milestone is a new record of type
MILESTONE_TYPES (a run started, a completed checkpoint, an evaluation of a checkpoint, a discovery reference or skill
statistics, a failure, a run end) or a changed registry store. Progress records alone do not trigger regeneration:
they arrive every minute and carry no new evaluation. The caller coalesces milestones (scripts/observatory_service.py
regenerates at most once per --min-interval). A file that shrank or was replaced is re-read from the start and
reported (`rewritten`), because run records are append-only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..telemetry.loader import find_telemetry

MILESTONE_TYPES = ("run_start", "checkpoint", "evaluation", "run_end", "discovery_ref", "skill_stats",
                   "failure")


@dataclass
class _Tail:
    offset: int = 0
    inode: int | None = None


@dataclass
class MilestoneWatcher:
    telemetry_roots: list
    registry_files: callable = None                  # () -> list of registry store paths
    tails: dict = field(default_factory=dict)
    registry_state: dict = field(default_factory=dict)

    def poll(self) -> list:
        events = []
        for p in find_telemetry(self.telemetry_roots):
            try:
                st = p.stat()
            except OSError:
                continue
            t = self.tails.setdefault(str(p), _Tail())
            if t.inode is not None and (st.st_ino != t.inode or st.st_size < t.offset):
                events.append(("rewritten", str(p)))
                t.offset = 0
            t.inode = st.st_ino
            if st.st_size <= t.offset:
                continue
            with open(p, "rb") as f:
                f.seek(t.offset)
                chunk = f.read(st.st_size - t.offset)
            end = chunk.rfind(b"\n")
            if end < 0:
                continue                             # only an incomplete line so far
            for line in chunk[: end + 1].split(b"\n"):
                if not line.strip():
                    continue
                try:
                    rt = json.loads(line).get("record_type")
                except (ValueError, AttributeError):
                    continue
                if rt in MILESTONE_TYPES:
                    events.append((rt, str(p)))
            t.offset += end + 1
        for p in (self.registry_files() if self.registry_files else []):
            try:
                st = Path(p).stat()
            except OSError:
                continue
            key = (st.st_size, st.st_mtime_ns)
            if self.registry_state.get(str(p)) != key:
                self.registry_state[str(p)] = key
                events.append(("registry", str(p)))
        return events
