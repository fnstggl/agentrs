"""Per-task knowledge utilization tracking (Phase III-B instrumentation).

Tracks six binary states for each knowledge entry that was available during a task:

  available   -- the entry existed in the briefing package (catalog or briefing sections) or was
                 reachable via the ``wm`` pull tool.
  retrieved   -- the entry appeared by id in the briefing text, or was explicitly pulled via the
                 wm tool (search/read/recall result included the entry id).
  applicable  -- at least one action taken in the task matched the entry's scope: the action's
                 name or args touched the domain/job path that the entry covers.
  followed    -- the executor took an action whose outcome is consistent with what the entry
                 recommends: the entry id appeared in the observation string immediately after the
                 action, or the action name matches a verb in the entry's brief.
  helped      -- set after feedback: True if the task score with the entry retrieved was >= 0.5
                 (a heuristic threshold, not a counterfactual -- the counterfactual eval is M5).
                 None until ``finish_task`` is called.

The 16-of-37 failure mode (P2 diagnosis) corresponds to cases where retrieved=True, applicable=True,
followed=False.  The utilization rate is ``followed / (retrieved & applicable)`` over many tasks.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any


@dataclasses.dataclass
class EntryUtilization:
    """Utilization state for one entry in one task."""
    task_id: str
    entry_id: str
    available: bool = False   # in package (briefing/catalog/reachable via wm)
    retrieved: bool = False   # appeared in served briefing or pulled via wm tool
    applicable: bool = False  # an action in the task matched the entry's scope
    followed: bool = False    # executor action was consistent with the entry
    helped: bool | None = None  # None until feedback; True if score >= 0.5

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


class UtilizationTracker:
    """Tracks per-task utilization of knowledge entries.

    Lifecycle::

        tracker.start_task(task_id, briefing_entry_ids)
        # ... for each step ...
        tracker.mark_retrieved(entry_id)
        tracker.mark_applicable(entry_id)
        tracker.mark_followed(entry_id)
        summary = tracker.finish_task(feedback_score)

    ``finish_task`` returns a summary dict and also appends all entry-task records to the
    internal log, which ``to_jsonl()`` serialises.

    Thread-safety: not thread-safe; one tracker per task stream.
    """

    def __init__(self) -> None:
        self._current_task_id: str | None = None
        self._entries: dict[str, EntryUtilization] = {}  # entry_id -> state for current task
        self._log: list[EntryUtilization] = []  # completed records across all tasks

    # ---------------------------------------------------------------------- task lifecycle

    def start_task(self, task_id: str, briefing_entry_ids: list[str]) -> None:
        """Begin a new task.  ``briefing_entry_ids``: the ids present in the served package
        (``pkg.catalog_ids``).  Any previously open task is silently discarded; callers should
        call ``finish_task`` first."""
        self._current_task_id = task_id
        self._entries = {}
        for eid in briefing_entry_ids:
            u = EntryUtilization(task_id=task_id, entry_id=eid, available=True, retrieved=True)
            self._entries[eid] = u

    def mark_retrieved(self, entry_id: str) -> None:
        """Mark an entry as retrieved (appeared in a wm pull result or briefing).

        If the entry wasn't in the briefing package, creates a new record for it (available=True
        because it was reachable via the pull tool)."""
        if self._current_task_id is None:
            return
        if entry_id not in self._entries:
            self._entries[entry_id] = EntryUtilization(
                task_id=self._current_task_id, entry_id=entry_id, available=True)
        self._entries[entry_id].retrieved = True

    def mark_applicable(self, entry_id: str) -> None:
        """Mark an entry as applicable: an action in the task matched the entry's scope."""
        if self._current_task_id is None or entry_id not in self._entries:
            return
        self._entries[entry_id].applicable = True

    def mark_followed(self, entry_id: str) -> None:
        """Mark an entry as followed: the executor acted consistently with this entry."""
        if self._current_task_id is None or entry_id not in self._entries:
            return
        self._entries[entry_id].followed = True

    def finish_task(self, feedback: float) -> dict[str, Any]:
        """Close the current task.  Sets ``helped`` based on ``feedback >= 0.5``.
        Appends all per-entry records to the internal log and returns a summary dict.

        Returns::

            {
                "task_id": str,
                "feedback": float,
                "n_available": int,
                "n_retrieved": int,
                "n_applicable": int,
                "n_followed": int,
                "utilization_rate": float | None,  # followed / (retrieved & applicable); None if 0 denom
                "entries": [EntryUtilization.to_dict(), ...]
            }
        """
        helped = feedback >= 0.5
        records = list(self._entries.values())
        for rec in records:
            rec.helped = helped
            self._log.append(rec)

        n_avail = sum(1 for r in records if r.available)
        n_retr = sum(1 for r in records if r.retrieved)
        n_appl = sum(1 for r in records if r.applicable)
        n_foll = sum(1 for r in records if r.followed)
        # utilization_rate: of the entries that were both retrieved and applicable,
        # what fraction were followed?  This is the key diagnostic metric.
        denom = sum(1 for r in records if r.retrieved and r.applicable)
        numer = sum(1 for r in records if r.retrieved and r.applicable and r.followed)
        rate = (numer / denom) if denom > 0 else None

        summary = {
            "task_id": self._current_task_id,
            "feedback": feedback,
            "n_available": n_avail,
            "n_retrieved": n_retr,
            "n_applicable": n_appl,
            "n_followed": n_foll,
            "utilization_rate": rate,
            "entries": [r.to_dict() for r in records],
        }
        self._current_task_id = None
        self._entries = {}
        return summary

    # ---------------------------------------------------------------------- log access

    def to_jsonl(self) -> list[str]:
        """Return one JSON line per completed entry-task pair (across all finished tasks)."""
        return [r.to_json() for r in self._log]
