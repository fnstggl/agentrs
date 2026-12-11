"""Tests for swm2.runtime.utilization (Phase III-B, no live LLM calls, no live repos).

Covers:
  - UtilizationTracker: start_task, mark_*, finish_task, utilization_rate, helped flag
  - UtilizationTracker.to_jsonl: format, field completeness
  - action-conditioned retrieval (checklist.action_conditioned_entries): relevance ranking,
    scope filtering, zero-score exclusion, empty-query short-circuit
  - UtilizationPlugin: brief hook reads pkg ids, after_action scans obs for entry ids,
    on_task_end writes log lines via tracker
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from swm2.runtime.utilization.tracker import EntryUtilization, UtilizationTracker
from swm2.runtime.utilization.checklist import action_conditioned_entries
from swm2.runtime.utilization.plugin import UtilizationPlugin, _extract_ids


# =================================================================================================
# Helpers / stubs
# =================================================================================================

def _make_tracker_with_task(entry_ids: list[str]) -> UtilizationTracker:
    t = UtilizationTracker()
    t.start_task("task-01", entry_ids)
    return t


class FakeEntry:
    """Minimal stand-in for swm2.knowledge.schema.Entry."""

    def __init__(self, eid: str, brief: str, scope_path: str = ""):
        self.id = eid
        self.brief = brief
        self.body = ""
        self._scope_path = scope_path
        # Scope attribute (we only need .paths for action_conditioned_entries's internal call)

    def search_text(self) -> str:
        return f"{self.brief} {self.body}"


class FakeHit:
    def __init__(self, eid: str):
        self.id = eid


class FakeView:
    """Minimal stand-in for KnowledgeView with recall() and peek()."""

    def __init__(self, entries: list[FakeEntry]) -> None:
        self._entries = {e.id: e for e in entries}

    def recall(self, scope: str, k: int = 200, **_kw: Any) -> list[FakeHit]:
        return [FakeHit(eid) for eid in list(self._entries)[:k]]

    def peek(self, eid: str) -> FakeEntry | None:
        return self._entries.get(eid)


class FakeRepo:
    """Minimal stand-in for Repository with a .view attribute."""

    def __init__(self, entries: list[FakeEntry]) -> None:
        self.view = FakeView(entries)


class FakeKnowledgePlugin:
    """Minimal stand-in for KnowledgePlugin, so UtilizationPlugin can read catalog_ids."""

    name = "knowledge"

    def __init__(self, catalog_ids: list[str], repo: Any = None, scope: str = "") -> None:
        self.trace = {"package": {"catalog_ids": catalog_ids}}
        self.repo = repo
        self.scope = scope


class FakeRunContext:
    """Minimal stand-in for RunContext (only the ctx.scratch and ctx.log interface)."""

    def __init__(self) -> None:
        self.scratch: dict[str, Any] = {}
        self._events: list[dict[str, Any]] = []
        self.turn = 0

    def log(self, plugin: str, kind: str, **data: Any) -> None:
        self._events.append({"plugin": plugin, "kind": kind, **data})


class FakeTask:
    def __init__(self, task_id: str = "task-01") -> None:
        self.id = task_id


class FakeTransition:
    """Minimal stand-in for Transition."""

    def __init__(self, action: str, args: dict[str, Any], observation: str, ok: bool = True,
                 step: int = 0) -> None:
        self.action = action
        self.args = args
        self.observation = observation
        self.ok = ok
        self.step = step
        self.source = "llm"
        self.turn = 0


class FakeEpisode:
    """Minimal stand-in for Episode2 (only used in on_task_end)."""
    pass


# =================================================================================================
# UtilizationTracker tests
# =================================================================================================

class TestUtilizationTracker:

    def test_start_task_marks_briefed_entries_available_and_retrieved(self):
        t = _make_tracker_with_task(["r-001", "r-002"])
        assert "r-001" in t._entries
        assert t._entries["r-001"].available is True
        assert t._entries["r-001"].retrieved is True

    def test_mark_retrieved_creates_entry_if_missing(self):
        t = _make_tracker_with_task([])
        t.mark_retrieved("r-new")
        assert "r-new" in t._entries
        assert t._entries["r-new"].retrieved is True
        assert t._entries["r-new"].available is True  # reachable via pull tool

    def test_mark_applicable_sets_flag(self):
        t = _make_tracker_with_task(["r-001"])
        t.mark_applicable("r-001")
        assert t._entries["r-001"].applicable is True

    def test_mark_applicable_no_op_for_unknown_entry(self):
        t = _make_tracker_with_task(["r-001"])
        t.mark_applicable("r-unknown")  # should not raise
        assert "r-unknown" not in t._entries

    def test_mark_followed_sets_flag(self):
        t = _make_tracker_with_task(["r-001"])
        t.mark_followed("r-001")
        assert t._entries["r-001"].followed is True

    def test_finish_task_returns_summary_fields(self):
        t = _make_tracker_with_task(["r-001", "r-002"])
        t.mark_applicable("r-001")
        t.mark_followed("r-001")
        summary = t.finish_task(0.8)
        assert summary["task_id"] == "task-01"
        assert summary["n_available"] == 2
        assert summary["n_retrieved"] == 2
        assert summary["n_applicable"] == 1
        assert summary["n_followed"] == 1
        assert summary["feedback"] == pytest.approx(0.8)

    def test_finish_task_helped_true_when_feedback_at_threshold(self):
        t = _make_tracker_with_task(["r-001"])
        summary = t.finish_task(0.5)
        assert all(e["helped"] is True for e in summary["entries"])

    def test_finish_task_helped_false_when_feedback_below_threshold(self):
        t = _make_tracker_with_task(["r-001"])
        summary = t.finish_task(0.4)
        assert all(e["helped"] is False for e in summary["entries"])

    def test_utilization_rate_is_none_when_zero_applicable_retrieved(self):
        t = _make_tracker_with_task(["r-001"])
        # r-001 is retrieved but not applicable
        summary = t.finish_task(0.0)
        assert summary["utilization_rate"] is None

    def test_utilization_rate_correct(self):
        t = _make_tracker_with_task(["r-001", "r-002"])
        t.mark_applicable("r-001")
        t.mark_applicable("r-002")
        t.mark_followed("r-001")
        # r-002 applicable but not followed
        summary = t.finish_task(0.9)
        assert summary["utilization_rate"] == pytest.approx(0.5)

    def test_finish_task_clears_state(self):
        t = _make_tracker_with_task(["r-001"])
        t.finish_task(1.0)
        assert t._current_task_id is None
        assert t._entries == {}

    def test_finish_task_appends_to_log(self):
        t = _make_tracker_with_task(["r-001", "r-002"])
        t.finish_task(1.0)
        assert len(t._log) == 2

    def test_multiple_tasks_accumulate_log(self):
        t = UtilizationTracker()
        t.start_task("task-A", ["r-001"])
        t.finish_task(0.8)
        t.start_task("task-B", ["r-002", "r-003"])
        t.finish_task(0.1)
        assert len(t._log) == 3

    def test_mark_calls_before_start_task_are_silent(self):
        t = UtilizationTracker()  # no start_task called
        t.mark_retrieved("r-001")  # should not raise
        t.mark_applicable("r-001")
        t.mark_followed("r-001")


# =================================================================================================
# JSONL output tests
# =================================================================================================

class TestToJsonl:

    def test_to_jsonl_produces_one_line_per_entry_per_task(self):
        t = _make_tracker_with_task(["r-001", "r-002"])
        t.finish_task(1.0)
        lines = t.to_jsonl()
        assert len(lines) == 2

    def test_to_jsonl_lines_are_valid_json(self):
        t = _make_tracker_with_task(["r-001"])
        t.mark_applicable("r-001")
        t.mark_followed("r-001")
        t.finish_task(0.7)
        for line in t.to_jsonl():
            obj = json.loads(line)
            assert "entry_id" in obj
            assert "task_id" in obj

    def test_to_jsonl_all_fields_present(self):
        t = _make_tracker_with_task(["r-001"])
        t.finish_task(0.6)
        obj = json.loads(t.to_jsonl()[0])
        for field in ("task_id", "entry_id", "available", "retrieved", "applicable", "followed", "helped"):
            assert field in obj, f"missing field: {field}"

    def test_to_jsonl_state_correct(self):
        t = _make_tracker_with_task(["r-001"])
        t.mark_applicable("r-001")
        t.mark_followed("r-001")
        t.finish_task(0.9)
        obj = json.loads(t.to_jsonl()[0])
        assert obj["available"] is True
        assert obj["retrieved"] is True
        assert obj["applicable"] is True
        assert obj["followed"] is True
        assert obj["helped"] is True

    def test_to_jsonl_multiple_tasks(self):
        t = UtilizationTracker()
        t.start_task("task-X", ["r-001"])
        t.finish_task(1.0)
        t.start_task("task-Y", ["r-002"])
        t.finish_task(0.0)
        lines = t.to_jsonl()
        assert len(lines) == 2
        ids = {json.loads(l)["task_id"] for l in lines}
        assert ids == {"task-X", "task-Y"}


# =================================================================================================
# action_conditioned_entries tests
# =================================================================================================

class TestActionConditionedEntries:

    def _make_entries(self) -> list[FakeEntry]:
        return [
            FakeEntry("r-login", "user must login before submitting form action login"),
            FakeEntry("r-submit", "submit button click must have valid csrf token"),
            FakeEntry("r-logout", "logout clears session"),
            FakeEntry("r-unrelated", "inventory restocking weekly schedule"),
        ]

    def test_returns_relevant_entries_for_action(self):
        repo = FakeRepo(self._make_entries())
        results = action_conditioned_entries(repo, action="login", target="", scope="")
        ids = [e.id for e in results]
        assert "r-login" in ids

    def test_irrelevant_entries_excluded(self):
        repo = FakeRepo(self._make_entries())
        results = action_conditioned_entries(repo, action="login", target="", scope="")
        ids = [e.id for e in results]
        # r-unrelated mentions "weekly schedule" -- no overlap with "login"
        assert "r-unrelated" not in ids

    def test_target_contributes_to_relevance(self):
        repo = FakeRepo(self._make_entries())
        results = action_conditioned_entries(repo, action="click", target="submit", scope="")
        ids = [e.id for e in results]
        assert "r-submit" in ids

    def test_empty_action_and_target_returns_empty(self):
        repo = FakeRepo(self._make_entries())
        results = action_conditioned_entries(repo, action="", target="", scope="")
        assert results == []

    def test_at_most_20_entries_returned(self):
        # 25 entries all mentioning "click"
        entries = [FakeEntry(f"r-{i:03d}", f"click action {i} to proceed") for i in range(25)]
        repo = FakeRepo(entries)
        results = action_conditioned_entries(repo, action="click", target="", scope="")
        assert len(results) <= 20

    def test_results_are_entries_with_id_attribute(self):
        repo = FakeRepo(self._make_entries())
        results = action_conditioned_entries(repo, action="login", target="", scope="")
        for entry in results:
            assert hasattr(entry, "id")
            assert hasattr(entry, "brief")

    def test_no_entries_in_repo_returns_empty(self):
        repo = FakeRepo([])
        results = action_conditioned_entries(repo, action="click", target="button", scope="")
        assert results == []


# =================================================================================================
# _extract_ids helper tests
# =================================================================================================

class TestExtractIds:

    def test_extracts_bracketed_ids(self):
        text = "see [r-001] and [q-login-flow] for details"
        ids = _extract_ids(text)
        assert "r-001" in ids
        assert "q-login-flow" in ids

    def test_ignores_short_ids(self):
        text = "[a] is too short"
        ids = _extract_ids(text)
        assert "a" not in ids

    def test_ignores_uppercase_start(self):
        text = "[RFC-001] should not match (uppercase)"
        ids = _extract_ids(text)
        assert "RFC-001" not in ids

    def test_empty_text_returns_empty_set(self):
        assert _extract_ids("") == set()


# =================================================================================================
# UtilizationPlugin integration tests
# =================================================================================================

class TestUtilizationPlugin:

    def test_brief_starts_tracker_with_catalog_ids(self):
        kp = FakeKnowledgePlugin(["r-001", "r-002"])
        plugin = UtilizationPlugin(knowledge_plugin=kp)
        plugin.brief(FakeTask("task-01"))
        # Tracker should have started with the two catalog ids
        assert "r-001" in plugin.tracker._entries
        assert "r-002" in plugin.tracker._entries

    def test_after_action_marks_retrieved_from_observation(self):
        kp = FakeKnowledgePlugin(["r-001"])
        plugin = UtilizationPlugin(knowledge_plugin=kp)
        plugin.brief(FakeTask("task-01"))
        ctx = FakeRunContext()
        tr = FakeTransition("get", {"key": "x"}, observation="result [r-new] confirmed")
        plugin.after_action(ctx, tr)
        assert "r-new" in plugin.tracker._entries
        assert plugin.tracker._entries["r-new"].retrieved is True

    def test_after_action_marks_followed_for_briefed_entry_in_observation(self):
        kp = FakeKnowledgePlugin(["r-001"])
        plugin = UtilizationPlugin(knowledge_plugin=kp)
        plugin.brief(FakeTask("task-01"))
        ctx = FakeRunContext()
        tr = FakeTransition("submit", {}, observation="ok, [r-001] rule satisfied")
        plugin.after_action(ctx, tr)
        assert plugin.tracker._entries["r-001"].followed is True

    def test_on_task_end_finishes_tracker(self):
        kp = FakeKnowledgePlugin(["r-001"])
        plugin = UtilizationPlugin(knowledge_plugin=kp)
        plugin.brief(FakeTask("task-01"))
        ctx = FakeRunContext()
        plugin.on_task_end(ctx, FakeEpisode())
        # Tracker should have finished (state cleared)
        assert plugin.tracker._current_task_id is None
        assert len(plugin.tracker._log) == 1

    def test_on_task_end_writes_jsonl_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            kp = FakeKnowledgePlugin(["r-001", "r-002"])
            plugin = UtilizationPlugin(system_root=tmpdir, knowledge_plugin=kp)
            plugin.brief(FakeTask("task-01"))
            ctx = FakeRunContext()
            ctx.scratch["utilization_feedback"] = 0.9
            plugin.on_task_end(ctx, FakeEpisode())
            log_path = Path(tmpdir) / "utilization_log.jsonl"
            assert log_path.exists()
            lines = [l for l in log_path.read_text().splitlines() if l.strip()]
            # Expect at least a summary line and two entry lines
            assert len(lines) >= 3
            parsed = [json.loads(l) for l in lines]
            kinds = {p.get("kind") for p in parsed}
            assert "task_summary" in kinds
            assert "entry" in kinds

    def test_on_task_end_no_system_root_does_not_raise(self):
        kp = FakeKnowledgePlugin(["r-001"])
        plugin = UtilizationPlugin(system_root=None, knowledge_plugin=kp)
        plugin.brief(FakeTask("task-01"))
        ctx = FakeRunContext()
        plugin.on_task_end(ctx, FakeEpisode())  # no file write, no error

    def test_plugin_accumulates_across_multiple_tasks(self):
        kp = FakeKnowledgePlugin(["r-001"])
        plugin = UtilizationPlugin(knowledge_plugin=kp)
        for i in range(3):
            plugin.brief(FakeTask(f"task-{i:02d}"))
            plugin.on_task_end(FakeRunContext(), FakeEpisode())
        assert len(plugin.tracker._log) == 3

    def test_after_action_logs_event_to_ctx(self):
        kp = FakeKnowledgePlugin([])
        plugin = UtilizationPlugin(knowledge_plugin=kp)
        plugin.brief(FakeTask("task-01"))
        ctx = FakeRunContext()
        tr = FakeTransition("get", {"key": "x"}, observation="nothing here")
        plugin.after_action(ctx, tr)
        assert any(e["kind"] == "after_action" for e in ctx._events)
