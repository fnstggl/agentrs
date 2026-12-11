"""P3A acquisition-improvement tests (no live LLM calls, no live environment).

Covers:
  - Budget-burn L1 trigger (should_fire_budget_trigger)
  - L1 shape/count suppression on successful actions (InTaskLearner.trigger with
    suppress_success_shape=True / False)
  - Checklist prefix: selects rules/procedures, renders correctly, respects max_items
"""
from __future__ import annotations

import pytest

from swm2.learner.budget_trigger import should_fire_budget_trigger
from swm2.learner.levels import InTaskLearner
from swm2.knowledge.checklist import checklist_prefix
from swm2.knowledge.schema import Entry, Scope


# ===========================================================================
# Helpers -- minimal fakes (no LLM, no environment)
# ===========================================================================

class _Ev:
    """Fake SurpriseEvent-like object."""
    def __init__(self, score: float, target: str = "status", kind: str = "mispredicted"):
        self.kind = kind
        self.score = score
        self.id = f"S-{target}-{score}"
        self.target = target
        self.observed = "ok"
        self.predicted = "err"


class _Rep:
    """Fake WMObserveReport-like object."""
    def __init__(self, events=()):
        self.events = list(events)


def _make_entry(eid: str, kind: str, brief: str, *, status: str = "confirmed",
                n_for: int = 3, n_against: int = 0) -> Entry:
    # n_for / n_against are len(evidence_for) / len(evidence_against) -- use fake ids to control counts
    ev_for = [f"ev-{eid}-for-{i}" for i in range(n_for)]
    ev_against = [f"ev-{eid}-against-{i}" for i in range(n_against)]
    return Entry(id=eid, kind=kind, brief=brief, status=status,
                 scope=Scope(paths=["shop/orders"]),
                 evidence_for=ev_for, evidence_against=ev_against)


# ===========================================================================
# Budget-burn trigger tests
# ===========================================================================

class TestBudgetTrigger:
    """should_fire_budget_trigger returns True iff turns_used >= threshold * max_turns AND
    committed_writes == 0."""

    def test_fires_at_exactly_50_percent_no_writes(self):
        assert should_fire_budget_trigger(turns_used=10, max_turns=20, committed_writes=0)

    def test_fires_above_50_percent_no_writes(self):
        assert should_fire_budget_trigger(turns_used=15, max_turns=20, committed_writes=0)

    def test_does_not_fire_below_50_percent(self):
        assert not should_fire_budget_trigger(turns_used=9, max_turns=20, committed_writes=0)

    def test_does_not_fire_when_writes_committed(self):
        # Even at 80 % budget used, one write means no trigger.
        assert not should_fire_budget_trigger(turns_used=16, max_turns=20, committed_writes=1)

    def test_does_not_fire_when_multiple_writes_committed(self):
        assert not should_fire_budget_trigger(turns_used=20, max_turns=20, committed_writes=5)

    def test_does_not_fire_with_zero_max_turns(self):
        # Guard against division-by-zero / nonsensical inputs.
        assert not should_fire_budget_trigger(turns_used=0, max_turns=0, committed_writes=0)

    def test_custom_threshold_60_percent(self):
        assert not should_fire_budget_trigger(turns_used=11, max_turns=20, committed_writes=0,
                                              threshold=0.6)
        assert should_fire_budget_trigger(turns_used=12, max_turns=20, committed_writes=0,
                                          threshold=0.6)

    def test_all_turns_used_no_writes_fires(self):
        assert should_fire_budget_trigger(turns_used=30, max_turns=30, committed_writes=0)

    def test_zero_turns_used_no_writes_does_not_fire(self):
        assert not should_fire_budget_trigger(turns_used=0, max_turns=30, committed_writes=0)


# ===========================================================================
# L1 suppression tests
# ===========================================================================

class TestL1SuccessShapeSuppression:
    """InTaskLearner.trigger suppresses L1 when the only large surprise is on
    'shape' or 'count' targets of a *successful* action (suppress_success_shape=True).
    It does NOT suppress genuine errors or surprise on other targets."""

    def _l1(self, suppress: bool = True) -> InTaskLearner:
        l1 = InTaskLearner(llm=None, threshold_bits=3.0, suppress_success_shape=suppress)
        l1.reset_task("t")
        return l1

    # --- shape/count on success: suppress ---

    def test_shape_surprise_on_success_suppressed(self):
        l1 = self._l1(suppress=True)
        rep = _Rep([_Ev(score=5.0, target="shape")])
        result = l1.trigger("t", rep, "get_orders", "ok", is_read=False)
        assert result is None
        assert l1.gated["success_shape_count"] == 1

    def test_count_surprise_on_success_suppressed(self):
        l1 = self._l1(suppress=True)
        rep = _Rep([_Ev(score=4.0, target="count")])
        result = l1.trigger("t", rep, "post_x", "ok", is_read=False)
        assert result is None
        assert l1.gated["success_shape_count"] == 1

    def test_multiple_shape_count_surprises_suppressed(self):
        l1 = self._l1(suppress=True)
        rep = _Rep([_Ev(score=5.0, target="shape"), _Ev(score=4.5, target="count")])
        result = l1.trigger("t", rep, "get_x", "ok", is_read=False)
        assert result is None
        assert l1.gated["success_shape_count"] == 2

    # --- shape/count + other target: NOT suppressed ---

    def test_shape_plus_status_surprise_not_suppressed(self):
        """If there is also a large surprise on 'status' (or any non-shape/count target),
        the trigger should fire normally despite the shape event."""
        l1 = self._l1(suppress=True)
        rep = _Rep([_Ev(score=5.0, target="shape"), _Ev(score=4.0, target="status")])
        result = l1.trigger("t", rep, "post_x", "ok", is_read=False)
        # Both events are present; the non-shape one keeps the trigger alive.
        assert result is not None
        assert result["target"] in ("shape", "status")

    # --- errors: never suppressed by this gate ---

    def test_error_with_shape_target_not_suppressed_by_shape_gate(self):
        """An error status bypasses the success-shape gate entirely (it falls through to
        error_states_cause, repeated_error etc.)."""
        l1 = self._l1(suppress=True)
        rep = _Rep([_Ev(score=5.0, target="status")])
        result = l1.trigger("t", rep, "post_x", "err:400", is_read=False, observation="Unexpected error")
        # First occurrence of this error: should return a surprise trigger.
        assert result is not None
        assert result["why"] == "surprise"

    # --- flag off: shape surprises DO fire ---

    def test_shape_surprise_fires_when_flag_off(self):
        l1 = self._l1(suppress=False)
        rep = _Rep([_Ev(score=5.0, target="shape")])
        result = l1.trigger("t", rep, "post_x", "ok", is_read=False)
        assert result is not None
        assert result["target"] == "shape"
        assert l1.gated.get("success_shape_count", 0) == 0

    # --- existing R2.5 gates still work ---

    def test_successful_read_still_suppressed_regardless_of_flag(self):
        """The original successful-read gate is unaffected by the new flag."""
        for suppress in (True, False):
            l1 = self._l1(suppress=suppress)
            rep = _Rep([_Ev(score=5.0, target="status")])
            result = l1.trigger("t", rep, "get_x", "ok", is_read=True)
            assert result is None, f"suppress={suppress}: successful read should always be gated"

    def test_error_states_cause_still_gated(self):
        l1 = self._l1(suppress=True)
        rep = _Rep([_Ev(score=5.0, target="status")])
        obs = "Error: field 'email' is required"
        result = l1.trigger("t", rep, "post_x", "err:422", is_read=False, observation=obs)
        assert result is None
        assert l1.gated["error_states_cause"] == 1

    # --- below-threshold shape surprises do not trigger even without suppression ---

    def test_below_threshold_shape_does_not_trigger(self):
        l1 = self._l1(suppress=False)
        rep = _Rep([_Ev(score=1.0, target="shape")])  # below threshold of 3.0
        result = l1.trigger("t", rep, "post_x", "ok", is_read=False)
        assert result is None


# ===========================================================================
# Checklist prefix tests
# ===========================================================================

class TestChecklistPrefix:
    """checklist_prefix selects kind==rule/procedure entries and renders a numbered list."""

    def test_empty_entries_returns_empty_string(self):
        assert checklist_prefix([]) == ""

    def test_no_eligible_kinds_returns_empty_string(self):
        entries = [_make_entry("f1", "fact", "Some fact"), _make_entry("e1", "example", "Some example")]
        assert checklist_prefix(entries) == ""

    def test_selects_rule_kind(self):
        entries = [_make_entry("r1", "rule", "Always confirm before deleting")]
        result = checklist_prefix(entries)
        assert "Always confirm before deleting" in result
        assert "1." in result

    def test_selects_procedure_kind(self):
        entries = [_make_entry("p1", "procedure", "Check status before writing")]
        result = checklist_prefix(entries)
        assert "Check status before writing" in result
        assert "1." in result

    def test_excludes_non_rule_procedure_kinds(self):
        entries = [
            _make_entry("f1", "fact", "Some fact"),
            _make_entry("r1", "rule", "A rule"),
            _make_entry("e1", "example", "An example"),
        ]
        result = checklist_prefix(entries)
        assert "Some fact" not in result
        assert "An example" not in result
        assert "A rule" in result

    def test_max_items_respected(self):
        entries = [_make_entry(f"r{i}", "rule", f"Rule number {i}") for i in range(10)]
        result = checklist_prefix(entries, max_items=3)
        lines = [ln for ln in result.splitlines() if ln.startswith(("1.", "2.", "3.", "4.", "5."))]
        assert len(lines) == 3

    def test_default_max_items_is_5(self):
        entries = [_make_entry(f"r{i}", "rule", f"Rule {i}") for i in range(8)]
        result = checklist_prefix(entries)
        # Count numbered lines
        numbered = [ln for ln in result.splitlines() if ln[:2].rstrip(".").isdigit()]
        assert len(numbered) == 5

    def test_confirmed_before_hypothesis(self):
        """Confirmed entries should appear before unconfirmed ones."""
        entries = [
            _make_entry("r1", "rule", "Unconfirmed rule", status="hypothesis"),
            _make_entry("r2", "rule", "Confirmed rule", status="confirmed"),
        ]
        result = checklist_prefix(entries, max_items=2)
        lines = result.splitlines()
        confirmed_line = next((ln for ln in lines if "Confirmed rule" in ln), None)
        unconfirmed_line = next((ln for ln in lines if "Unconfirmed rule" in ln), None)
        assert confirmed_line is not None
        assert unconfirmed_line is not None
        assert lines.index(confirmed_line) < lines.index(unconfirmed_line)

    def test_unconfirmed_note_appears(self):
        entries = [_make_entry("r1", "rule", "A hypothesis rule", status="hypothesis")]
        result = checklist_prefix(entries)
        assert "(unconfirmed)" in result

    def test_confirmed_has_no_unconfirmed_note(self):
        entries = [_make_entry("r1", "rule", "A confirmed rule", status="confirmed")]
        result = checklist_prefix(entries)
        assert "(unconfirmed)" not in result

    def test_header_line_present(self):
        entries = [_make_entry("r1", "rule", "A rule")]
        result = checklist_prefix(entries)
        assert result.startswith("[Procedural checklist")

    def test_mixed_rule_and_procedure(self):
        entries = [
            _make_entry("r1", "rule", "A rule entry"),
            _make_entry("p1", "procedure", "A procedure entry"),
        ]
        result = checklist_prefix(entries, max_items=5)
        assert "A rule entry" in result
        assert "A procedure entry" in result

    def test_entry_id_in_output(self):
        entries = [_make_entry("my-rule-42", "rule", "Check the total")]
        result = checklist_prefix(entries)
        assert "my-rule-42" in result

    def test_net_support_ordering(self):
        """Higher net support (n_for - n_against) should rank first within same status."""
        entries = [
            _make_entry("r1", "rule", "Less supported rule", status="confirmed", n_for=1, n_against=0),
            _make_entry("r2", "rule", "More supported rule", status="confirmed", n_for=10, n_against=0),
        ]
        result = checklist_prefix(entries, max_items=2)
        lines = result.splitlines()
        more_line = next((ln for ln in lines if "More supported" in ln), None)
        less_line = next((ln for ln in lines if "Less supported" in ln), None)
        assert more_line is not None and less_line is not None
        assert lines.index(more_line) < lines.index(less_line)
