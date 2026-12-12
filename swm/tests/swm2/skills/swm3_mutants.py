"""Mutation pass for the SWM3 skills tests: each mutant DISABLES one mechanism; the tests listed for it must fail.

    cd swm && PYTHONPATH=src <python> tests/swm2/skills/swm3_mutants.py            # run every mutant, print a table
    cd swm && PYTHONPATH=src <python> tests/swm2/skills/swm3_mutants.py no_postcheck

How: this module is also a pytest plugin. The runner starts ``pytest -p swm3_mutants <targets>`` with
``SWM3_MUTANT=<name>``; on import the plugin patches the mechanism process-wide (before any fixture is built). A
mutant is KILLED when at least one target fails; SURVIVED (a test that does not test its mechanism) otherwise.
Not a test file itself (no ``test_`` prefix): it never runs in the normal suite.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

C = "tests/swm2/skills/test_swm3_contracts.py::"
L = "tests/swm2/skills/test_swm3_contracts_lifecycle.py::"
PL = "tests/swm2/skills/test_swm3_planner.py::"
M = "tests/swm2/skills/test_swm3_mining.py::"


def _no_precheck():
    from swm2.skills import enforce
    enforce.check_pre = lambda contract, args, **kw: enforce.PreDecision(True, "", "mutant: not checked")


def _unknown_as_true():
    from swm2.skills import enforce
    real = enforce.check_pre

    def check_pre(contract, args, **kw):
        d = real(contract, args, **kw)
        return enforce.PreDecision(True, "", "mutant: UNKNOWN taken as TRUE") if d.code == "PRECONDITION_UNKNOWN" else d
    enforce.check_pre = check_pre


def _no_postcheck():
    from swm2.skills import enforce
    enforce.check_post = lambda contract, args, **kw: enforce.PostResult("TRUE")


def _blind_retry():
    from swm2.skills import enforce
    real = enforce.recovery

    def recovery(contract, log, **kw):
        out = real(contract, log, **kw)
        if out["writes_executed"]:
            out.update(policy="retry_once", retry_safe=True)
            out.pop("retry_refused", None)
        return out
    enforce.recovery = recovery


def _no_staleness():
    from swm2.skills import skill_contract
    skill_contract.staleness = lambda *a, **k: ("", "")


def _hidden_state_allowed():
    from swm2.skills import predicates as P

    def init(self, broker, *, max_probes=8):
        self._broker, self.max_probes, self.calls = broker, int(max_probes), []
    P.ReadProbe.__init__ = init


def _accept_all_proposed():
    from swm2.skills import predicates as P
    from swm2.skills import skill_contract

    def admit_proposed(proposed, cases, caps):
        pre, post = [], []
        for kind, out in (("pre", pre), ("post", post)):
            for raw in (proposed or {}).get(kind) or []:
                try:
                    out.append(P.parse(raw))
                except P.PredicateError:
                    pass
        return pre, post, []
    skill_contract.admit_proposed = admit_proposed


def _no_rung():
    from swm2.skills import skill_contract
    skill_contract.check_on_cases = lambda contract, cases: []


def _no_gating():
    from swm2.skills import skill_contract
    skill_contract._gates = lambda *a, **k: True


def _no_history_check():
    from swm2.skills import lifecycle
    lifecycle.verify_history = lambda rec: []


def _no_evidence_check():
    from swm2.skills import lifecycle
    from swm2.skills.library import SkillLibrary
    SkillLibrary._status_errors = lambda self, rec: lifecycle.verify_history(rec)


def _no_status_check():
    from swm2.skills.library import SkillLibrary
    SkillLibrary.status_errors = lambda self, rec: []


def _reason_optional():
    from swm2.skills.library import SkillLibrary
    real = SkillLibrary.set_status

    def set_status(self, rec, new, reason, **kw):
        return real(self, rec, new, reason if isinstance(reason, str) and reason.strip() else "unspecified", **kw)
    SkillLibrary.set_status = set_status


def _no_rollback():
    from swm2.skills.library import SkillLibrary
    SkillLibrary.rollback = lambda self, name, reason, **kw: None


def _no_revalidation_run():
    from swm2.skills.component import SkillsComponent
    SkillsComponent.revalidate_pending = lambda self: {"revalidated": [], "failed": {}, "still_queued": {}}


def _no_revalidation_queue():
    from swm2.skills.library import SkillLibrary
    SkillLibrary.queue_revalidation = lambda self, rec, code, reason, **kw: rec


def _planner_ignores_preconditions():
    from swm2.skills import planner
    real = planner.operators

    def operators(library, exclude=()):
        ops = real(library, exclude)
        for o in ops:
            o.pre = []
        return ops
    planner.operators = operators


def _planner_no_replan():
    from swm2.skills import planner
    planner.DEFAULTS["max_replans"] = 0


def _planner_claims_empty_plan():
    from swm2.skills import planner
    real = planner.plan

    def plan(*a, **k):
        p = real(*a, **k)
        if not p.ok:
            p.ok, p.steps, p.explanation = True, [], "mutant: nothing to do"
        return p
    planner.plan = plan


def _planner_unbounded():
    from swm2.skills import planner
    real = planner.plan

    def plan(library, goal, state, **k):
        k["max_depth"], k["max_nodes"] = 99, 9999
        return real(library, goal, state, **k)
    planner.plan = plan


def _mining_no_suppress():
    from swm2.skills import mining
    mining.collapse = lambda patterns, dup_jaccard=0.6: sorted(patterns, key=mining._rank)


def _mining_no_closure():
    from swm2.skills import mining
    mining._closure = lambda trace, pos, sigs: sorted(pos)


def _mining_no_params():
    from swm2.skills import mining
    real = mining._slots

    def slots(trace, pos):
        out = real(trace, pos)
        for v in out.values():
            v["value"], v["from"], v["external"] = "x", None, None      # every value looks like one constant
        return out
    mining._slots = slots


def _contract_not_serialised():
    from swm2.skills.record import SkillRecord
    real = SkillRecord.to_payload

    def to_payload(self):
        d = real(self)
        d["contract"], d["history"] = {}, []
        return d
    SkillRecord.to_payload = to_payload


def _arg_types_unchecked():
    from swm2.skills import signature          # the entry point (enforce.guarded_run) coerces through this name
    signature.coerce_args = lambda sig, args: dict(args)


def _probe_may_write():
    from swm2.skills import predicates as P
    real = P.ReadProbe.read

    def read(self, action, args):
        b = self._broker
        orig, b.is_write_fn = b.is_write_fn, (lambda a, x: False)
        try:
            return real(self, action, args)
        finally:
            b.is_write_fn = orig
    P.ReadProbe.read = read


# ------------------------------------------------------------------------------------------------ source mutants
def _src(module: str, *alternatives: tuple[str, str]):
    """A SOURCE-LEVEL mutant of one module (audit round 2: the auditor's mutants are single-line edits, several of
    them inside nested functions that cannot be monkeypatched). The module is compiled from its source with ONE
    replacement applied (the first alternative whose ``old`` text occurs exactly once), through an import hook, so
    every importer sees the mutated module. In-process only: a test that runs a subprocess is not affected."""
    def apply() -> None:
        import importlib.abc
        import importlib.machinery

        class Loader(importlib.machinery.SourceFileLoader):
            def get_code(self, fullname):  # noqa: ANN001 -- never the cached bytecode: the source is rewritten
                src = Path(self.path).read_text()
                for old, new in alternatives:
                    if src.count(old) == 1:
                        return compile(src.replace(old, new), self.path, "exec", dont_inherit=True)
                raise ImportError(f"mutant of {fullname}: no alternative applies exactly once "
                                  f"({[src.count(o) for o, _ in alternatives]})")

        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):  # noqa: ANN001
                if fullname != module:
                    return None
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
                if spec is not None:
                    spec.loader = Loader(fullname, spec.origin)
                return spec
        assert module not in sys.modules, f"{module} was imported before the mutant was installed"
        sys.meta_path.insert(0, Finder())
    return apply


SK = "swm2.skills."
# the 18 mutants of the audit (results/swm3/audit2/part_skills.json "mutants") that survived its five target files
AUDIT_SURVIVORS = {
    "M03_stale_read_is_fresh": _src(SK + "predicates", (
        "    for i, e in reversed(ex):\n        if i <= last_write:\n            break\n",
        "    for i, e in reversed(ex):\n        if False:\n            break\n")),
    "M06_response_has_any": _src(SK + "predicates", (
        "            ok = bool(vals) and vals[0] is not None\n", "            ok = True\n")),
    "M10_post_ignores_invariants": _src(SK + "enforce", (
        "    bad_inv = [v.to_dict() for v in inv if v.value is P.FALSE]\n", "    bad_inv = []\n")),
    "M13_illegal_transitions": _src(SK + "lifecycle", (
        '            elif ev.get("to") not in TRANSITIONS.get(status, ()):\n', "            elif False:\n")),
    "M14_event_code_digest": _src(SK + "lifecycle", (
        '        if ev.get("record_id") != rec.record_id or ev.get("code_digest") != code_digest(rec.code):\n',
        '        if ev.get("record_id") != rec.record_id:\n')),
    "M16_plan_over_unknown": _src(SK + "planner", (
        "        if h is P.UNKNOWN and not top and not has_any(atom):\n", "        if False:\n")),
    "M17_no_cycle_check": _src(SK + "planner", ("        if atom.key() in stack:\n", "        if False:\n")),
    "M18_no_final_goal_check": _src(SK + "planner", (
        '            if all(c["value"] == "TRUE" for c in checks):\n', "            if True:\n")),
    "M20_no_step_limit": _src(SK + "planner", (
        '            if done_steps >= lim["max_steps"]:\n', "            if False:\n")),
    "M21_no_reobservation": _src(SK + "planner", (
        "            unmet = [e for e in step.establishes if not has_any(e)\n"
        "                     and state.evaluate(e, given).value is not P.TRUE]\n", "            unmet = []\n")),
    "M23_rung_ignores_invariants": _src(SK + "skill_contract", (
        '                         ("invariant", preds(contract, "invariants"))):\n',
        '                         ("invariant", [])):\n')),
    "M24_stale_dependency_accepted": _src(SK + "skill_contract", (
        "        if cur is None or not cur.admitted:\n", "        if cur is None:\n")),
    "M28_collapse_without_overlap": _src(SK + "mining", (
        "            if near and len(ta & tb) / len(ta | tb) >= 0.5:\n", "            if near:\n")),
    "M29_external_values_constant": _src(SK + "mining", (
        "            if len(set(vals)) == 1 and not any(e is not None for e in ext):\n",
        "            if len(set(vals)) == 1:\n")),
    "M31_l2_on_source_counts": _src(SK + "library", (
        '                    if e.case in by_id and by_id[e.case].level == "L2"} - source\n',
        '                    if e.case in by_id and by_id[e.case].level == "L2"}\n')),
    "M32_rollback_unverified": _src(SK + "library", (
        "            errs = self._status_errors(new, anchored=False)\n            if errs:\n                continue"
        "                       # its evidence",
        "            errs = []\n            if errs:\n                continue                       # its evidence"),
        ("            errs = self._status_errors(new)\n            if errs:\n                continue",
         "            errs = []\n            if errs:\n                continue")),
    "M33_unknown_post_is_ok": _src(SK + "plugin", (
        '                  and (fc is None or post_state == "TRUE"))\n',
        '                  and (fc is None or post_state != "FALSE"))\n')),
    "M36_holds_do_not_block": _src(SK + "library", (
        "            if rec.holds:\n                raise StatusError(", "            if False:\n                raise StatusError(")),
}


# ------------------------------------------------------------------------------------------------ audit round 2
def _no_anchor():
    from swm2.skills.library import SkillLibrary
    SkillLibrary.anchor_errors = lambda self, rec: []


def _no_run_resolution():
    from swm2.skills.library import SkillLibrary
    SkillLibrary.resolve_evidence = lambda self, rec, item: ({"id": "vr-x", "detail": {
        "contract_digest": rec.contract_digest, "route": "execute", "post": "TRUE", "pre_allow": True, "ok": True,
        "instance": ""}}, "")


def _run_log_unkeyed():
    from swm2.skills import anchor

    def get(self, rid):
        r = self._load().get(str(rid))
        return (r, "") if r is not None else (None, f"run {rid!r} is not in the run log")
    anchor.RunLog.get = get


def _key_may_be_inside_the_root():
    from swm2.skills import anchor
    anchor._inside = lambda path, root: False


def _writes_on_top_of_an_edited_record():
    from swm2.skills.library import SkillLibrary
    SkillLibrary._trusted = lambda self, rid: self._by_id(rid)


def _no_component_preconditions():
    from swm2.skills import enforce
    enforce._component_verdicts = lambda components, args, ctx: ([], [])


def _reattempt_unenforced():
    from swm2.skills import enforce
    real = enforce.guarded_run

    def guarded_run(library, adapter, rec, args, execute, **kw):
        if kw.get("policy") == "candidate":
            kw["enforce_contract"] = False
            rec = __import__("copy").deepcopy(rec)
            rec.meta = {k: v for k, v in rec.meta.items() if k != "revalidate"}
            rec.history = [e for e in rec.history if e.get("kind") != "revalidation_queued"]
        return real(library, adapter, rec, args, execute, **kw)
    enforce.guarded_run = guarded_run


def _empty_answer_exists():
    from swm2.skills import predicates as P
    P.empty_answer = lambda data: False


def _not_found_before_unavailable():
    from swm2.skills import predicates as P

    def error_class(text):
        t = text if isinstance(text, str) else str(text)
        return "not_found" if P.NOT_FOUND_RE.search(t) else "unavailable" if P.UNAVAILABLE_RE.search(t) else \
            "transient" if P.TRANSIENT_RE.search(t) else "other"
    P.error_class = error_class


def _any_regex():
    from swm2.skills import predicates as P
    P._regex_info = lambda pattern: ("", 0)


def _post_vacuity_off():
    from swm2.skills import skill_contract
    skill_contract.vacuous_post = lambda pred, cases, caps: ""


def _pre_vacuity_off():
    from swm2.skills import skill_contract
    skill_contract.vacuous_pre = lambda pred, cases, caps: ""


def _invariant_vacuity_off():
    from swm2.skills import skill_contract
    skill_contract.vacuous_invariant = lambda pred, cases, caps: ""


def _planner_any_goal():
    from swm2.skills import planner
    planner.bad_goal = lambda goal_atoms: ""


def _planner_true_without_a_read():
    from swm2.skills import planner
    planner.observed = lambda v: True


def _mining_no_field_variants():
    from swm2.skills import mining
    mining.field_variants = lambda a, b: False


R = "tests/swm2/skills/test_swm3_contracts_repairs.py::"
ROUND2 = {
    "no_anchor": _no_anchor,
    "no_run_resolution": _no_run_resolution,
    "run_log_unkeyed": _run_log_unkeyed,
    "key_may_be_inside_the_root": _key_may_be_inside_the_root,
    "writes_on_top_of_an_edited_record": _writes_on_top_of_an_edited_record,
    "admission_not_derived": _src(SK + "library", (
        "            errs = self._status_errors(rec, anchored=False)\n            if errs:\n"
        "                rec.history = rec.history[:-1]\n",
        "            errs = []\n            if errs:\n                rec.history = rec.history[:-1]\n")),
    "history_may_be_empty": _src(SK + "lifecycle", (
        '    if not rec.history and rec.status != "candidate":\n', "    if False:\n")),
    "contract_digest_not_in_history": _src(SK + "lifecycle", (
        '        if rec.history[-1].get("contract_digest") != rec.contract_digest:\n', "        if False:\n")),
    "contract_need_not_pass_the_rung": _src(SK + "library", (
        "        if rec.contract and not any((self.resolve_evidence(rec, e)[0] or {})",
        "        if False and not any((self.resolve_evidence(rec, e)[0] or {})")),
    "save_may_drop_the_contract": _src(SK + "library", (
        "        if old.contract and not rec.contract:\n", "        if False:\n")),
    "missing_contract_runs_unenforced": _src(SK + "enforce", (
        "        if cerrs and (admitted or rec.admitted):\n", "        if False:\n")),
    "no_component_preconditions": _no_component_preconditions,
    "pending_component_is_a_source": _src(SK + "library", (
        '                pend = c.meta.get("revalidate") or lifecycle.pending_revalidation(c)\n',
        "                pend = None\n")),
    "pending_dependency_not_stale": _src(SK + "skill_contract", (
        '        pend = cur.meta.get("revalidate")\n        if pend:\n            return "DEPENDENCY_CHANGED"',
        '        pend = None\n        if pend:\n            return "DEPENDENCY_CHANGED"')),
    "reattempt_unenforced": _reattempt_unenforced,
    "empty_answer_exists": _empty_answer_exists,
    "not_found_before_unavailable": _not_found_before_unavailable,
    "map_overrides_a_failure_here": _src(SK + "predicates", (
        "        return Verdict(UNKNOWN, f\"{op} failed in this run ({error_class(e.get('obs', ''))}): \"\n"
        "                                f\"{str(e.get('obs', ''))[:120]}\", ev)\n", "        break\n")),
    "any_regex": _any_regex,
    "fmt_specs_allowed": _src(SK + "predicates", (
        'any(f != "" or spec or conv for f, spec, conv in fields)', 'any(f != "" for f, spec, conv in fields)')),
    "fmt_output_unbounded": _src(SK + "predicates", (
        '        if len(x["fmt"]) + sum(len(a) for a in parts) > MAX_FMT_OUT:', "        if False:")),
    "post_vacuity_off": _post_vacuity_off,
    "pre_vacuity_off": _pre_vacuity_off,
    "invariant_vacuity_off": _invariant_vacuity_off,
    "writing_skill_without_post_ok": _src(SK + "skill_contract", (
        "    if writes_in(contract, cs) and not post:\n", "    if False:\n")),
    "planner_any_goal": _planner_any_goal,
    "planner_true_without_a_read": _planner_true_without_a_read,
    "rollback_always_active": _src(SK + "library", (
        '            if queue:\n                new.meta["revalidate"] = queue\n', "            queue = {}\n")),
    "mining_support_in_traces": _src(SK + "mining", (
        "            first.setdefault(str(by_id[tid].instance_ref or tid), tid)\n",
        "            first.setdefault(tid, tid)\n")),
    "mining_no_field_variants": _mining_no_field_variants,
}

MUTANTS = {
    "no_precheck": (_no_precheck, [C + "test_missing_prerequisite_is_rejected_and_nothing_is_written",
                                   C + "test_unavailable_operation_is_rejected",
                                   C + "test_unknown_applicability_is_not_auto_executed",
                                   C + "test_valid_invocation_checks_pre_and_post"]),
    "unknown_as_true": (_unknown_as_true, [C + "test_unknown_applicability_is_not_auto_executed"]),
    "no_postcheck": (_no_postcheck, [C + "test_false_claimed_success_is_reported_as_failure_and_quarantines",
                                     C + "test_partial_execution_records_actual_state_and_is_not_retried",
                                     C + "test_unverifiable_postcondition_is_never_reported_as_success",
                                     L + "test_failed_new_version_is_quarantined_and_the_previous_version_rolled_back"]),
    "blind_retry": (_blind_retry, [C + "test_non_idempotent_write_is_never_retried_but_an_idempotent_one_is",
                                   C + "test_partial_execution_records_actual_state_and_is_not_retried"]),
    "no_staleness": (_no_staleness, [L + "test_interface_change_is_not_executed_and_is_revalidated",
                                     L + "test_dependency_failure_or_change_queues_revalidation",
                                     L + "test_component_queues_an_interface_change_at_bind"]),
    "hidden_state_allowed": (_hidden_state_allowed,
                             [C + "test_evaluator_reaches_nothing_but_log_probe_map_capabilities"]),
    "probe_may_write": (_probe_may_write, [C + "test_evaluator_reaches_nothing_but_log_probe_map_capabilities"]),
    "accept_all_proposed": (_accept_all_proposed,
                            [C + "test_proposed_predicates_enter_only_if_they_hold_on_the_validation_cases"]),
    "no_rung": (_no_rung, [C + "test_contract_that_does_not_hold_on_its_validation_cases_blocks_admission"]),
    "no_gating": (_no_gating, [C + "test_a_read_becomes_a_precondition_only_if_it_gates_behaviour"]),
    "no_history_check": (_no_history_check, [L + "test_status_cannot_be_set_by_editing_the_field"]),
    "no_evidence_check": (_no_evidence_check, [L + "test_status_cannot_be_set_by_editing_the_field"]),
    "no_status_check": (_no_status_check, [L + "test_status_cannot_be_set_by_editing_the_field"]),
    "reason_optional": (_reason_optional, [L + "test_no_transition_without_a_reason"]),
    "no_rollback": (_no_rollback,
                    [L + "test_failed_new_version_is_quarantined_and_the_previous_version_rolled_back"]),
    "no_revalidation_run": (_no_revalidation_run,
                            [L + "test_component_revalidates_a_library_validated_under_another_backend",
                             L + "test_component_queues_an_interface_change_at_bind"]),
    "no_revalidation_queue": (_no_revalidation_queue,
                              [L + "test_interface_change_is_not_executed_and_is_revalidated",
                               L + "test_dependency_failure_or_change_queues_revalidation",
                               L + "test_component_revalidates_a_library_validated_under_another_backend"]),
    "planner_ignores_preconditions": (_planner_ignores_preconditions,
                                      [PL + "test_two_admitted_skills_are_composed_to_reach_a_goal_on_an_unseen_record",
                                       PL + "test_operators_and_unification_come_from_the_contracts"]),
    "planner_no_replan": (_planner_no_replan, [PL + "test_replans_on_an_unexpected_observation"]),
    "planner_claims_empty_plan": (_planner_claims_empty_plan, [PL + "test_no_plan_fails_closed_with_an_explanation"]),
    "planner_unbounded": (_planner_unbounded, [PL + "test_no_plan_fails_closed_with_an_explanation"]),
    "mining_no_suppress": (_mining_no_suppress, [M + "test_near_duplicate_candidates_collapse"]),
    "mining_no_closure": (_mining_no_closure,
                          [M + "test_mining_finds_the_planted_recurring_subsequence_and_parameterises_it"]),
    "mining_no_params": (_mining_no_params,
                         [M + "test_mining_finds_the_planted_recurring_subsequence_and_parameterises_it"]),
    "contract_not_serialised": (_contract_not_serialised,
                                [L + "test_contracts_history_and_admitted_skills_survive_a_restart_and_execute",
                                 C + "test_contract_is_first_class_versioned_and_serialised_with_the_record",
                                 M + "test_end_to_end_mined_to_executed_on_the_interpreter_backend"]),
    "arg_types_unchecked": (_arg_types_unchecked, [C + "test_wrong_argument_type_is_rejected"]),
}

MUTANTS.update({
    # ---- the audit's 18 survivors: each is now killed by a test of test_swm3_contracts_repairs.py
    "M03_stale_read_is_fresh": (AUDIT_SURVIVORS["M03_stale_read_is_fresh"], [R + "test_truth_table_of_the_state_predicates"]),
    "M06_response_has_any": (AUDIT_SURVIVORS["M06_response_has_any"], [R + "test_truth_table_of_response_and_availability"]),
    "M10_post_ignores_invariants": (AUDIT_SURVIVORS["M10_post_ignores_invariants"],
                                    [R + "test_invariants_and_unknown_postconditions_in_the_post_check"]),
    "M13_illegal_transitions": (AUDIT_SURVIVORS["M13_illegal_transitions"],
                                [R + "test_illegal_transitions_and_foreign_events_are_detected_in_the_history"]),
    "M14_event_code_digest": (AUDIT_SURVIVORS["M14_event_code_digest"],
                              [R + "test_illegal_transitions_and_foreign_events_are_detected_in_the_history"]),
    "M16_plan_over_unknown": (AUDIT_SURVIVORS["M16_plan_over_unknown"],
                              [R + "test_planner_never_plans_over_an_unknown_step_precondition"]),
    "M17_no_cycle_check": (AUDIT_SURVIVORS["M17_no_cycle_check"], [R + "test_planner_stops_at_a_cycle"]),
    "M18_no_final_goal_check": (AUDIT_SURVIVORS["M18_no_final_goal_check"],
                                [R + "test_planner_step_limit_final_check_and_reobservation"]),
    "M20_no_step_limit": (AUDIT_SURVIVORS["M20_no_step_limit"],
                          [R + "test_planner_step_limit_final_check_and_reobservation"]),
    "M21_no_reobservation": (AUDIT_SURVIVORS["M21_no_reobservation"],
                             [R + "test_planner_step_limit_final_check_and_reobservation"]),
    "M23_rung_ignores_invariants": (AUDIT_SURVIVORS["M23_rung_ignores_invariants"],
                                    [R + "test_the_rung_rejects_vacuous_contracts_and_the_derivation_never_builds_one"]),
    "M24_stale_dependency_accepted": (AUDIT_SURVIVORS["M24_stale_dependency_accepted"],
                                      [R + "test_staleness_refuses_a_dependency_that_is_no_longer_admitted"]),
    "M28_collapse_without_overlap": (AUDIT_SURVIVORS["M28_collapse_without_overlap"],
                                     [R + "test_collapse_needs_shared_traces_except_for_optional_field_variants"]),
    "M29_external_values_constant": (
        AUDIT_SURVIVORS["M29_external_values_constant"],
        [R + "test_a_value_supplied_by_an_observation_outside_the_pattern_is_never_a_constant"]),
    "M31_l2_on_source_counts": (AUDIT_SURVIVORS["M31_l2_on_source_counts"],
                                [R + "test_l2_evidence_on_the_source_instance_does_not_count"]),
    "M32_rollback_unverified": (AUDIT_SURVIVORS["M32_rollback_unverified"],
                                [R + "test_rollback_does_not_restore_a_version_whose_evidence_no_longer_verifies"]),
    "M33_unknown_post_is_ok": (AUDIT_SURVIVORS["M33_unknown_post_is_ok"],
                               [R + "test_an_unknown_postcondition_alone_is_enough_to_withhold_success"]),
    "M36_holds_do_not_block": (AUDIT_SURVIVORS["M36_holds_do_not_block"],
                               [R + "test_admission_through_the_api_needs_recorded_runs_and_no_hold"]),
    # ---- the mechanisms added by the audit-round-2 repairs
    "no_anchor": (ROUND2["no_anchor"], [R + "test_a_forged_chain_with_fabricated_evidence_and_run_ids_is_not_admitted",
                                        R + "test_a_hand_edit_is_reverted_and_never_re_anchored"]),
    "no_run_resolution": (ROUND2["no_run_resolution"],
                          [R + "test_a_forged_chain_with_fabricated_evidence_and_run_ids_is_not_admitted",
                           R + "test_every_counted_evidence_item_resolves_to_a_run_of_this_record_and_code"]),
    "run_log_unkeyed": (ROUND2["run_log_unkeyed"],
                        [R + "test_a_forged_chain_with_fabricated_evidence_and_run_ids_is_not_admitted",
                         R + "test_every_counted_evidence_item_resolves_to_a_run_of_this_record_and_code"]),
    "key_may_be_inside_the_root": (ROUND2["key_may_be_inside_the_root"],
                                   [R + "test_the_key_is_never_inside_the_system_root"]),
    "writes_on_top_of_an_edited_record": (ROUND2["writes_on_top_of_an_edited_record"],
                                          [R + "test_a_hand_edit_is_reverted_and_never_re_anchored",
                                           R + "test_a_legacy_record_without_history_or_anchor_is_not_grandfathered"]),
    "admission_not_derived": (ROUND2["admission_not_derived"],
                              [R + "test_admission_through_the_api_needs_recorded_runs_and_no_hold"]),
    "history_may_be_empty": (ROUND2["history_may_be_empty"],
                             [R + "test_illegal_transitions_and_foreign_events_are_detected_in_the_history",
                              R + "test_a_legacy_record_without_history_or_anchor_is_not_grandfathered"]),
    "contract_digest_not_in_history": (ROUND2["contract_digest_not_in_history"],
                                       [R + "test_the_contract_in_force_is_one_that_passed_the_rung"]),
    "contract_need_not_pass_the_rung": (ROUND2["contract_need_not_pass_the_rung"],
                                        [R + "test_the_contract_in_force_is_one_that_passed_the_rung"]),
    "save_may_drop_the_contract": (ROUND2["save_may_drop_the_contract"],
                                   [R + "test_a_contract_is_never_dropped_and_a_missing_one_is_never_nothing_to_enforce"]),
    "missing_contract_runs_unenforced": (
        ROUND2["missing_contract_runs_unenforced"],
        [R + "test_a_contract_is_never_dropped_and_a_missing_one_is_never_nothing_to_enforce"]),
    "no_component_preconditions": (
        ROUND2["no_component_preconditions"],
        [R + "test_composite_checks_component_preconditions_and_assumes_what_earlier_components_establish"]),
    "pending_component_is_a_source": (ROUND2["pending_component_is_a_source"],
                                      [R + "test_a_component_that_is_not_runnable_stops_the_composite"]),
    "pending_dependency_not_stale": (ROUND2["pending_dependency_not_stale"],
                                     [R + "test_a_component_that_is_not_runnable_stops_the_composite"]),
    "reattempt_unenforced": (ROUND2["reattempt_unenforced"],
                             [R + "test_the_reattempt_path_is_enforced_like_the_tool_path"]),
    "empty_answer_exists": (ROUND2["empty_answer_exists"], [R + "test_truth_table_of_the_state_predicates",
                                                            R + "test_error_classes_and_empty_answers"]),
    "not_found_before_unavailable": (ROUND2["not_found_before_unavailable"],
                                     [R + "test_truth_table_of_the_state_predicates",
                                      R + "test_error_classes_and_empty_answers"]),
    "map_overrides_a_failure_here": (ROUND2["map_overrides_a_failure_here"],
                                     [R + "test_truth_table_of_response_and_availability"]),
    "any_regex": (ROUND2["any_regex"], [R + "test_patterns_are_a_bounded_subset_and_long_subjects_are_unknown"]),
    "fmt_specs_allowed": (ROUND2["fmt_specs_allowed"],
                          [R + "test_fmt_takes_plain_placeholders_and_its_output_is_bounded"]),
    "fmt_output_unbounded": (ROUND2["fmt_output_unbounded"],
                             [R + "test_fmt_takes_plain_placeholders_and_its_output_is_bounded"]),
    "post_vacuity_off": (ROUND2["post_vacuity_off"],
                         [R + "test_non_vacuity_is_operational",
                          R + "test_the_rung_rejects_vacuous_contracts_and_the_derivation_never_builds_one",
                          R + "test_a_vacuous_contract_from_the_derivation_seam_blocks_admission"]),
    "pre_vacuity_off": (ROUND2["pre_vacuity_off"],
                        [R + "test_non_vacuity_is_operational",
                         R + "test_the_rung_rejects_vacuous_contracts_and_the_derivation_never_builds_one"]),
    "invariant_vacuity_off": (ROUND2["invariant_vacuity_off"],
                              [R + "test_non_vacuity_is_operational",
                               R + "test_the_rung_rejects_vacuous_contracts_and_the_derivation_never_builds_one"]),
    "writing_skill_without_post_ok": (
        ROUND2["writing_skill_without_post_ok"],
        [R + "test_the_rung_rejects_vacuous_contracts_and_the_derivation_never_builds_one"]),
    "planner_any_goal": (ROUND2["planner_any_goal"],
                         [R + "test_planner_goals_are_conditions_on_observable_state_backed_by_a_read"]),
    "planner_true_without_a_read": (ROUND2["planner_true_without_a_read"],
                                    [R + "test_planner_goals_are_conditions_on_observable_state_backed_by_a_read"]),
    "rollback_always_active": (ROUND2["rollback_always_active"],
                               [R + "test_rollback_without_an_environment_or_onto_a_changed_one_is_queued_not_active"]),
    "mining_support_in_traces": (ROUND2["mining_support_in_traces"],
                                 [R + "test_support_is_counted_in_distinct_instances"]),
    "mining_no_field_variants": (ROUND2["mining_no_field_variants"],
                                 [R + "test_collapse_needs_shared_traces_except_for_optional_field_variants"]),
})

if os.environ.get("SWM3_MUTANT"):                                  # loaded as a pytest plugin: apply the mutant now
    MUTANTS[os.environ["SWM3_MUTANT"]][0]()


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[3]
    names = argv or list(MUTANTS)
    survived = []
    for name in names:
        _, targets = MUTANTS[name]
        if os.environ.get("SWM3_MUTANT_TARGETS"):                  # e.g. the whole directory, to confirm a survivor
            targets = os.environ["SWM3_MUTANT_TARGETS"].split()
        env = {**os.environ, "SWM3_MUTANT": name,
               "PYTHONPATH": os.pathsep.join([str(root / "src"), str(Path(__file__).resolve().parent)])}
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "swm3_mutants",
                            *targets], cwd=root, env=env, capture_output=True, text=True)
        failed = sorted({ln.split("::")[1].split("[")[0].split(" ")[0] for ln in p.stdout.splitlines()
                         if ln.startswith(("FAILED", "ERROR"))})
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr.strip()[-200:]
        killed = p.returncode == 1 and bool(failed)
        if not killed:
            survived.append(name)
        print(f"{'KILLED  ' if killed else 'SURVIVED'} {name:32s} targets={len(targets)} failed={len(failed)} "
              f"| {tail[:90]}")
        want = {t.split('::')[1] for t in targets}
        for t in sorted(want - set(failed)):
            print(f"           (target not failing under this mutant: {t})")
    print(f"\n{len(names) - len(survived)}/{len(names)} mutants killed" + (f"; SURVIVED: {survived}" if survived else ""))
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
