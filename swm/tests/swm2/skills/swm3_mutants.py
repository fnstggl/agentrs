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
    from swm2.skills import plugin
    plugin.coerce_args = lambda sig, args: dict(args)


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

if os.environ.get("SWM3_MUTANT"):                                  # loaded as a pytest plugin: apply the mutant now
    MUTANTS[os.environ["SWM3_MUTANT"]][0]()


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[3]
    names = argv or list(MUTANTS)
    survived = []
    for name in names:
        _, targets = MUTANTS[name]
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
