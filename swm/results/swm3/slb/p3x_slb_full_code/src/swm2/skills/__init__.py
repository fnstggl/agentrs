"""swm2.skills -- executable skill acquisition: discovered from traces, written by the learner LLM, admitted only on
agent-visible evidence, executed only in swm2.sandbox behind an effect broker (P2_skills_diagnosis §4).

Pipeline (stage numbers of diagnosis §4.2):

    capture (1)     capture.from_episode / from_v1_trajectory -> Trace (what the agent saw; no simulator state)
    discover (2)    discovery.discover / families / rank_units -> EffectUnit (one write + its data-flow slice)
    synthesise (3)  synthesis.synthesize(llm, call_log, unit, trace, adapter) -> candidate SkillRecord
                    (every call persisted with finish_reason; one retry with a larger budget on truncation)
    generalise (4)  generalize.anti_unify / infer_bindings / ground_args; discovery.classify_literals
    static gate (5) static_gate.static_gate -> GateReport (names, grounding, bodies, literals, composition)
    execute (6)     sandbox_exec.run_sandboxed + EffectBroker (capability templates, budget, dry run); backends:
                    nsbox (exec inside swm2.sandbox, Linux) | interp (interp.py, a tree-walking interpreter of the
                    dialect, any OS, no exec) | interp-proc (the interpreter in a confined child process)
    L1/L2 (7-8)     admission.Validator.run_case / admission.admit (request equivalence + read-back probes;
                    harness diffs only in admission.AuditLog)
    use (9, 12)     plugin.SkillsPlugin (runtime) ; routing.route / select / pre_holds
    repair (10)     repair.repair (2 rounds x 2 draws; never replaces an admitted version with an unverified one)
    compose (11)    compose.components / union_effects / revalidate_components
    maintain (13)   maintain.reground / rerun / record_use / recover

Storage: library.SkillLibrary over swm2.knowledge (one Entry(kind="skill", payload_type="skills.record/1") per
version). ``SkillLibrary.propose`` refuses any record whose provenance does not verify against the learner's LLM
call log (llmlog.LLMCallLog), a verified parent (deterministic transform), or -- for the v1 pilot's six skills --
the v1 store file and cost ledger (v1_pilot.py). Status changes only along record.TRANSITIONS.

SWM3 (additive; nothing above is weakened):

    predicates.py      a typed, serialisable predicate language over OBSERVABLE state (broker log, read probes,
                       map overlay, capabilities) with TRUE / FALSE / UNKNOWN evaluation
    skill_contract.py  the first-class contract of a record (``SkillRecord.contract``): typed parameters, pre /
                       postconditions, effects, invariants, failure modes, dependencies, interface hash; derived
                       from validation logs, the author's require / check calls and filtered proposals; an
                       admission rung (admission._contract_rung)
    enforce.py         pre / post / invariant checks and the recovery policy around one execution (plugin.invoke)
    lifecycle.py       hash-chained lifecycle events on every status transition; the DISCOVERED ... REJECTED view
    planner.py         bounded backward chaining over contracts; the ``skill_plan`` tool (flag, default off)
    mining.py          discovery by sequence mining (recurring multi-action subsequences), next to effect units
    library            status_errors (status integrity), quarantine, rollback, the revalidation queue
    admission          revalidate (interface / dependency / backend change); component: wired into bind / regress

Environment adapters implement envs.SkillEnv; ab.ABSkillEnv is AutomationBench (development tasks only: reserved
held-out names are dropped before any task is parsed); adapters.ToyShopSkillEnv is the SWMv2 toy. Learner tools:
learner_tools.SkillsKit(...).tools(). The SWMv2 slot: component.make_component (dormant until ``bind``); free
mechanics stand-ins (never evidence): fakes.py.
"""
from __future__ import annotations

from .admission import AuditLog, CaseResult, FixtureArgProposer, Validator, admit, l1_case
from .component import SkillsComponent, make_component
from .capture import Trace, TraceStep, TraceStore, from_episode, from_v1_trajectory
from .discovery import EffectUnit, classify_literals, discover, families, rank_units, recurring_sequences
from .library import ProvenanceError, SkillLibrary
from .llmlog import LLMCallLog
from .record import (ADMITTED, STATUSES, Effect, EvidenceItem, Provenance, RegressionCase, SkillRecord,
                     StatusError, route_for)
from .signature import ArgumentError, Signature, coerce_args, signature_from_source
from .static_gate import GateReport, static_gate

__all__ = ["AuditLog", "CaseResult", "FixtureArgProposer", "Validator", "admit", "l1_case", "Trace", "TraceStep",
           "TraceStore", "from_episode", "from_v1_trajectory", "EffectUnit", "classify_literals", "discover",
           "families", "rank_units", "recurring_sequences", "ProvenanceError", "SkillLibrary", "LLMCallLog",
           "ADMITTED", "STATUSES", "Effect", "EvidenceItem", "Provenance", "RegressionCase", "SkillRecord",
           "StatusError", "route_for", "ArgumentError", "Signature", "coerce_args", "signature_from_source",
           "GateReport", "static_gate", "SkillsComponent", "make_component"]
