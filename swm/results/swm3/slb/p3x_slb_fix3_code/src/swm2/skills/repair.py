"""Stage 10, repair (diagnosis §4.2 stage 10).

On a failed level the failing cases go back to the LLM with agent-visible evidence only: the case arguments, the
broker log (action keys, refusals), the run error, the request-equivalence diffs and the read-back results. At most
``rounds`` (2) x ``draws`` (2) calls; each draw that verifies ends the loop, else the best failure of the round is fed
to the next round (CUAWright ``_refine``: draws x rounds, "fix the GENERAL logic, do NOT hardcode answers"; MIT, see
NOTICE).

Every draw is a NEW version (``library.next_version``) with ``llm`` provenance pointing at its repair call and at
the parent version; evidence starts empty (a version bump resets evidence, SkillWeaver; MIT). The new version goes
through the same ladder; it replaces the parent only once it is admitted at least at the parent's level
(``SkillLibrary.set_status``), so an admitted version is never replaced by an unverified one. The repairs counter
is carried forward; the third repair of a skill retires it (hermit agenda.md:45-50; Apache-2.0).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Iterable

from .admission import CaseResult, LadderResult, Validator, admit
from .capture import Trace
from .llmlog import LLMCallLog, origin_of
from .record import MAX_REPAIRS, LEVEL_RANK, Provenance, RegressionCase, SkillRecord
from .synthesis import call_logged, dialect_contract

PURPOSE = "skill_repair"


def _failure_text(results: Iterable[CaseResult]) -> str:
    out = []
    for r in results:
        if r.verdict == "pass":
            continue
        out.append(json.dumps({"case": r.case_id, "instance": r.instance_ref, "verdict": r.verdict,
                               "reasons": r.reasons[:6], "error": r.error[:400], "actions": r.actions[:30],
                               "request_equivalence": r.equivalence, "readbacks": r.readbacks[:5]},
                              ensure_ascii=False, default=str)[:4000])
    return "\n".join(out)


def repair_prompt(rec: SkillRecord, failures: str, gate_problems: list[str], cases: list[RegressionCase],
                  adapter: Any = None) -> list[dict]:
    case_txt = "\n".join(f"- {c.case_id} on {c.instance_ref}: args {json.dumps(c.args, ensure_ascii=False)[:600]}"
                         for c in cases[:4])
    user = f"""{dialect_contract(adapter)}

This skill failed validation. Fix the GENERAL logic; do NOT hardcode answers, ids or values from the failing cases
(they are checked on other instances too). Keep the name and keep the parameters unless a parameter is the problem.

SKILL {rec.name} v{rec.version}:
{rec.doc}
```python
{rec.code}
```
Static-gate problems: {gate_problems or 'none'}
Regression cases:
{case_txt}
Failures (agent-visible evidence: requests, refusals, errors, request diffs, read-backs):
{failures or 'none recorded'}

Answer with one JSON object: {{"name": "{rec.name}", "doc": "...", "code": "def {rec.name}(...): ...",
"diagnosis": "one sentence: what was wrong"}}"""
    return [{"role": "system", "content": "You repair reusable procedures (skills) for a tool-using agent. "
                                          "Answer with ONE JSON object and nothing else."},
            {"role": "user", "content": user}]


@dataclasses.dataclass
class RepairResult:
    name: str
    parent: str
    attempts: list[dict[str, Any]]
    fixed: SkillRecord | None
    retired: bool
    cost_usd: float


def repair(llm: Any, log: LLMCallLog, library: Any, rec: SkillRecord, failing: list[CaseResult],
           validator: Validator, *, learner_run: str, traces: Iterable[Trace] = (), mode: str = "swm2",
           l2_cases: Iterable[RegressionCase] = (), rounds: int = 2, draws: int = 2, budget: int = 12000,
           retry_budget: int = 24000, extra_failures: str = "", reuse: bool = False) -> RepairResult:
    """``extra_failures``: validator messages that are not case results (holds, ladder reasons), appended to the
    failure text of the first round. ``reuse``: see ``synthesis.call_logged`` (the automatic acquisition job)."""
    traces = list(traces)
    l2_cases = list(l2_cases)
    attempts: list[dict[str, Any]] = []
    cost = 0.0
    failures = "\n".join(x for x in (_failure_text(failing), extra_failures.strip()) if x)
    gate_problems = list(rec.gate.get("rejections") or []) + list(rec.gate.get("holds") or [])
    target = max(LEVEL_RANK.get(rec.level, 0), 1)
    current = rec
    repairs = rec.repairs + 1
    if repairs >= MAX_REPAIRS:
        stored = library.get(rec.name, rec.version)
        if stored is not None and stored.status != "retired":
            library.set_status(stored, "retired", f"repair #{repairs}: third repair retires the skill")
        return RepairResult(rec.name, rec.record_id, attempts, None, True, cost)
    for rnd in range(1, rounds + 1):
        best: tuple[int, LadderResult] | None = None
        for draw in range(1, draws + 1):
            msgs = repair_prompt(current, failures, gate_problems, current.regression_cases,
                                 getattr(validator, "adapter", None))
            status, d, ids, c, err = call_logged(llm, log, msgs, purpose=PURPOSE, learner_run=learner_run,
                                                 budget=budget, retry_budget=retry_budget,
                                                 meta={"repair_of": current.record_id, "round": rnd, "draw": draw},
                                                 reuse=reuse)
            cost += c
            if status != "ok" or d is None:
                attempts.append({"round": rnd, "draw": draw, "status": "llm_failed", "error": err, "calls": ids})
                continue
            new = SkillRecord(name=rec.name, version=library.next_version(rec.name), code=d["code"].strip() + "\n",
                              doc=str(d.get("doc") or rec.doc)[:2000], unit_key=rec.unit_key,
                              provenance=Provenance(learner_run=learner_run,
                                                    source_transitions=list(rec.provenance.source_transitions),
                                                    llm_call_ids=[ids[-1]], kind="llm", parent=current.record_id,
                                                    transform="repair", origin=origin_of(llm)),
                              regression_cases=[dataclasses.replace(x) for x in rec.regression_cases
                                                if x.level == "L1"],
                              repairs=repairs, meta={**rec.meta, "repair_diagnosis": str(d.get("diagnosis", ""))[:300]})
            try:
                library.propose(new)
            except Exception as e:  # noqa: BLE001 -- e.g. the code is not in the call output
                attempts.append({"round": rnd, "draw": draw, "status": "refused", "error": str(e)[:300]})
                continue
            res = admit(library, new, validator, traces=traces, mode=mode, l2_cases=l2_cases)
            attempts.append({"round": rnd, "draw": draw, "status": new.status, "record_id": new.record_id,
                             "reasons": res.reasons[:3]})
            if LEVEL_RANK.get(new.status, 0) >= target:
                return RepairResult(rec.name, rec.record_id, attempts, new, False, cost)
            score = sum(1 for r in res.l1 + res.l2 if r.verdict == "pass") - len(res.gate.get("rejections") or [])
            if best is None or score > best[0]:
                best = (score, res)
                current = new
        if best is not None:
            failures = _failure_text(best[1].l1 + best[1].l2) or "; ".join(best[1].reasons)
            gate_problems = list(best[1].gate.get("rejections") or []) + list(best[1].gate.get("holds") or [])
    return RepairResult(rec.name, rec.record_id, attempts, None, False, cost)


__all__ = ["repair", "repair_prompt", "RepairResult", "PURPOSE"]
