"""SkillWeaver's procedural update as an ALTERNATIVE synthesizer (flag ``synthesizer="skillweaver"``), and its refine
prompt for practice / re-attempt failures.

Port of SkillWeaver ``KnowledgeBase.update`` (``knowledge_base/knowledge_base.py``, MIT, commit f2a63d6): the
procedural-update prompt (``prompts.procedural_update_single``), then a violation-retry loop -- each attempt that
violates a check gets the upstream retry message with the violations, up to ``attempts`` (upstream: 10).

Output format, compared with our ``synthesis.py`` contract:

=============================  ===========================================  ==========================================
                               SkillWeaver (upstream)                       ours (``synthesis.py``)
=============================  ===========================================  ==========================================
answer                         ``{"step_by_step_reasoning", "python_code"}``  ``{"name", "doc", "code", "replay_args",
                               (JSON schema)                                ``"arg_provenance"}``
code                           a knowledge-base update: any number of       exactly one top-level sync ``def``, typed
                               ``async def f(page, ...)``, Playwright       parameters, ``call(...)`` dialect
name / doc                     from the ``def`` / its docstring              explicit fields
arguments for a replay         none (SkillWeaver tests by practice)         ``replay_args`` (the L1 case)
checks                         ``check_code`` (+ pyright)                   ``static_gate`` (dialect, names,
                                                                            signature, grounding, literals, post)
=============================  ===========================================  ==========================================

Adapted here: the prompt asks for our JSON fields (``code`` instead of ``python_code``, so
``library.programs_in_output`` can verify the provenance; plus ``replay_args``); the name comes from the ``def`` as
upstream; the doc from the docstring (upstream keeps it there); the checks are ``static_gate`` with the source trace
(rejections AND holds are violations: the record must pass the gate and the signature rules) plus the
non-Playwright ``check_code`` checks (``prompts.sw_checks``). Upstream merges the LAST attempt even when it still
violates the checks (``_apply`` after the loop); here that is a failure (nothing is proposed).

Every attempt is one logged builder call (``synthesis.call_logged``, purpose ``skill_synthesize``; refine:
``skill_repair``), so a record's provenance verifies like any synthesized skill.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import re
from typing import Any, Iterable

from swm.llm import extract_json

from ..capture import Trace
from ..discovery import EffectUnit, classify_literals
from ..llmlog import LLMCallLog, origin_of
from ..record import MAX_REPAIRS, Provenance, SkillRecord
from ..static_gate import static_gate
from ..synthesis import (DEFAULT_BUDGET, RETRY_BUDGET, SynthesisResult, _catalogue_text, _step_text, call_logged,
                         dialect_contract, touched_entries)
from . import prompts as P

PURPOSE_SYNTH = "skill_synthesize"
PURPOSE_REFINE = "skill_repair"


def _parse(text: str) -> dict[str, Any] | None:
    try:
        d = extract_json(text)
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("code"), str) or not d["code"].strip():
        return None
    return d


def clean_code(code: str) -> str:
    """Upstream: strip markdown fences from ``python_code``."""
    return code.replace("```python3", "").replace("```python", "").replace("```", "").strip() + "\n"


def def_name(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", code)
        return m.group(1) if m else ""
    fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return fns[0].name if fns else ""


def docstring(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return (ast.get_docstring(fns[0]) or "") if fns else ""


def violations(code: str, name: str, adapter: Any, *, traces: Iterable[Trace] = (), mode: str = "swm2",
               use_sw_checks: bool = True, want_name: str = "") -> list[str]:
    """What the retry loop feeds back: SkillWeaver's non-Playwright checks, then our static gate's rejections and
    holds (with the source trace, so memorised instance values are held as at admission)."""
    out = list(P.sw_checks(code)) if use_sw_checks else []
    if want_name and name != want_name:
        out.append(f"the function must keep the name `{want_name}` (it updates that skill)")
    if not name:
        out.append("no top-level function definition found")
        return out
    traces = list(traces)
    try:
        vocab = adapter.catalogue().vocabulary()
    except Exception:  # noqa: BLE001
        vocab = frozenset()
    lits = classify_literals(code, traces, name=name, vocab=vocab) if traces else None
    try:
        rep = static_gate(code, name, adapter, mode=mode, literals=lits,
                          n_instances=max(1, len({t.instance_ref for t in traces})))
    except Exception as e:  # noqa: BLE001 -- a gate crash on odd code is a violation, not a loop crash
        return out + [f"static gate error: {type(e).__name__}: {e}"[:300]]
    out += rep.rejections + [f"hold: {h}" for h in rep.holds]
    return out


@dataclasses.dataclass
class SWAttempt:
    n: int
    call_ids: list[str]
    status: str
    violations: list[str] = dataclasses.field(default_factory=list)


def _history(unit: EffectUnit, trace: Trace) -> str:
    idx = {s.i: s for s in trace.steps}
    ids = sorted(set(unit.slice_steps) | {unit.write_step})
    steps = "\n".join(_step_text(idx[i]) for i in ids if i in idx)
    reasoning = [idx[i].reasoning for i in ids if i in idx and idx[i].reasoning]
    if reasoning:
        steps += "\nAgent reasoning around these steps:\n" + "\n".join(r[:800] for r in reasoning[:4])
    return steps


def sw_synthesize(llm: Any, log: LLMCallLog, unit: EffectUnit, trace: Trace, adapter: Any, *, learner_run: str,
                  library: Any = None, evaluation: str = "", other_units: Iterable[EffectUnit] = (),
                  attempts: int = 3, budget: int = DEFAULT_BUDGET, retry_budget: int = RETRY_BUDGET,
                  mode: str = "swm2", use_sw_checks: bool = True) -> tuple[SynthesisResult, list[SWAttempt]]:
    """One SkillWeaver procedural update for ``unit``. ``evaluation``: the feedback upstream passes (here: the
    stream outcome bit, the practice judge's verdict, or that no outcome exists for a pool task)."""
    known = []
    if library is not None:
        known = [r for r in library.admitted() if r.unit_key == unit.key]
    procedural = "\n\n".join(r.code for r in known)
    semantic = _catalogue_text(touched_entries(unit, trace, adapter))
    hint = f"the write at step {unit.write_step}"
    intended = json.dumps({"type": "explore", "task": trace.instruction[:3000],
                           "unit": f"{hint} ({unit.catalogue_id}): the skill must perform this write"},
                          ensure_ascii=False)
    others = [u for u in other_units if u.unit_id != unit.unit_id]
    history = _history(unit, trace)
    if others:
        history += ("\nThe same kind of write in other tasks (requests only; constants that differ across them are "
                    "instance data):\n" + "\n".join(f"- {u.instance_ref}: {json.dumps(u.request, ensure_ascii=False)[:800]}"
                                                    for u in others[:3]))
    instructions = P.procedural_update_single(dialect=dialect_contract(adapter), procedural_knowledge=procedural,
                                              semantic_knowledge=semantic, action_history=history,
                                              intended_task=intended, feedback=evaluation, unit_hint=hint)
    tried: list[SWAttempt] = []
    retry_msgs: list[dict[str, str]] = []
    all_ids: list[str] = []
    cost = 0.0
    for n in range(1, max(1, attempts) + 1):
        msgs = [{"role": "system", "content": P.UPDATE_SYSTEM}, {"role": "user", "content": instructions},
                *retry_msgs]
        status, d, ids, c, err = call_logged(llm, log, msgs, purpose=PURPOSE_SYNTH, learner_run=learner_run,
                                             budget=budget, retry_budget=retry_budget, parse=_parse,
                                             meta={"unit": unit.unit_id, "key": unit.key,
                                                   "synthesizer": "skillweaver", "sw_attempt": n})
        all_ids += ids
        cost += c
        if status != "ok" or d is None:
            tried.append(SWAttempt(n, ids, "llm_failed", [err]))
            return SynthesisResult(unit.unit_id, "failed", all_ids, error=err, cost_usd=cost), tried
        code = clean_code(d["code"])
        name = def_name(code)
        v = violations(code, name, adapter, traces=[trace], mode=mode, use_sw_checks=use_sw_checks)
        tried.append(SWAttempt(n, ids, "violations" if v else "ok", v))
        if v:
            retry_msgs.append({"role": "user", "content": P.retry_message(n, code, v)})
            continue
        prov = Provenance(learner_run=learner_run,
                          source_transitions=[f"trace:{trace.trace_id}#{i}" for i in
                                              sorted(set(unit.slice_steps) | {unit.write_step})]
                          + [f"trace:{u.unit_id}" for u in others][:5],
                          llm_call_ids=[ids[-1]], kind="llm", origin=origin_of(llm))
        rec = SkillRecord(name=name, version=1, code=code, doc=(str(d.get("doc") or "") or docstring(code))[:2000],
                          unit_key=unit.key, provenance=prov,
                          meta={"origin": "sw_port-skillweaver-synthesis", "synthesizer": "skillweaver",
                                "unit": unit.unit_id, "instance": unit.instance_ref, "sw_attempts": n})
        ra = d.get("replay_args") if isinstance(d.get("replay_args"), dict) else {}
        ap = d.get("arg_provenance") if isinstance(d.get("arg_provenance"), dict) else {}
        return SynthesisResult(unit.unit_id, "ok", all_ids, rec, dict(ra), {str(k): str(v) for k, v in ap.items()},
                               cost_usd=cost), tried
    # upstream applies the last attempt even when it still violates the checks; the port does not
    last = tried[-1].violations if tried else []
    return SynthesisResult(unit.unit_id, "failed", all_ids,
                           error=f"violations after {len(tried)} attempt(s): {last[:4]}", cost_usd=cost), tried


# ----------------------------------------------------------------------------------------------- refine
def trials_text(trials: Iterable[dict[str, Any]]) -> str:
    out = []
    for i, t in enumerate(trials, 1):
        out.append(f"<trial {i}>\n" + json.dumps(t, ensure_ascii=False, default=str)[:3000] + f"\n</trial {i}>")
    return "\n".join(out)


def sw_refine(llm: Any, log: LLMCallLog, library: Any, rec: SkillRecord, trials: list[dict[str, Any]], *,
              adapter: Any, learner_run: str, attempts: int = 2, budget: int = DEFAULT_BUDGET,
              retry_budget: int = RETRY_BUDGET, mode: str = "swm2", use_sw_checks: bool = True
              ) -> tuple[SkillRecord | None, list[SWAttempt], str]:
    """SkillWeaver's refine prompt (``kb_procedural_update_multiple``) on the failed trials of ``rec`` (practice
    tests, stream re-attempts: agent-visible facts and the stream outcome bit only). Returns a NEW, unproposed
    version (``llm`` provenance, parent = ``rec``, L1 cases carried over, repairs + 1) or None. The caller proposes
    it and sends it through the unchanged ladder; it replaces ``rec`` only once admitted at least as high."""
    repairs = rec.repairs + 1
    if repairs >= MAX_REPAIRS:
        return None, [], f"{rec.record_id}: repair #{repairs} would retire the skill (MAX_REPAIRS); not refined"
    entries = []
    cat = adapter.catalogue()
    for e in rec.effects:
        ent = cat.entry_for(e.key) if e.key else None
        if ent is not None and ent not in entries:
            entries.append(ent)
    instructions = P.procedural_update_multiple(
        dialect=dialect_contract(adapter), procedural_knowledge=rec.code, semantic_knowledge=_catalogue_text(entries),
        previous_trials=trials_text(trials),
        intended_task=json.dumps({"type": "test", "function_name": rec.name}), name=rec.name)
    tried: list[SWAttempt] = []
    retry_msgs: list[dict[str, str]] = []
    for n in range(1, max(1, attempts) + 1):
        msgs = [{"role": "system", "content": P.UPDATE_SYSTEM}, {"role": "user", "content": instructions},
                *retry_msgs]
        status, d, ids, _c, err = call_logged(llm, log, msgs, purpose=PURPOSE_REFINE, learner_run=learner_run,
                                              budget=budget, retry_budget=retry_budget, parse=_parse,
                                              meta={"refine_of": rec.record_id, "synthesizer": "skillweaver",
                                                    "sw_attempt": n})
        if status != "ok" or d is None:
            tried.append(SWAttempt(n, ids, "llm_failed", [err]))
            return None, tried, err
        code = clean_code(d["code"])
        v = violations(code, def_name(code), adapter, mode=mode, use_sw_checks=use_sw_checks, want_name=rec.name)
        if code.strip() == rec.code.strip():
            v.append("the code is unchanged; fix the failures shown in the trials")
        tried.append(SWAttempt(n, ids, "violations" if v else "ok", v))
        if v:
            retry_msgs.append({"role": "user", "content": P.retry_message(n, code, v)})
            continue
        new = SkillRecord(name=rec.name, version=library.next_version(rec.name), code=code,
                          doc=(str(d.get("doc") or "") or docstring(code) or rec.doc)[:2000], unit_key=rec.unit_key,
                          provenance=Provenance(learner_run=learner_run,
                                                source_transitions=list(rec.provenance.source_transitions),
                                                llm_call_ids=[ids[-1]], kind="llm", parent=rec.record_id,
                                                transform="sw_refine", origin=origin_of(llm)),
                          regression_cases=[dataclasses.replace(x) for x in rec.regression_cases if x.level == "L1"],
                          repairs=repairs,
                          meta={**{k: v for k, v in rec.meta.items() if k not in ("contract", "status_reason")},
                                "refine_of": rec.record_id, "synthesizer": "skillweaver-refine"})
        return new, tried, ""
    return None, tried, f"violations after {len(tried)} attempt(s): {tried[-1].violations[:4] if tried else []}"


__all__ = ["sw_synthesize", "sw_refine", "violations", "clean_code", "def_name", "docstring", "SWAttempt",
           "trials_text", "PURPOSE_SYNTH", "PURPOSE_REFINE"]
