"""Stage 3, synthesis: one LLM call per candidate effect unit (diagnosis §4.2 stage 3; §4.5 amendments 6-7).

The prompt holds exactly what the learner may see: the dialect contract, the task text, the unit's trace slice (the
write and the reads that fed it, with untruncated-up-to-a-limit observations and the agent's own reasoning) and the
agent-visible catalogue entries of the endpoints the slice touches. Never the rubric, assertions or simulator state.

The model is any object with the ``swm.llm.LLMClient.chat`` interface (injected; tests use a fake). Every output is
persisted in the ``LLMCallLog`` with its ``finish_reason``. A truncated output (``finish_reason == "length"`` or JSON
that does not parse) is retried ONCE with a larger budget; if that fails too the call is logged ``status: failed``
and the unit is reported, never dropped silently (v1 lost 4 of 7 synthesis calls that way).

Output contract (JSON): ``{"name", "doc", "code", "replay_args", "arg_provenance"}``. ``replay_args`` are the
arguments that reproduce the unit on its source instance (the L1 case), each with where in the slice it was found.
"""
from __future__ import annotations

import dataclasses
import json
import re
import uuid
from typing import Any, Iterable

from swm.llm import extract_json

from .capture import Trace
from .dialect import RUNTIME_NAMES
from .discovery import EffectUnit
from .llmlog import LLMCallLog, base_llm, finish_reason, messages_sha, origin_of
from .record import Provenance, SkillRecord

PURPOSE = "skill_synthesize"
OBS_CHARS = 2500
DEFAULT_BUDGET = 12000
RETRY_BUDGET = 24000

_CONTRACT_HEAD = """SKILL DIALECT (the code is checked statically and then run in a sandbox; violations are rejected)
- Exactly one top-level `def <name>(...)`; no imports, no classes, no `global`, no names starting with `_`, no
  attribute names with `__`.
- Every parameter has a type annotation: str, int, float, bool, list[str], list[int], dict, `X | None = None`.
  The tool schema the executor sees is generated from these annotations; defaults are honoured."""

HTTP_ACTION_CONTRACT = """- Environment actions: `call("{fetch}", method="GET"|"POST"|..., url="https://host/path", params={{...}},
  body={{...}})` -- `params` and `body` are DICTS (the environment serialises them). Never build JSON text by string
  concatenation. The method and the host must be string literals; path segments may be built from parameters or
  values read at run time. `call` returns the parsed JSON response and raises ToolError on failure.
  Other tools: `call("<tool_name>", arg=...)`."""

TOOL_ACTION_CONTRACT = """- Environment actions: `call("<tool_name>", arg=value, ...)` -- the tool's own arguments as keyword
  arguments; the tools are: {tools}. `call` returns the tool's response (parsed JSON when it is JSON) and raises
  ToolError on failure."""

_CONTRACT_TAIL = f"""- `require(cond, "message")` for preconditions (checked before any write when possible);
  `check(cond, "message")` for postconditions -- after a write, READ IT BACK with a read action when the environment
  has one and check what the read returned. A check on the write's own response or on a constant is not a read-back
  (a `check` whose condition reads nothing, e.g. `check(True, ...)`, is rejected); without a read action, skip it.
  A check counts as a read-back ONLY if it compares a value read AFTER the write, from the object that was written,
  with (a) a value the skill sent in that write (`after["x"] == x`), or (b) the same field read BEFORE the write
  (`after["status"] != before["status"]`). Comparing it with a constant (`after["status"] != "open"`) does not
  count, and a skill without such a check is only ever shown to the agent as advice, never run for it.
- The only names available: {", ".join(sorted(RUNTIME_NAMES))}. Nothing else exists at run time.
- GENERALISE: every value that is specific to this task instance (ids, names, emails, dates, amounts, free text,
  status words or labels that you saw in observations) must be a parameter or be read at run time from the
  environment. Fix the general logic; never hard-code answers or instance data.
- PARAMETERS: the skill is re-run on other tasks with its arguments taken from THAT task's own write request,
  so every required parameter must be a field of the write request above. Anything else (a document name, a
  section, an option) must have a default and stay at that default in `replay_args`; do not add a parameter the
  write does not need.
- Return a small JSON-serialisable summary of what was done (ids created, counts)."""


def action_contract(adapter: Any = None) -> str:
    """The environment's own action contract (``adapter.action_contract``, e.g. AppWorld's per-API tools); else the
    HTTP form for an adapter with a fetch tool (AutomationBench: ``api_fetch``), else the plain-tools form."""
    own = getattr(adapter, "action_contract", None) if adapter is not None else None
    if isinstance(own, str) and own.strip():
        return own.rstrip()
    fetch = getattr(adapter, "fetch_tool", "api_fetch") if adapter is not None else "api_fetch"
    if fetch:
        return HTTP_ACTION_CONTRACT.format(fetch=fetch)
    try:
        tools = ", ".join(sorted(adapter.tool_names()))
    except Exception:  # noqa: BLE001
        tools = "see the steps below"
    return TOOL_ACTION_CONTRACT.format(tools=tools)


def dialect_contract(adapter: Any = None) -> str:
    """The skill dialect, with the environment's action contract (coordinator item 1: no hard-coded api_fetch)."""
    return f"{_CONTRACT_HEAD}\n{action_contract(adapter)}\n{_CONTRACT_TAIL}"


DIALECT_CONTRACT = dialect_contract(None)          # the HTTP / api_fetch form (AutomationBench), for old callers

SYSTEM = ("You write reusable procedures (skills) for a tool-using agent, from one example of the agent doing a "
          "sub-task. Answer with ONE JSON object and nothing else.")


def _step_text(s: Any, obs_chars: int = OBS_CHARS) -> str:
    obs = s.obs if len(s.obs) <= obs_chars else s.obs[:obs_chars] + f"...[{len(s.obs) - obs_chars} more chars]"
    return f"[step {s.i}] {s.action} {json.dumps(s.args, ensure_ascii=False)[:1500]}\n  ok={s.ok} -> {obs}"


def _catalogue_text(entries: Iterable[Any]) -> str:
    out = []
    for e in entries:
        if str(e.id).startswith("tool:"):            # a plain tool (no URL): its call form, not an HTTP line
            out.append(f"- {e.url}({', '.join(e.body_fields)}) [{'read' if e.method == 'GET' else 'write'}]: "
                       f"{e.description[:300]}")
            continue
        out.append(f"- {e.id}: {e.method} https://{e.url}\n  body fields: {e.body_fields or 'none documented'}; "
                   f"query: {e.query_params or 'none'}\n  {e.description[:300]}"
                   + (f"\n  request: {e.request[:600]}" if e.request else ""))
    return "\n".join(out)


def touched_entries(unit: EffectUnit, trace: Trace, adapter: Any) -> list[Any]:
    cat = adapter.catalogue()
    out, seen = [], set()
    idx = {s.i: s for s in trace.steps}
    for i in sorted(set(unit.slice_steps) | {unit.write_step}):
        s = idx.get(i)
        if s is None:
            continue
        k = adapter.action_key(s.action, s.args)
        ids = cat.ground(k) if " " not in k else [e.id for e in cat.match(*k.split(" ", 1))]
        for cid in ids:
            if cid in cat.by_id and cid not in seen:
                seen.add(cid)
                out.append(cat.by_id[cid])
    return out


def readback_section(unit: EffectUnit, trace: Trace, adapter: Any) -> tuple[str, list[Any]]:
    """What the environment offers to READ BACK the unit's write (the adapter's own read-back probes for that write:
    agent-visible reads), with what that read returned in this trace before and after the write when the agent made
    it -> (prompt text, the catalogue entries of the read actions). Without it the writer is asked for a read-back
    it was never shown: the slice of a write whose values come from the task text holds no read at all, and a
    writing skill without a read of the state it changes cannot get a postcondition from its validation runs."""
    idx = {s.i: s for s in trace.steps}
    st = idx.get(unit.write_step)
    if st is None:
        return "", []
    try:
        probes = list(adapter.readback_probes(st.action, st.args, st.obs))[:2]
    except Exception:  # noqa: BLE001 -- an adapter without probes for this write
        probes = []
    if not probes:
        return "", []
    cat = adapter.catalogue()
    lines = ["READ-BACK the environment offers for this write (call it after the write and check what it returns; "
             "calling it before the write too lets the skill see the change):"]
    entries, seen = [], set()
    for p in probes:
        args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in (p.args or {}).items())
        lines.append(f'- call("{p.action}", {args})')
        same = [s for s in trace.steps if s.ok and s.action == p.action and dict(s.args) == dict(p.args or {})
                and not str(s.source).startswith("probe")]
        before = [s for s in same if s.i < st.i]
        after = [s for s in same if s.i > st.i]
        if before:
            lines.append(f"  what it returned BEFORE the write (step {before[-1].i}): {before[-1].obs[:1200]}")
        if after:
            lines.append(f"  what it returned AFTER the write (step {after[0].i}): {after[0].obs[:1200]}")
        else:
            lines.append("  The agent did not make this read after the write, so the values its fields take after "
                         "the write are NOT known to you: do not compare with a guessed constant; read before and "
                         "after and check that the field the write is about changed.")
        try:
            k = adapter.action_key(p.action, p.args or {})
            ids = cat.ground(k) if " " not in k else [e.id for e in cat.match(*k.split(" ", 1))]
        except Exception:  # noqa: BLE001
            ids = []
        for cid in ids:
            if cid in cat.by_id and cid not in seen:
                seen.add(cid)
                entries.append(cat.by_id[cid])
    return "\n".join(lines), entries


def build_prompt(unit: EffectUnit, trace: Trace, adapter: Any, *, other_units: Iterable[EffectUnit] = (),
                 name_hint: str = "") -> list[dict[str, str]]:
    idx = {s.i: s for s in trace.steps}
    rb_txt, rb_entries = readback_section(unit, trace, adapter)
    touched = touched_entries(unit, trace, adapter)
    touched += [e for e in rb_entries if e.id not in {x.id for x in touched}]
    slice_ids = sorted(set(unit.slice_steps) | {unit.write_step})
    reasoning = [idx[i].reasoning for i in slice_ids if i in idx and idx[i].reasoning]
    steps = "\n".join(_step_text(idx[i]) for i in slice_ids if i in idx)
    others = [u for u in other_units if u.unit_id != unit.unit_id]
    other_txt = ""
    if others:
        other_txt = ("\nThe same kind of write in other tasks (requests only; constants that differ across them "
                     "are instance data):\n" + "\n".join(
                         f"- {u.instance_ref}: {json.dumps(u.request, ensure_ascii=False)[:800]}" for u in others[:3]))
    user = f"""{dialect_contract(adapter)}

TASK the agent was solving (instance {trace.instance_ref}):
{trace.instruction[:3000]}

UNIT to turn into a skill: the write at step {unit.write_step} ({unit.catalogue_id}) and the steps that supplied its
values (backward data-flow slice). The skill must perform this write (and only the reads/writes it needs).
{steps}
{('Agent reasoning around these steps:' + chr(10) + chr(10).join(r[:800] for r in reasoning[:4])) if reasoning else ''}
{other_txt}
{rb_txt}

DOCUMENTED ENDPOINTS (agent-visible API catalogue):
{_catalogue_text(touched)}

Answer with one JSON object:
{{"name": "{name_hint or 'snake_case_verb_object'}", "doc": "one paragraph: what it does, when to use it, what it returns",
 "code": "def ...", "replay_args": {{"<param>": <value that reproduces step {unit.write_step} on this instance>}},
 "arg_provenance": {{"<param>": "where the value is in the steps above (step number) or the task text"}}}}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


@dataclasses.dataclass
class SynthesisResult:
    unit_id: str
    status: str                   # "ok" | "failed" (truncated twice / unparsable / API error)
    call_ids: list[str]
    record: SkillRecord | None = None
    replay_args: dict[str, Any] = dataclasses.field(default_factory=dict)
    arg_provenance: dict[str, str] = dataclasses.field(default_factory=dict)
    error: str = ""
    cost_usd: float = 0.0
    # SWM3: predicates the model proposed for the contract ({"pre": [...], "post": [...]}); never trusted as given:
    # skill_contract.admit_proposed keeps only those that hold on the passing validation cases
    proposed_contract: dict[str, Any] | None = None


def _parse(text: str) -> dict[str, Any] | None:
    try:
        d = extract_json(text)
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("code"), str) or not d.get("name"):
        return None
    return d


def logged_answer(log: LLMCallLog, messages: list[dict[str, Any]], *, purpose: str, learner_run: str,
                  origin: str, parse=_parse) -> tuple[dict[str, Any], str] | None:
    """The newest SUCCESSFUL logged call of this learner run with exactly these messages, as (parsed answer, call
    id); None when there is none. Used by the automatic acquisition job (auto.py) after a restart: a task killed
    after its synthesis call was paid is re-run from the checkpoint, and the identical request must not be paid
    (and logged) twice. The call log is append-only and hash-chained, so the answer is the model's own."""
    sha = messages_sha(messages)
    try:
        log.refresh()
        chain = log.chain()
        calls = list(log.all())
    except Exception:  # noqa: BLE001 -- an unreadable log: nothing to reuse
        return None
    for c in reversed(calls):
        if c.get("status") != "ok" or c.get("purpose") != purpose or c.get("learner_run", "") != learner_run \
                or c.get("msgs_sha") != sha or chain.get(c.get("call_id"), "") != "ok":
            continue
        if (c.get("origin") or (c.get("meta") or {}).get("origin") or "") != origin:
            continue
        parsed = parse(c.get("text") or "")
        if parsed is not None:
            return parsed, str(c["call_id"])
    return None


def call_logged(llm: Any, log: LLMCallLog, messages: list[dict[str, Any]], *, purpose: str, learner_run: str,
                budget: int = DEFAULT_BUDGET, retry_budget: int = RETRY_BUDGET, meta: dict[str, Any] | None = None,
                parse=_parse, reuse: bool = False) -> tuple[str, dict[str, Any] | None, list[str], float, str]:
    """One logged call with the truncation policy. Returns (status, parsed, call_ids, cost, error).

    Every attempt carries a fresh ``nonce`` and the model's ``origin`` ("live" | "fake", llmlog.origin_of) in its meta:
    the same meta goes to the model (``swm.llm.LLMClient`` writes it into the cost ledger) and into the call log, so
    a live call can be matched to its ledger line (component.evidence_report).

    ``reuse`` (default off): when the log already holds a successful call of this learner run with exactly these
    messages, its answer is returned and no call is made (``logged_answer``; cost 0)."""
    ids: list[str] = []
    cost = 0.0
    prev = ""
    origin = origin_of(llm)
    llm_run_id = str(getattr(base_llm(llm), "run_id", "") or "")
    if reuse:
        got = logged_answer(log, messages, purpose=purpose, learner_run=learner_run, origin=origin, parse=parse)
        if got is not None:
            return "ok", got[0], [got[1]], 0.0, ""
    for attempt, mt in ((1, budget), (2, retry_budget)):
        meta = {**(meta or {}), "nonce": uuid.uuid4().hex[:20], "origin": origin, "msgs_sha": messages_sha(messages)}
        try:
            res = llm.chat(messages, purpose=purpose, max_tokens=mt, meta=meta)
        except Exception as e:  # noqa: BLE001 -- a failed call is logged, never hidden
            cid = log.record(purpose=purpose, model=getattr(llm, "alias", "?"), messages=messages, max_tokens=mt,
                             status="failed", error=f"{type(e).__name__}: {e}"[:500], attempt=attempt, retry_of=prev,
                             learner_run=learner_run, meta=meta, llm_run_id=llm_run_id)
            ids.append(cid)
            return "failed", None, ids, cost, f"{type(e).__name__}: {e}"
        usage = getattr(res, "usage", None)
        c = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        cost += c
        fin = finish_reason(res)
        parsed = parse(res.text or "")
        truncated = fin == "length" or parsed is None
        status = "ok" if not truncated else ("truncated" if fin == "length" else "unparsable")
        if truncated and attempt == 2:
            status = "failed"
        cid = log.record(purpose=purpose, model=getattr(llm, "alias", "?"), messages=messages, max_tokens=mt,
                         text=res.text or "", reasoning=getattr(res, "reasoning", "") or "", finish=fin,
                         tool_calls=list(getattr(res, "tool_calls", None) or []),
                         usage=(usage.as_dict() if hasattr(usage, "as_dict") else {}), status=status, attempt=attempt,
                         retry_of=prev, learner_run=learner_run, meta=meta, llm_run_id=llm_run_id)
        ids.append(cid)
        if not truncated:
            return "ok", parsed, ids, cost, ""
        prev = cid
    return "failed", None, ids, cost, "truncated or unparsable twice (budget %d then %d)" % (budget, retry_budget)


_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,60}$")


def _record_name(d: dict[str, Any]) -> str:
    """The record's name. The code's top-level function name wins over the JSON ``name`` field when they differ
    (round 3 fix: a mismatch made ``parse_function(code, rec.name)`` raise inside the admission ladder); the
    JSON name is the fallback when the code defines no valid function name."""
    name = str(d.get("name", "")).strip()
    m = re.search(r"^def\s+([A-Za-z_]\w*)\s*\(", str(d.get("code", "")), re.M) or \
        re.search(r"def\s+([A-Za-z_]\w*)\s*\(", str(d.get("code", "")))
    fn = m.group(1) if m else ""
    if fn and _NAME_RE.match(fn):
        return fn
    return name


def synthesize(llm: Any, log: LLMCallLog, unit: EffectUnit, trace: Trace, adapter: Any, *, learner_run: str,
               other_units: Iterable[EffectUnit] = (), budget: int = DEFAULT_BUDGET,
               retry_budget: int = RETRY_BUDGET, version: int = 1, reuse: bool = False) -> SynthesisResult:
    msgs = build_prompt(unit, trace, adapter, other_units=other_units)
    status, d, ids, cost, err = call_logged(llm, log, msgs, purpose=PURPOSE, learner_run=learner_run, budget=budget,
                                            retry_budget=retry_budget, meta={"unit": unit.unit_id, "key": unit.key},
                                            reuse=reuse)
    if status != "ok" or d is None:
        return SynthesisResult(unit.unit_id, "failed", ids, error=err, cost_usd=cost)
    name = _record_name(d)
    others = list(other_units)
    prov = Provenance(learner_run=learner_run,
                      source_transitions=[f"trace:{trace.trace_id}#{i}" for i in
                                          sorted(set(unit.slice_steps) | {unit.write_step})]
                      + [f"trace:{u.unit_id}" for u in others if u.unit_id != unit.unit_id][:5],
                      llm_call_ids=[ids[-1]], kind="llm", origin=origin_of(llm))
    rec = SkillRecord(name=name, version=version, code=d["code"].strip() + "\n", doc=str(d.get("doc", ""))[:2000],
                      unit_key=unit.key, provenance=prov,
                      meta={"origin": "swm2-synthesis", "unit": unit.unit_id, "instance": unit.instance_ref})
    ra = d.get("replay_args") if isinstance(d.get("replay_args"), dict) else {}
    ap = d.get("arg_provenance") if isinstance(d.get("arg_provenance"), dict) else {}
    return SynthesisResult(unit.unit_id, "ok", ids, rec, dict(ra), {str(k): str(v) for k, v in ap.items()},
                           cost_usd=cost,
                           proposed_contract=d.get("contract") if isinstance(d.get("contract"), dict) else None)


# ----------------------------------------------------------------------------------------------- composition
COMPOSE_CONTRACT = """COMPOSITION: the ADMITTED skills listed below are available inside your skill as plain functions,
called by name with keyword arguments, e.g. `r = some_skill(param=value)`. They run in the same sandbox, do their own
writes and checks, and return their summary. Call them for the writes they cover instead of re-writing their steps;
only skills listed here exist."""


def build_composite_prompt(units: list[EffectUnit], trace: Trace, adapter: Any,
                           components: list[tuple[SkillRecord, dict[str, Any]]], *,
                           other_occurrences: Iterable[list[EffectUnit]] = (), name_hint: str = "") -> list[dict[str, str]]:
    """Prompt for a composite skill over a recurring sequence of writes (discovery.recurring_sequences). ``components``:
    for each unit, the admitted skill covering its key and the arguments that reproduce that write (bindings of the
    component's own L1 case applied to this write's request; LLM-free)."""
    from .signature import Signature
    idx = {s.i: s for s in trace.steps}
    slice_ids = sorted(set().union(*[set(u.slice_steps) | {u.write_step} for u in units]))
    steps = "\n".join(_step_text(idx[i]) for i in slice_ids if i in idx)
    comp_lines, comp_json = [], []
    for u, (rec, args) in zip(units, components):
        sig = Signature.from_dict(rec.signature).render() if rec.signature else rec.name
        comp_lines.append(f"- {sig}\n  {' '.join(rec.doc.split())[:400]}\n  evidence: {rec.evidence_summary()}\n"
                          f"  reproduces the write at step {u.write_step} of this task with arguments "
                          f"{json.dumps(args, ensure_ascii=False)[:600]}")
        comp_json.append({"skill": rec.name, "step": u.write_step, "key": u.key,
                          "params": [p["name"] for p in (rec.signature or {}).get("params") or []], "args": args})
    other_txt = ""
    occ = [o for o in other_occurrences if o and o[0].trace_id != units[0].trace_id]
    if occ:
        other_txt = ("\nThe same sequence of writes in other tasks (requests only; constants that differ across them "
                     "are instance data):\n" + "\n".join(
                         f"- {o[0].instance_ref}: " + " THEN ".join(json.dumps(u.request, ensure_ascii=False)[:400]
                                                                     for u in o) for o in occ[:3]))
    seen, ents = set(), []
    for u in units:
        for e in touched_entries(u, trace, adapter):
            if e.id not in seen:
                seen.add(e.id)
                ents.append(e)
    user = f"""{dialect_contract(adapter)}

{COMPOSE_CONTRACT}

TASK the agent was solving (instance {trace.instance_ref}):
{trace.instruction[:3000]}

SEQUENCE to turn into one skill: the writes at steps {', '.join(str(u.write_step) for u in units)} (in this order) and
the steps that supplied their values. The skill must perform these writes, in this order, by calling the admitted
skills below.
{steps}

ADMITTED SKILLS covering these writes:
{chr(10).join(comp_lines)}
COMPONENTS_JSON: {json.dumps(comp_json, ensure_ascii=False)}
{other_txt}

DOCUMENTED ENDPOINTS (agent-visible API catalogue):
{_catalogue_text(ents)}

Answer with one JSON object:
{{"name": "{name_hint or 'snake_case_verb_object'}", "doc": "one paragraph: what it does, when to use it, what it returns",
 "code": "def ...", "replay_args": {{"<param>": <value that reproduces these writes on this instance>}},
 "arg_provenance": {{"<param>": "where the value is in the steps above (step number) or the task text"}}}}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def synthesize_composite(llm: Any, log: LLMCallLog, units: list[EffectUnit], trace: Trace, adapter: Any,
                         components: list[tuple[SkillRecord, dict[str, Any]]], *, learner_run: str, seq_id: str,
                         other_occurrences: Iterable[list[EffectUnit]] = (), budget: int = DEFAULT_BUDGET,
                         retry_budget: int = RETRY_BUDGET, version: int = 1) -> SynthesisResult:
    others = [o for o in other_occurrences if o and o[0].trace_id != units[0].trace_id]
    msgs = build_composite_prompt(units, trace, adapter, components, other_occurrences=others)
    keys = [u.key for u in units]
    status, d, ids, cost, err = call_logged(llm, log, msgs, purpose=PURPOSE, learner_run=learner_run, budget=budget,
                                            retry_budget=retry_budget,
                                            meta={"unit": seq_id, "sequence": keys,
                                                  "components": [r.record_id for r, _ in components]})
    if status != "ok" or d is None:
        return SynthesisResult(seq_id, "failed", ids, error=err, cost_usd=cost)
    name = _record_name(d)
    steps = sorted(set().union(*[set(u.slice_steps) | {u.write_step} for u in units]))
    prov = Provenance(learner_run=learner_run,
                      source_transitions=[f"trace:{trace.trace_id}#{i}" for i in steps]
                      + [f"trace:{u.unit_id}" for o in others for u in o][:6],
                      llm_call_ids=[ids[-1]], kind="llm", origin=origin_of(llm))
    rec = SkillRecord(name=name, version=version, code=d["code"].strip() + "\n", doc=str(d.get("doc", ""))[:2000],
                      unit_key=" > ".join(keys), provenance=prov,
                      meta={"origin": "swm2-synthesis", "unit": seq_id, "sequence": keys, "composite": True,
                            "instance": trace.instance_ref, "components": [r.record_id for r, _ in components]})
    ra = d.get("replay_args") if isinstance(d.get("replay_args"), dict) else {}
    ap = d.get("arg_provenance") if isinstance(d.get("arg_provenance"), dict) else {}
    return SynthesisResult(seq_id, "ok", ids, rec, dict(ra), {str(k): str(v) for k, v in ap.items()},
                           cost_usd=cost)


__all__ = ["DIALECT_CONTRACT", "dialect_contract", "action_contract", "HTTP_ACTION_CONTRACT", "COMPOSE_CONTRACT", "build_prompt", "build_composite_prompt", "synthesize",
           "synthesize_composite", "call_logged", "SynthesisResult", "PURPOSE", "touched_entries"]
