"""The learning loop at four time scales (ARCHITECTURE_V2 §4).

* **L0** (every action, no LLM): the world model predicts before and observes after every primitive action
  (``swm2.wm.WMPlugin``, driven by ``swm2.core.plugins.WorldModelRuntime``); its surprise events are clustered at the
  end of the task into docket items (``cluster_surprises`` + ``write_docket``).
* **L1** (in-task, one small call): ``InTaskLearner`` fires when a surprise crosses ``threshold_bits`` or the same
  error repeats. ONE call to a cheap model with the world model's own evidence-bound proposer prompt
  (``swm2.wm.LLMProposer.build_prompt``) plus the agent's recent steps; it returns when/then hypotheses (admitted
  only through ``WorldModel.add_hypotheses``' mechanical gate) and a short note that the runtime appends to the
  executor's next observation. The causal chain surprise -> hypothesis -> note -> later action is logged.
* **L2** (post-task): ``PostTaskLearner`` builds the material (what the agent saw, the scalar feedback, the
  surprises, the docket, the world model's rules, the repository index) and runs an engine (E1 single call / E2
  tool-using agent) over the learner tools of ``swm2.learner.tools`` (+ the skills slot's tools).
* **L3** (every K tasks, no LLM): ``Consolidator`` -- knowledge consolidation primitives (duplicates, merges with
  exceptions, contradiction records, ``compression_report``), world-model revision under an equivalence check, the
  skills regression hook and regenerated briefings, with before/after size and predictive metrics (criterion G).
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from typing import Any, Callable

from swm.llm import Usage, extract_json
from swm2.knowledge import (Candidate, Entry, Repository, Scope, SettleCase, ValidationError, advance,
                            compression_report, deduplicate, find_near_duplicates, find_value_conflicts,
                            learner_index, merge, merge_candidates, open_question, policy_of, promotion_check,
                            record_contradiction)
from swm2.knowledge.docket import promote_deferred
from swm2.knowledge.schema import ACTIVE_STATUSES
from swm2.wm import Hypothesis, LLMProposer, WorldModel
from swm2.wm.hypothesis import same
from swm2.wm.model import Evidence
from swm2.wm.records import vkey

from .engine import AgentEngine, LearnBudget, LearnReport, LearnSession, SingleCallEngine
from .tools import LearnContext, learner_tools


def _short(x: Any, n: int = 200) -> str:
    s = x if isinstance(x, str) else json.dumps(x, default=str, sort_keys=True)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


# ================================================================================================ L0
def cluster_key(ev: dict[str, Any]) -> str:
    """Surprises with the same action, target and observed outcome class form one cluster."""
    obs = ev.get("observed")
    cls = obs if isinstance(obs, str) else ("num" if isinstance(obs, (int, float)) else type(obs).__name__)
    return f"{ev.get('action')}|{ev.get('target')}|{_short(cls, 80)}"


def cluster_surprises(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        if e.get("kind") in ("mispredicted", "novel", "drift_suspected") and e.get("target") in (
                "status", "reward") or str(e.get("target", "")).startswith("effect:"):
            if e.get("kind") == "novel" and e.get("target") == "status" and not str(e.get("observed", "")).startswith("err"):
                continue  # a first ok outcome is not a question
            out[cluster_key(e)].append(e)
    return dict(out)


def write_docket(tx: Any, wm: WorldModel, clusters: dict[str, list[dict[str, Any]]], *, scope: str,
                 episode_ev: str, max_new: int = 3) -> list[dict[str, Any]]:
    """Open (or advance) one docket question per surprise cluster. LLM-free: the question names the action,
    target and observed class; candidates are the competing hypotheses the world model proposed; the settle case is
    the most informative probe the world model knows (expected information gain)."""
    out = []
    existing = {}
    for e in tx.entries(kinds=("question",)):
        if e.question is not None and e.question.state == "open" and e.meta.get("cluster_key"):
            existing[e.meta["cluster_key"]] = e.id
    n_new = 0
    for key, evs in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ev_ids = sorted({e["transition_id"] for e in evs})
        if key in existing:
            advance(tx, existing[key], evidence=ev_ids)
            out.append({"op": "advance", "id": existing[key], "key": key, "evidence": ev_ids})
            continue
        if n_new >= max_new:
            continue
        action, target, observed = key.split("|", 2)
        hyp_ids = list(dict.fromkeys(h for e in evs for h in e.get("new_hypothesis_ids", []) if h in wm.hyps))[:3]
        cands = [Candidate(label=f"h{i + 1}", statement=_short(wm.hyps[h].text(), 300)) for i, h in enumerate(hyp_ids)]
        probe = ""
        i = wm.store.by_id.get(evs[-1]["transition_id"])
        if i is not None:
            try:
                tops = wm.propose_probes(wm.store.queries[i], target, k=1)
                if tops and tops[0].eig_bits > 0:
                    probe = _short({"action": tops[0].query.action, "args": tops[0].query.args}, 300)
            except Exception:  # noqa: BLE001 -- a probe is optional
                probe = ""
        q = f"Why does {action} give {target} = {observed}? ({len(evs)} surprise(s))"
        bits = max([float(e.get("score") or 0.0) for e in evs] + [0.0])
        prio = min(1.0, 0.3 + 0.1 * len(evs) + 0.05 * bits)
        before = set(tx.staged_ids()) | {x.id for x in tx.entries(kinds=("question",))}
        # docket at capacity: overflow="merge" merges into a question about the same entries/text, else defers
        # by rank (swm2.knowledge.docket); every merge/deferral is a journal op
        e = open_question(tx, _short(q, 290), scope=scope, candidates=cands,
                          settle=[SettleCase(description=f"an observation of {action} where the candidate "
                                                         f"explanations predict different {target}", probe=probe)],
                          priority=prio, derived_from=ev_ids + [episode_ev], overflow="merge")
        if e.id in before:  # merged into an existing question: keep its own cluster key
            out.append({"op": "merged", "id": e.id, "key": key, "evidence": ev_ids})
        else:
            tx.edit(e.id, lambda x: x.meta.update(cluster_key=key, surprise_ids=[ev["id"] for ev in evs][:20]))
            st = tx.get(e.id).question.state
            out.append({"op": "deferred" if st == "deferred" else "open", "id": e.id, "key": key, "evidence": ev_ids})
        n_new += 1
    return out


# ================================================================================================ L1
L1_SUFFIX = """

You are also advising an agent that is in the middle of a task right now.
Task (as the agent sees it): {instruction}
Its most recent steps (action | arguments | observation):
{steps}
The step that triggered this call: {trigger}
Besides "hypotheses", return a field "note": at most two short sentences for the agent that DIAGNOSE this outcome:
what it shows and its most likely cause. Do not prescribe: do not tell the agent to create, update, send, post,
delete or write anything, and do not choose an entity or value for it; it decides its next action itself.
Do not invent facts beyond the cases.
CONTEXT_JSON: {context}"""


@dataclasses.dataclass
class L1Result:
    chain_id: str
    task_id: str
    step: int
    trigger: dict[str, Any]
    prompt_digest: str
    response: str
    hypotheses_proposed: int
    accepted: list[str]
    known: list[str]
    rejected: list[Any]
    note: str
    usage: Usage
    error: str = ""
    programs_proposed: int = 0
    programs_accepted: int = 0
    note_dropped: list[str] = dataclasses.field(default_factory=list)  # prescriptive sentences removed (R2.5)

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["usage"] = self.usage.as_dict()
        return d


# R2.5 gate: an error whose text already states its cause needs no L1 call (the agent can read it). Generic
# phrasings of a stated cause, not environment vocabulary.
_STATED_CAUSE = re.compile(
    r"\b(?:is|are) (?:required|missing|invalid|not (?:allowed|supported|connected|found|valid|permitted))\b"
    r"|\bmissing (?:required )?(?:field|parameter|argument|value)s?\b|\bnot connected\b|\bdoes not exist\b"
    r"|\b(?:unknown|invalid|unsupported) (?:field|parameter|argument|value|tool|endpoint|route|id)s?\b"
    r"|\bmust (?:be|have|include|contain|not)\b|\bexpected\b.{1,60}\b(?:got|but|instead)\b"
    r"|\bpermission denied\b|\balready exists\b|\bno such\b|\bnot found\b"
    r"|\bno\b.{1,40}\b(?:account|connection|credentials?|access|permission)s?\b", re.I)
# R2.5: notes diagnose; a sentence that tells the agent to perform a write is dropped from the note
_PRESCRIBE = re.compile(r"^\s*(?:please |you should |you must |try to |next,? |then |so )?(?:create|update|send|post|"
                        r"delete|remove|write|patch|put|add|set|change|book|schedule|assign|email|reply|submit|"
                        r"move|mark|close|cancel|re-?run|retry|call)\b", re.I)


def error_states_cause(observation: str) -> bool:
    """Does an error observation already say why it failed? (then L1 is not called; R2.5)"""
    return bool(_STATED_CAUSE.search(str(observation or "")[:2000]))


def diagnostic_only(note: str) -> tuple[str, list[str]]:
    """Drop the sentences of an L1 note that prescribe an action; returns (kept text, dropped sentences)."""
    parts = [x for x in re.split(r"(?<=[.!?])\s+", str(note or "").strip()) if x]
    keep = [x for x in parts if not _PRESCRIBE.match(x)]
    return " ".join(keep), [x for x in parts if _PRESCRIBE.match(x)]


_SUCCESS_SHAPE_TARGETS = frozenset(("shape", "count"))


class InTaskLearner:
    """L1: at most ``max_calls`` small calls per task, each on a trigger: surprise >= ``threshold_bits`` bits, the
    same error class on the same action twice, or ``streak`` errors in a row (any actions). ``llm.chat`` is called
    once per trigger. Gate (R2.5): never on a successful read, never on an error whose text states its cause.

    P3A gates (additive, behind config flags):
    - ``suppress_success_shape=True``: also suppress when the triggering surprise's target is "shape" or "count"
      and the action succeeded (ok=True).  Covers both reads and writes.
    """

    def __init__(self, llm: Any, *, threshold_bits: float = 3.0, max_calls: int = 2, max_tokens: int = 1200,
                 k: int = 3, streak: int = 3, suppress_success_shape: bool = True) -> None:
        self.llm = llm
        self.streak = streak
        self.err_streak: dict[str, int] = defaultdict(int)
        self.threshold_bits = threshold_bits
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.suppress_success_shape = suppress_success_shape
        self.proposer = LLMProposer(lambda p: "", k=k)  # used for its evidence-bound prompt and parser only
        self.calls: dict[str, int] = defaultdict(int)
        self.errors_seen: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.results: list[L1Result] = []
        self.usage = Usage()
        self.programs_proposed = 0  # program hypotheses from L1 (sandboxed; admitted only if error-free)
        self.programs_accepted = 0
        self.gated: dict[str, int] = defaultdict(int)  # triggers suppressed by the R2.5 gate, by reason

    def reset_task(self, task_id: str) -> None:
        self.calls.pop(task_id, None)
        self.errors_seen.pop(task_id, None)
        self.err_streak.pop(task_id, None)

    def trigger(self, task_id: str, rep: Any, wm_action: str, status: str, *, is_read: bool | None = None,
                observation: str | None = None) -> dict[str, Any] | None:
        """Decide whether this observation triggers L1. Returns the trigger description or None.
        ``is_read`` / ``observation`` enable the R2.5 gate (callers that omit them get the old behaviour)."""
        rep_events = list(getattr(rep, "events", []) or [])
        if status.startswith("err"):
            self.errors_seen[task_id][f"{wm_action}|{status}"] += 1
            self.err_streak[task_id] += 1
        else:
            self.err_streak[task_id] = 0
        if self.calls[task_id] >= self.max_calls:
            return None
        if is_read and not status.startswith("err"):
            if any(e.kind == "mispredicted" and e.score >= self.threshold_bits for e in rep_events):
                self.gated["successful_read"] += 1
            return None
        # P3A recommendation 5: suppress L1 on shape/count surprises of successful actions (even non-reads).
        if self.suppress_success_shape and not status.startswith("err"):
            shape_count_big = [e for e in rep_events
                               if e.kind == "mispredicted" and e.score >= self.threshold_bits
                               and e.target in _SUCCESS_SHAPE_TARGETS]
            non_shape_big = [e for e in rep_events
                             if e.kind == "mispredicted" and e.score >= self.threshold_bits
                             and e.target not in _SUCCESS_SHAPE_TARGETS]
            if shape_count_big and not non_shape_big:
                # only shape/count surprises on a successful action: gate them
                self.gated["success_shape_count"] += len(shape_count_big)
                return None
        if status.startswith("err") and observation is not None and error_states_cause(observation):
            self.gated["error_states_cause"] += 1
            return None
        big = [e for e in rep_events if e.kind == "mispredicted" and e.score >= self.threshold_bits]
        if big:
            e = max(big, key=lambda x: x.score)
            return {"why": "surprise", "event_id": e.id, "target": e.target, "bits": round(e.score, 3),
                    "observed": e.observed, "predicted": e.predicted}
        if status.startswith("err") and self.errors_seen[task_id][f"{wm_action}|{status}"] == 2:
            ev = next((e for e in rep_events if e.target == "status"), None)
            return {"why": "repeated_error", "event_id": ev.id if ev else None, "target": "status", "bits": 0.0,
                    "observed": status, "predicted": ev.predicted if ev else None}
        if self.streak and status.startswith("err") and self.err_streak[task_id] == self.streak:
            ev = next((e for e in rep_events if e.target == "status"), None)
            return {"why": "error_streak", "event_id": ev.id if ev else None, "target": "status", "bits": 0.0,
                    "observed": status, "predicted": ev.predicted if ev else None, "streak": self.streak}
        return None

    def run(self, *, wm: WorldModel, task: Any, transition_id: str, trig: dict[str, Any],
            recent: list[dict[str, Any]], tools: list[str], chain_id: str) -> L1Result:
        self.calls[task.id] += 1
        i = wm.store.by_id[transition_id]
        tr = wm.store.transitions[i]
        target = trig.get("target") or "status"
        if target not in tr.outcome:
            target = "status"
        ev_obj = next((e for e in reversed(wm.events) if e.id == trig.get("event_id")), None)
        evidence = Evidence(target=target, index=i, transition=tr, event=ev_obj, model=wm)
        steps = "\n".join(f"  {r['action']} | {_short(r['args'], 160)} | {_short(r['obs'], 200)}" for r in recent[-6:])
        ctx = {"action": tr.action, "args": tr.args, "target": target, "observed": tr.outcome.get(target),
               "tools": tools, "tried": [[r["action"], r["args"]] for r in recent[-8:]],
               "features": {k: v for k, v in sorted(tr.pre.items()) if not isinstance(v, (list, dict))}}
        prompt = self.proposer.build_prompt(evidence, wm) + L1_SUFFIX.format(
            instruction=_short(getattr(task, "instruction", ""), 700), steps=steps or "  (none)",
            trigger=_short({"action": tr.action, "args": tr.args, "observed": tr.outcome.get(target),
                            "why": trig.get("why")}, 400),
            context=json.dumps(ctx, default=str, sort_keys=True)[:3000])
        res = L1Result(chain_id, task.id, tr.step, trig, hashlib.sha256(prompt.encode()).hexdigest()[:16], "", 0,
                       [], [], [], "", Usage())
        try:
            out = self.llm.chat([{"role": "user", "content": prompt}], purpose="learn_L1", max_tokens=self.max_tokens,
                                json_mode=True, meta={"task": task.id, "chain": chain_id})
        except Exception as e:  # noqa: BLE001 -- an L1 failure is logged; the task goes on
            res.error = f"{type(e).__name__}: {e}"[:300]
            self.results.append(res)
            return res
        res.usage = out.usage
        self.usage.add(out.usage)
        res.response = (out.text or "")[:4000]
        # rules and programs both go to the admission gate; programs are evaluated only in the swm2.sandbox worker
        # and rejected if they err on any recorded transition
        hyps = [h for h in self.proposer.parse(out.text or "", target)]
        res.hypotheses_proposed = len(hyps)
        res.programs_proposed = sum(1 for h in hyps if h.kind == "program")
        known = [h.id for h in hyps if h.id in wm.hyps]
        acc = wm.add_hypotheses([h for h in hyps if h.id not in wm.hyps], proposer="learner/L1", trigger=i)
        log = wm.proposal_log[-1] if hyps else {"rejected": []}
        res.accepted, res.known = acc, known
        res.programs_accepted = sum(1 for h in acc if wm.hyps[h].kind == "program")
        self.programs_proposed += res.programs_proposed
        self.programs_accepted += res.programs_accepted
        res.rejected = [list(r) for r in log.get("rejected", [])][:8]
        try:
            data = extract_json(out.text or "")
            note = data.get("note", "") if isinstance(data, dict) else ""
        except (ValueError, AttributeError):
            note = ""
        kept, dropped = diagnostic_only(note) if note else ("", [])
        res.note = _short(kept, 400) if kept else ""
        res.note_dropped = dropped
        self.results.append(res)
        return res


# ================================================================================================ L2
L2_INSTRUCTIONS = """You maintain the knowledge repository and the world model of an agent that does jobs in one software
environment again and again. After each task you get the episode as the agent saw it (instruction, actions,
observations, in-task notes), the scalar feedback of the reviewer (success and partial credit only, no reasons),
the world model's surprises, the open questions, the world model's rules for the actions used, and an index of
the repository.

## Priority order (work top-to-bottom; stop when writes are used up)

1. CLOSE ANSWERED QUESTIONS first. For each open question in the material: if this episode shows what happens
   (you observed the action and saw the result), write a fact or rule with that answer, then kn_close_question.
   A settled question that becomes a confirmed fact is worth far more than a new open question.

2. WRITE EXAMPLE — mandatory on full-score episodes, skip entirely if score < 1.0.
   If score == 1.0: call kn_add kind=example as your FIRST new-entry write, before any fact or mechanism.
   The brief names the successful action sequence ("Read the contact, then patch it, then confirm").
   The body lists the key API calls, their arguments, and outcome status — the canonical solution the agent
   can replay. Include the feedback id and all transition ids as evidence.
   This is non-negotiable: do it before step 3, even if the docket has open questions.

3. WRITE FACTS, RULES, MECHANISMS, AND PROCEDURES. Every episode -- even a failed or part-scored one --
   reveals how the environment behaves. Write these entries freely:
   - fact: API behavior (endpoint, argument format, error code, response shape, side effect, missing field);
   - rule: when an action succeeds or fails (write the when/then with wm_add_hypotheses first, then reference
     it in kn_add kind=mechanism; or write a kn_add kind=rule with the inferred condition);
   - mechanism (TWO sub-tasks):
     (a) NOVEL RULES first: for each distinct conditional pattern you observed this episode (e.g., "action X
         with args.service=Y always returned ok"; "action Z with args.body.status='voided' returned ok"),
         call wm_add_hypotheses to propose a new when/then rule, then kn_add kind=mechanism with the
         returned hypothesis_id. Format: target="status", when=[["eq","action","<key>"],["eq","args.<f>","<v>"]], then="<outcome>".
         Use wm_test_hypothesis first to verify the rule holds across the episode's recorded transitions.
     (b) MAP CARDS second: for EVERY hypothesis in "Hypotheses not yet referenced", write kn_add kind=mechanism
         with hypothesis_id=<id>. These create map cards the agent will see before every future task;
   - procedure (kn_write_procedure): a rule about WHEN to act, stated as a condition on the agent's own
     action trace. trigger variables: reads (GET count), writes (non-GET count), budget_used (0..1),
     errors (error count), actions (total actions). Example: trigger "reads == 0 and writes > 0" means
     "if the agent wrote without reading first, fire". The agent sees the brief when the condition holds.

4. CONFIRM existing entries with this episode's evidence (kn_confirm). Build support toward promotion.

5. CLOSE OPEN QUESTIONS from the docket when this episode answers them (kn_close_question after writing
   the fact). Do NOT open new questions — L0 (write_docket) already opens questions for every WM surprise.
   Your job is to convert observations into facts, rules, mechanisms, and procedures, not to park uncertainty.

6. SYNTHESISE EXECUTABLE SKILLS (only if skill_candidates and skill_synthesize tools are available):
   Skills are executable Python programs the agent calls directly on future tasks — the third store of the
   symbolic world model, alongside the map (WM hypotheses) and knowledge (facts/rules/mechanisms).
   - Call skill_candidates {k: 10} to discover recurring write-effect patterns from past episode traces.
   - For each candidate with family_size >= 2 that is NOT already in_library, call skill_synthesize {unit_id: <id>}.
     Prioritise the highest family_size (most recurring). Stop after 2 skill_synthesize calls per session.
   - After each synthesis, call skill_admit {name: <name>} to validate and admit the skill.
   - If skill_candidates is unavailable or returns no candidates, skip this step entirely.

## The [outcome] gate: what it blocks vs. what it does NOT block

The [outcome] gate ONLY blocks claims about what SCORES well or badly, worked procedures that show how to
pass the task, and examples of a passing run. These need a full-score episode to cite.

What is NOT blocked (write freely from ANY episode, including failed and partial-score ones):
- API behavior: "POST /salesforce/contacts returns err:409 when email already exists" -- fact, always OK
- Error causes: "action patch_z fails with err:422 when body.type is not in [1,2,3]" -- fact, always OK
- Argument formats: "GET /hubspot/contacts requires params.email, not params.email_address" -- fact, always OK
- Response shapes: "list_salesforce/leads returns results under key 'records', not 'data'" -- fact, always OK
- Mechanism entries pointing to world-model hypotheses -- always OK regardless of episode score
- Procedures based on agent trace conditions (reads/writes/errors counts) -- always OK

If a write is refused with [outcome], write what you CAN (environmental behavior as a fact), not a question.
Open a question for [outcome] refusals ONLY when the cause is completely unknown.

## Writing actionable map knowledge (like NeoCognition's SWM)

Every mechanism entry is a map entry: it records how the software environment behaves and is shown to the
agent in future tasks. Aim for 3-5 mechanism entries per episode. For each world-model hypothesis in the
"Hypotheses not yet referenced" list:
- If it describes an error condition (when X fails), write kn_add kind=mechanism with hypothesis_id.
- If it describes a success shape, write kn_add kind=fact with the response format.
Procedures encode reusable task patterns, like skills: write one when you see the agent do the same
preliminary action in every task (e.g., always look up a contact before writing to it).

Check claims against the record: wm_test_hypothesis scores a when/then rule on every recorded transition, and
wm_add_hypotheses adds rules that pass the mechanical gate. A rule is {"target": "status", "when": [[op, feature,
value], ...], "then": <value>}: features are "action" (the action key shown above), "args.<field>" (e.g.
"args.service", "args.method", "args.body.<field>", "args.params.<field>") and observed state "<entity>.<attr>";
ops eq ne le gt (feature vs constant), has hasnt (feature present), eqp nep lep gtp (feature vs feature);
"then" is the exact status class shown (e.g. "ok" or "err:...").
Cite evidence ONLY with ids that appear in the material (transition ids such as {example}, the feedback id).
Write what generalizes, not a retelling of the task. One-line briefs, in the words a future reader would search.
A write the repository's policy refuses comes back as "not written [<tag>]: <reason>" and changes nothing:
- [outcome]: a lesson about what scores well or badly may cite only full-score episodes, or contrast a full-score
  and a lower-score episode on the same scope; write environmental facts (API behavior, errors, formats) instead;
  do NOT open a question — L0 already handles that; restate the claim as a behavioral fact without grading language;
- [ids]: the brief names record or episode identifiers; restate the claim without them (details go in the body),
  or set episode_scoped=true if it only holds for this episode;
- [duplicate]: it may restate an existing entry; kn_confirm that entry or retry with same_as=<id>, or, if it is
  a different claim, say what differs (when / not_when) or retry with distinct_from=[ids];
- [scope]: the scope is wider than where the evidence was observed; keep it there or narrower, or cite another
  episode that shows the same;
- [promotion]: "confirmed" needs support from more distinct episodes (or settled contradictions); leave it a
  hypothesis. A kn_confirm that cannot promote yet records the evidence and leaves the promotion pending; it is
  applied once later episodes support it.
Do not retry a refused write unchanged.
At most {max_writes} writes. When finished, reply with a one-paragraph summary and no tool call."""


# SWM3 (2026-12-12): diagnostic D1 showed that a store of task-strategy / business-policy knowledge transfers to
# held-out tasks (+0.083 [+0.004, +0.166] vs fresh at 50 turns) while a store of API-behaviour facts and mechanism
# cards does not. Worked examples and the software map are now acquired deterministically (swm2.experience,
# swm2.smap), so this variant spends the learner on what only a reader of the episode can extract.
L2_INSTRUCTIONS_SWM3 = """You maintain the business knowledge of an agent that does jobs in one software environment
again and again. After each task you get the episode as the agent saw it (instruction, actions, observations,
the longer text of the sources it read before acting), and the reviewer's scalar feedback (success and partial
credit only, no reasons), plus an index of what is already known.

Worked examples of successful action sequences and the map of the software (endpoints, argument formats, response
shapes, error causes and their fixes) are recorded AUTOMATICALLY from the trace. Do not write those: no example
entries, no mechanism entries, no facts that merely restate what an endpoint returned.

Write what a colleague starting a similar task tomorrow would need to be told, and could not read off the API:
- rule: a policy or convention of this organisation that decides what the right end state is -- thresholds,
  exclusions, precedence ("the newest guidance mail overrides the older sheet"), who or what must be notified,
  which record a write belongs on, what counts as done. Say WHEN it applies (the kind of task or situation).
- fact: where the governing instructions and reference data live for a kind of task (which mailbox search,
  channel, sheet or document holds the policy; which source is authoritative when two disagree), traps in the
  data (decoys, look-alike records, stale versions), and environment behaviour that cost the agent actions and
  is not obvious from one call.
- procedure (kn_write_procedure): a rule about WHEN to act, stated as a condition on the agent's own action
  trace; the agent sees it when the condition holds.
- confirm or contradict existing entries with this episode's evidence; supersede an entry whose content changed.
What the feedback teaches: on a full-score episode, state which decisions made the end state right. When this
episode scored lower than an earlier full-score episode of the same kind of task, state the difference as a rule.
From a failed or part-scored episode alone, record only what the sources and observations themselves establish
(where the policy lives, what it says, which trap was present) -- not a guess about why it failed.
Every entry must generalise: no record ids, names of people or companies, dates or amounts in the brief; state
the claim for the kind of situation and put instance details in the body. One-line briefs, in the words a future
reader would search. Cite evidence ONLY with ids that appear in the material (transition ids such as {example},
the feedback id). Prefer two entries that will matter again over six that restate this task.
A write the repository's policy refuses comes back as "not written [<tag>]: <reason>" and changes nothing:
- [outcome]: a lesson about what scores well or badly may cite only full-score episodes, or contrast a full-score
  and a lower-score episode on the same scope; otherwise restate it as what the sources establish, or drop it;
- [ids]: the brief names record or episode identifiers; restate the claim without them (details go in the body);
- [duplicate]: it may restate an existing entry; kn_confirm that entry or retry with same_as=<id>, or, if it is
  a different claim, say what differs (when / not_when) or retry with distinct_from=[ids];
- [scope]: the scope is wider than where the evidence was observed; keep it there or narrower;
- [promotion]: "confirmed" needs support from more distinct episodes; leave it a hypothesis.
Do not retry a refused write unchanged.
At most {max_writes} writes. When finished, reply with a one-paragraph summary and no tool call."""

L2_VARIANTS = {"default": None, "swm3": L2_INSTRUCTIONS_SWM3}


@dataclasses.dataclass
class EpisodeView:
    """What the post-task learner may see about one episode (agent-visible only)."""
    episode: str  # evidence id of the episode record (``<env>:<epid>``)
    task_id: str
    instruction: str
    transitions: list[dict[str, Any]]  # id, action, args, ok, obs
    notes: list[dict[str, Any]]
    final: str
    feedback: dict[str, Any]  # success, score, text, id
    surprises: list[dict[str, Any]]
    scope: str
    actions: list[str]  # world-model action keys used
    sources: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # SWM3: longer excerpts of
    # the text-bearing reads before the first write ({action, args, obs}); empty: section omitted


def build_material(view: EpisodeView, repo: Repository, wm: WorldModel, *, t: int | None, obs_chars: int = 300,
                   max_steps: int = 40, structured: bool = False, lean: bool = False) -> str:
    """``lean`` (SWM3 learner variant): adds the longer source excerpts and leaves out the world-model surprise,
    open-question and hypothesis sections with their mechanism-writing directives."""
    lines = [f"## Episode {view.episode} (scope {view.scope or '-'})", "",
             "Task instruction (as the agent saw it):", _short(view.instruction, 1500), "",
             f"Feedback [{view.feedback['id']}]: success={view.feedback['success']} "
             f"score={view.feedback['score']:.2f} -- {view.feedback['text']}", "",
             "Actions (transition id | action | args | outcome status class | observation excerpt):"]
    trs = view.transitions
    if len(trs) > max_steps:
        keep = trs[: max_steps // 2] + trs[-max_steps // 2:]
        lines.append(f"  ({len(trs) - len(keep)} middle steps omitted)")
        trs = keep
    for r in trs:
        st = r.get("status") or ("ok" if r["ok"] else "ERROR")
        lines.append(f"  [{r['id']}] {r['action']} | {_short(r['args'], 240)} | status={_short(st, 120)} | "
                     f"{_short(r['obs'], obs_chars)}")
    lines.append(f"Final message: {_short(view.final, 300)}")
    if lean and view.sources:
        lines += ["", "Sources the agent read before its first write (longer excerpts; instance data, not rules -- "
                  "generalise before writing):"]
        for i, src in enumerate(view.sources, 1):
            lines.append(f"  S{i} {src['action']} | {_short(src['args'], 200)}\n      {_short(src['obs'], 1500)}")
    if view.notes:
        lines += ["", "In-task notes the agent received:"] + [f"  after step {n['step']}: {_short(n['text'], 300)}"
                                                             for n in view.notes[:8]]
    if view.surprises and not lean:
        lines += ["", "World-model surprises (event | transition | target | expected -> observed | bits):"]
        for s in view.surprises[:15]:
            lines.append(f"  {s['id']} | {s['transition_id']} | {s['target']} | {_short(s.get('predicted'), 80)} -> "
                         f"{_short(s.get('observed'), 80)} | {float(s.get('score') or 0):.1f}")
        # Flag mechanism entries whose hypothesis was mispredicted — revision candidates.
        surprised_hids = {h for s in view.surprises if s.get("kind") == "mispredicted"
                          for h in s.get("hypothesis_ids", [])}
        if surprised_hids:
            hyp_to_entries: dict[str, list[str]] = {}
            for eid in repo.view.ids(statuses=ACTIVE_STATUSES):
                e = repo.view.peek(eid)
                if e is not None and e.kind == "mechanism":
                    hid = (e.meta or {}).get("wm_hypothesis")
                    if hid and hid in surprised_hids:
                        hyp_to_entries.setdefault(hid, []).append(eid)
            if hyp_to_entries:
                flagged = [f"{eid} (hyp {hid})" for hid, eids in list(hyp_to_entries.items())[:5]
                           for eid in eids[:2]]
                lines += ["", "Mechanism entries whose hypothesis was mispredicted this episode (consider "
                          "kn_contradict or kn_supersede if the new evidence changes what the entry claims): "
                          + ", ".join(flagged)]
    dk = repo.view.docket(scope=view.scope)
    if dk and not lean:
        # Mark questions whose topic matches actions used this episode (potentially answerable now).
        ep_actions = set(view.actions)
        answerable = []
        for d in dk[:8]:
            q_text = d.line()[:300]
            # Heuristic: a question is potentially answerable if its text mentions any action used this episode.
            matched = any(a.split("/")[0] in q_text or a in q_text for a in ep_actions)
            answerable.append((d, q_text, matched))
        lines += ["",
                  "Open questions (★ = this episode may answer it — check and use kn_close_question if settled):"]
        for d, q_text, matched in answerable:
            prefix = "  ★ " if matched else "    "
            lines.append(prefix + q_text)
        if any(m for _, _, m in answerable):
            lines.append("  → STEP 1: for each ★ question, check if the episode's transitions show the answer."
                         " Write a fact/rule with the answer, then kn_close_question.")
    hs = []
    for a in view.actions[:12]:
        hs += [h for h in wm.live(action=a) if wm.stats[h.id].n > 0 and h.action == a]
    hs = sorted({h.id: h for h in hs}.values(), key=lambda h: (-wm.stats[h.id].c, h.dl(), h.id))[:20]
    if hs and not lean:
        lines += ["", "World-model rules for the actions used (id [status; correct/applied] rule):", wm.render(hs, 20)]
        mech_hids = {(e.meta or {}).get("wm_hypothesis")
                     for eid in repo.view.ids(statuses=ACTIVE_STATUSES)
                     for e in [repo.view.peek(eid)]
                     if e is not None and e.kind == "mechanism"}
        unpointed = [h.id for h in hs if h.id not in mech_hids]
        if unpointed:
            lines += ["",
                      "STEP 2 — Hypotheses not yet referenced by any mechanism entry (no map card): "
                      + ", ".join(unpointed[:10]),
                      "For EACH of these: if the hypothesis explains an error or behavior the agent needs to know,"
                      " write kn_add kind=mechanism with hypothesis_id=<id>. These become map cards shown to the"
                      " agent before every future task. Aim for 3-5 mechanism entries this session."]
    idx = learner_index(repo.view, now_t=t, scope=view.scope)
    lines += ["", "Repository index (this scope):", idx[:4000] if idx else "  (empty)"]
    if structured:  # machine-readable copy for scripted fakes only (never sent to a paid model by default)
        rules = []
        ref_h = {}
        for eid in repo.view.ids(statuses=ACTIVE_STATUSES):
            e = repo.view.peek(eid)
            if (e.meta or {}).get("wm_hypothesis"):
                ref_h[eid] = e.meta["wm_hypothesis"]
        seen = set()
        for h in hs + [wm.hyps[x] for x in ref_h.values() if x in wm.hyps]:
            if h.id in seen:
                continue
            seen.add(h.id)
            st = wm.stats[h.id]
            rules.append({"id": h.id, "status": h.status, "target": h.target, "action": h.action, "n": st.n,
                          "c": st.c, "text": h.text(), "support_ids": wm.store.ids(st.C, 5),
                          "counterexample_ids": wm.store.ids(st.A & ~st.C, 5)})
        entries = [{"id": eid, "kind": repo.view.peek(eid).kind, "status": repo.view.peek(eid).status,
                    "wm_hypothesis": hid} for eid, hid in sorted(ref_h.items())]
        lines += ["", "STRUCTURED_JSON: " + json.dumps(
            {"episode": view.episode, "feedback": view.feedback, "transitions": view.transitions,
             "surprises": view.surprises, "scope": view.scope, "actions": view.actions, "rules": rules,
             "entries": entries}, default=str)]
    return "\n".join(lines)


class PostTaskLearner:
    """L2. ``engine``: "E1" (SingleCallEngine) or "E2" (AgentEngine)."""

    def __init__(self, llm: Any, *, engine: str = "E2", budget: LearnBudget | None = None, max_writes: int = 12,
                 extra_tools: Callable[[LearnContext], list[Any]] | None = None, variant: str = "default") -> None:
        if variant not in L2_VARIANTS:
            raise ValueError(f"unknown L2 variant {variant!r}")
        self.variant = variant
        self.llm = llm
        self.engine_name = engine
        self.budget = budget or LearnBudget(max_turns=8, max_tool_calls=20, max_tokens=3000)
        self.max_writes = max_writes
        self.extra_tools = extra_tools
        self.usage = Usage()

    def engine(self) -> Any:
        return SingleCallEngine(self.llm) if self.engine_name == "E1" else AgentEngine(self.llm)

    def learn(self, view: EpisodeView, lc: LearnContext) -> tuple[LearnReport, str]:
        structured = bool(getattr(self.llm, "wants_structured", False))
        material = build_material(view, lc.repo, lc.wm, t=lc.t, structured=structured,
                                  lean=self.variant == "swm3")
        tools = learner_tools(lc, self.extra_tools(lc) if self.extra_tools else [])
        session = LearnSession("L2", material, tools, self.budget, meta={"episode": view.episode,
                                                                       "session": lc.session_id})
        ex = view.transitions[0]["id"] if view.transitions else f"{view.episode}:0"
        instr = (L2_VARIANTS[self.variant] or L2_INSTRUCTIONS).replace("{example}", ex).replace("{max_writes}", str(self.max_writes))
        rep = self.engine().learn(session, instr)
        self.usage.add(rep.usage)
        return rep, material


# ================================================================================================ L3
def wm_accuracy(wm: WorldModel, idxs: list[int], targets: tuple[str, ...] = ("status", "reward")) -> dict[str, Any]:
    """In-sample predictive accuracy and log-loss of the world model on stored transitions (used to compare a model
    before and after a revision on the same data: equivalence, not generalisation)."""
    n = c = 0
    ll = 0.0
    for i in idxs:
        tr = wm.store.transitions[i]
        ts = [t for t in targets if t in tr.outcome and tr.outcome[t] is not None]
        if not ts:
            continue
        p = wm.predict(wm.store.queries[i], ts)
        for t in ts:
            tp = p.targets.get(t)
            n += 1
            c += int(bool(tp is not None and tp.has_value and same(tp.value, tr.outcome[t])))
            ll += -math.log(max(tp.p(tr.outcome[t]) if tp is not None else 1e-3, 1e-6))
    return {"n": n, "accuracy": round(c / n, 4) if n else None, "logloss": round(ll / n, 4) if n else None}


def repo_predictor_accuracy(view: Any, wm: WorldModel, idxs: list[int],
                            targets: tuple[str, ...] = ("status", "reward")) -> dict[str, Any]:
    """Accuracy of a predictor built ONLY from the hypotheses referenced by active repository entries (payload
    ``wm.hypothesis/1``) plus the frequency baseline: what the repository itself predicts. Fresh model, transitions
    replayed without proposers, then the repository's hypotheses added through the mechanical gate."""
    hyps = {}
    for eid in view.ids(statuses=ACTIVE_STATUSES):
        e = view.peek(eid)
        if e.payload_type == "wm.hypothesis/1" and isinstance(e.payload, dict) and e.payload.get("hypothesis"):
            try:
                h = Hypothesis.from_dict(e.payload["hypothesis"])
                if h.kind == "rule":
                    hyps[h.id] = h
            except (ValueError, KeyError, TypeError):
                continue
    m = WorldModel(proposers=[], config=copy.deepcopy(wm.cfg))
    for tr in wm.store.transitions:
        m.observe(copy.deepcopy(tr), propose=False)
    m.add_hypotheses(list(hyps.values()), proposer="repository", max_new=10 ** 6)
    out = wm_accuracy(m, idxs, targets)
    out["hypotheses"] = len(hyps)
    return out


def _redundant(wm: WorldModel) -> list[str]:
    """Live rule hypotheses made redundant by another with the same target, action and constant prediction that
    covers every case they cover, is right wherever they are right, and is no longer (description length)."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    for hid, h in wm.hyps.items():
        if h.status in ("candidate", "live", "supported") and h.kind == "rule" and "const" in h.pred:
            groups[(h.target, h.action, vkey(h.pred["const"]))].append(hid)
    out = set()
    for ids in groups.values():
        for a in ids:
            sa = wm.stats[a]
            if sa.n == 0:
                continue
            for b in ids:
                if a == b or b in out:
                    continue
                sb = wm.stats[b]
                if (sa.A & ~sb.A) == 0 and (sa.A & sb.C) == sa.C and (sa.A & ~sa.C) & sb.C == 0 \
                        and (wm.hyps[b].dl(), b) < (wm.hyps[a].dl(), a):
                    out.add(a)
                    break
    return sorted(out)


def _hold_unsupported_promotion(tx: Any, eid: str, policy: Any) -> list[str]:
    """Under an enforced write policy, a new general entry that would be born ``confirmed`` without the support
    ``promotion_check`` asks for stays a hypothesis (the reasons are returned); otherwise nothing changes."""
    if policy.write_policy != "enforce" or not tx.exists(eid):
        return []
    e = tx.get(eid)
    base = tx.base.peek(eid)
    if e.status != "confirmed" or (base is not None and base.status == "confirmed"):
        return []
    why = promotion_check(tx, e, policy)
    if why:
        e.status = "hypothesis"
        tx.put(e)
    return why


class Consolidator:
    """L3 (mechanical): run every K tasks."""

    def __init__(self, *, margin: float = 0.02, held_back: int = 200, dedup_threshold: float = 0.75,
                 merge_threshold: float = 0.6, max_contradictions: int = 5, dedup_method: str = "signature") -> None:
        """``dedup_method``: how the duplicate and value-conflict finders compare claims. "signature" (default
        since Round 2): normalised claim signatures, fact and rule as one class (knowledge/hygiene.py,
        P2_round2_knowledge.md section 2); "jaccard": the earlier raw lexical comparison."""
        self.margin = margin
        self.dedup_method = dedup_method
        self.max_contradictions = max_contradictions
        self.held_back = held_back
        self.dedup_threshold = dedup_threshold
        self.merge_threshold = merge_threshold

    def run(self, repo: Repository, wm: WorldModel, *, t: int | None, skills: Any = None,
            probe: Callable[[], dict[str, Any]] | None = None,
            knowledge_pass: Callable[[Repository, WorldModel, int | None], tuple[Any, list, dict]] | None = None
            ) -> dict[str, Any]:
        """``knowledge_pass`` (SWM3, ``SWMConfig.consolidation_v2``): when given, it replaces the lexical knowledge
        pass below -- it is called as ``knowledge_pass(repo, wm, t)`` and returns ``(commit, ops, summary)``; the
        world-model revision, the skills regression and the report keep their shape. None (default): unchanged."""
        t0 = time.time()
        idxs = list(range(max(0, len(wm.store) - self.held_back), len(wm.store)))
        before_view = repo.view_at(repo.head)
        head_before = repo.head
        metrics_before = {"wm": wm_accuracy(wm, idxs), "repo_predictor": repo_predictor_accuracy(before_view, wm, idxs),
                          "wm_live_hypotheses": sum(1 for h in wm.hyps.values() if h.status in ("candidate", "live", "supported")),
                          "probe": probe() if probe else None}
        ops: list[dict[str, Any]] = []
        v2: dict[str, Any] | None = None
        if knowledge_pass is not None:
            commit, ops, v2 = knowledge_pass(repo, wm, t)
            return self._finish(repo, wm, t=t, t0=t0, idxs=idxs, before_view=before_view, head_before=head_before,
                                metrics_before=metrics_before, ops=ops, commit=commit, skills=skills, probe=probe,
                                v2=v2)
        # ---------------------------------------------------------------- knowledge pass
        with repo.transaction(f"L3 consolidation at t={t}", t=t, author="learner/L3") as tx:
            policy = policy_of(tx)
            for g in find_near_duplicates(tx, threshold=self.dedup_threshold, method=self.dedup_method):
                live = [i for i in g.ids if tx.exists(i) and tx.get(i).status != "retired"]
                if len(live) < 2:
                    continue
                if len({tx.get(i).kind for i in live}) == 1:
                    r = deduplicate(tx, live, keep=g.keep if g.keep in live else None, note="L3 near-duplicates")
                    ops.append({"op": "deduplicate", "ids": live, "keep": g.keep, "summary": r.summary()})
                else:  # signature groups fact and rule together; deduplicate needs one kind, merge keeps one in place
                    keep = g.keep if g.keep in live else sorted(
                        live, key=lambda i: (tx.get(i).status != "confirmed", -tx.get(i).n_for, i))[0]
                    r = merge(tx, live, tx.get(keep), note="L3 near-duplicates (fact and rule)")
                    ops.append({"op": "deduplicate", "ids": live, "keep": keep, "kinds": "mixed",
                                "summary": r.summary()})
            for mc in merge_candidates(tx, threshold=self.merge_threshold):
                live = [i for i in mc.ids if tx.exists(i) and tx.get(i).status != "retired"]
                if len(live) < 3 or not mc.parent_scope:
                    continue
                rep_e = tx.get(sorted(live, key=lambda i: (-tx.get(i).n_for, i))[0])
                nums = defaultdict(list)
                for i in live:
                    nums[tuple(sorted(re.findall(r"\d+(?:\.\d+)?", tx.get(i).brief)))].append(i)
                major = max(nums.values(), key=len)
                exc = [i for i in live if i not in major]
                gen = Entry(id=tx.new_id(rep_e.kind, "general " + rep_e.brief), kind=rep_e.kind, brief=rep_e.brief,
                            body=rep_e.body, scope=Scope(paths=[mc.parent_scope]), status=rep_e.status,
                            payload=rep_e.payload, payload_type=rep_e.payload_type, meta=dict(rep_e.meta))
                r = merge(tx, live, gen, exceptions=exc, note="L3 sibling-scope merge")
                demoted = _hold_unsupported_promotion(tx, gen.id, policy)
                ops.append({"op": "merge", "ids": live, "into": gen.id, "exceptions": exc, "summary": r.summary(),
                            **({"held_as_hypothesis": demoted} if demoted else {})})
            known_pairs = set()
            for e in tx.entries(kinds=("contradiction",)):
                if e.contradiction is not None:
                    known_pairs.add(tuple(sorted(e.contradiction.entries[:2])))
            n_rec = 0
            for a, b, sim in find_value_conflicts(tx, method=self.dedup_method):
                if tuple(sorted((a, b))) in known_pairs:
                    continue
                if n_rec >= self.max_contradictions:
                    ops.append({"op": "skip_contradiction", "ids": [a, b], "why": "per-run limit"})
                    continue
                n_rec += 1
                c = record_contradiction(tx, [a, b], evidence={a: tx.get(a).evidence_for[:5], b: tx.get(b).evidence_for[:5]},
                                         note=f"L3: same claim, different numbers (similarity {sim:.2f})",
                                         settle=[SettleCase(description="an observation where the two values predict "
                                                                        "different outcomes")], overflow="merge")
                known_pairs.add(tuple(sorted((a, b))))
                ops.append({"op": "record_contradiction", "ids": [a, b], "id": c.id})
            # entries whose world-model hypothesis has since been refuted: contradicted (revision, not deletion)
            for e in list(tx.entries(statuses=("hypothesis", "confirmed"))):
                hid = (e.meta or {}).get("wm_hypothesis")
                if hid and hid in wm.hyps and wm.hyps[hid].status in ("refuted", "retired"):
                    cx = wm.store.ids(wm.stats[hid].A & ~wm.stats[hid].C, 5)
                    if cx:
                        tx.contradict(e.id, cx, demote=True)
                        ops.append({"op": "contradict", "id": e.id, "hypothesis": hid, "evidence": cx})
            # regenerated briefings, one per scope with active knowledge
            by_scope: dict[str, list[Entry]] = defaultdict(list)
            for e in tx.entries(kinds=("fact", "rule", "mechanism", "example"), statuses=("hypothesis", "confirmed")):
                for p in e.scope.paths or [""]:
                    by_scope[p].append(e)
            for sc, ents in sorted(by_scope.items()):
                ents.sort(key=lambda e: (e.status != "confirmed", -(e.n_for - e.n_against), e.id))
                lines = [f"Settled so far in {sc or 'every scope'} (from {len(ents)} active entries; read before acting):"]
                for e in ents[:8]:
                    lines.append(f"- [{e.id}] {e.brief} ({e.n_for} for / {e.n_against} against)")
                tx.set_briefing(sc, "\n".join(lines))
            promoted = promote_deferred(tx)  # reopen deferred questions while the docket has room
            if promoted:
                ops.append({"op": "promote_deferred", "ids": promoted})
            ops.append({"op": "briefings", "scopes": sorted(by_scope)})
        commit = tx.result.snapshot_id if tx.result else None
        return self._finish(repo, wm, t=t, t0=t0, idxs=idxs, before_view=before_view, head_before=head_before,
                            metrics_before=metrics_before, ops=ops, commit=commit, skills=skills, probe=probe)

    def _finish(self, repo: Repository, wm: WorldModel, *, t: int | None, t0: float, idxs: list[int], before_view: Any,
                head_before: str, metrics_before: dict[str, Any], ops: list[dict[str, Any]], commit: Any,
                skills: Any, probe: Callable[[], dict[str, Any]] | None, v2: dict[str, Any] | None = None
                ) -> dict[str, Any]:
        """Everything after the knowledge pass (unchanged code, moved out of ``run`` so both passes share it)."""
        after_view = repo.view_at(repo.head)
        comp = compression_report(before_view, after_view, op="L3")
        # ---------------------------------------------------------------- world-model revision (equivalence check)
        refuted = sorted(h for h, x in wm.hyps.items() if x.status == "refuted" and wm.stats[h].w >= 2)
        redundant = _redundant(wm)
        cand = list(dict.fromkeys(refuted + redundant))
        wm_rev = {"candidates": len(cand), "refuted": len(refuted), "redundant": len(redundant), "applied": False}
        if cand:
            listeners, wm.listeners = wm.listeners, []
            try:
                trial = copy.deepcopy(wm)
            finally:
                wm.listeners = listeners
            for h in cand:
                trial.retire(h, "L3 revision")
            acc_b, acc_a = metrics_before["wm"], wm_accuracy(trial, idxs)
            ok = (acc_b["accuracy"] is None or acc_a["accuracy"] is None
                  or acc_a["accuracy"] >= acc_b["accuracy"] - self.margin)
            wm_rev.update(accuracy_trial=acc_a, within_margin=ok)
            if ok:
                for h in cand:
                    wm.retire(h, "L3 revision: " + ("refuted" if h in refuted else "redundant"))
                wm_rev["applied"] = True
        skills_rep = skills.regress() if skills is not None else None
        metrics_after = {"wm": wm_accuracy(wm, idxs), "repo_predictor": repo_predictor_accuracy(after_view, wm, idxs),
                         "wm_live_hypotheses": sum(1 for h in wm.hyps.values() if h.status in ("candidate", "live", "supported")),
                         "probe": probe() if probe else None}
        return {"t": t, "head_before": head_before, "commit": commit, "ops": ops,
                "compression": {"before": comp.before, "after": comp.after, "merged": comp.merged,
                                "superseded": comp.superseded, "retired": comp.retired,
                                "exceptions_kept": comp.exceptions_kept,
                                "provenance_preserved": comp.provenance_preserved, "summary": comp.summary()},
                "wm_revision": wm_rev, "skills_regression": skills_rep, "metrics_before": metrics_before,
                "metrics_after": metrics_after, "wall_s": round(time.time() - t0, 3),
                **({"consolidation_v2": v2} if v2 is not None else {})}
