"""The continual learner: turns an episode (+ feedback, when the benchmark gives any) into SWM edits.

Update schedule (configurable, measured in experiments):
  * ``map`` updates are mostly LLM-free: action call/error counts, argument formats observed, error
    strings; one cheap LLM call per *novel* action or *unexpected* error summarises it (batched per episode).
  * ``knowledge`` updates: one LLM call per episode, given the episode summary, the outcome/feedback, the
    surprises and the CURRENT relevant rules. The model must return *edits* (add / revise / merge /
    retire / support / contradict) against existing rule ids -- the store is compressive by construction:
    a new observation explained by an existing rule strengthens it instead of adding a note.
  * ``skills``: after a successful episode, one LLM call proposes at most N new or revised skills
    abstracted from the trajectory (parameterised, with require/check pre/postconditions); proposals are
    statically validated and, when the adapter allows a safe dry run, executed; failures in later use
    demote / trigger revision.
  * ``consolidate`` (every K episodes): one LLM call over all active rules to merge duplicates, generalise
    families of specific rules into one parameterised rule, and retire rules contradicted by evidence.

Every edit is recorded in the SWM changelog with the episode id and the model's stated reason.
Validation is evidence-based, not trust-based: a rule's status moves hypothesis -> supported only after it
was applied in later episodes that passed (support), and is refuted/revised after episodes that failed
while following it (contradict).
"""
from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from .agent import Episode
from .llm import LLMClient, Usage, extract_json
from .skills import SkillValidationError, validate_skill_source
from .store import RULE_KINDS, SWM, MapEntry, Rule, Skill


@dataclasses.dataclass
class Outcome:
    """What the benchmark tells the learner after an episode. ``success`` may be None (no feedback)."""

    success: bool | None
    score: float | None = None
    feedback: str = ""  # textual feedback (mentor / reviewer / customer), if the protocol provides it


@dataclasses.dataclass
class LearnerConfig:
    learn_map: bool = True
    learn_rules: bool = True
    learn_skills: bool = True
    max_new_skills: int = 2
    consolidate_every: int = 10
    rule_context_k: int = 25
    max_rules_active: int = 60  # pressure toward compression; consolidation triggered above this
    skill_min_actions: int = 2  # don't make skills out of 1-action trajectories
    domain_scoped: bool = False  # tag new rules/skills with task.domain (retention experiments)
    # Skill admission (Team J / ASI): replay a new skill in a FRESH copy of its source task (no grader, no LLM) and
    # admit it only if it runs, passes its own postconditions, and makes no state change the successful episode did
    # not make. Requires the harness to supply a replay function (Learner.replay_fn).
    replay_gate: bool = False
    # Synthesise only when a second successful episode with overlapping actions exists (>= this Jaccard); 0 = off.
    skill_pair_jaccard: float = 0.0


RULE_PROMPT = """You maintain a SYMBOLIC WORLD MODEL of a job: a small set of explicit, general rules that explain how
this environment and this business work (policies, how work is judged, conventions, facts, causal effects,
exceptions). You just observed one episode. Update the rule set with EDITS so it explains everything observed so far
with as FEW, as GENERAL rules as possible. Do not write a diary; write mechanisms.

Guidelines
- Prefer revising/generalising an existing rule over adding a new one. If several rules are instances of one
  mechanism, merge them into one parameterised rule ("X requires Y when Z") and retire the instances.
- A rule must be checkable: say WHEN it applies and THEN what must happen / what will happen.
- Only state what the evidence supports. Mark uncertain explanations as kind "causal" hypotheses with low confidence.
- If the episode FAILED, find the most likely general cause (a missed policy, a wrong assumption about the software,
  a judging criterion) and encode it. If it PASSED, mark the rules that were followed as supported.
- If an existing rule was followed and the episode failed because of it, "contradict" it and revise or retire it.
- Do not encode facts specific to this single task instance (ids, names, amounts) unless they are stable facts
  of the world (e.g. a recurring vendor's requirement).
- If OUTCOME is unknown, only record software/environment facts that the observations themselves prove.
- Do not write rules about your own skills (skill__* calls); skill failures are repaired separately.

CURRENT RULES (id | kind | status | confidence | text):
{rules}

EPISODE:
{episode}

SURPRISES (observations that contradicted expectations): {surprises}
OUTCOME: {outcome}
FEEDBACK: {feedback}

Return JSON: {{"analysis": "<2-4 sentences: what general mechanism explains this outcome>",
 "edits": [
  {{"op": "add", "kind": one of {kinds}, "statement": "...", "when": "...", "then": "...", "tags": ["..."], "confidence": 0.0-1.0}},
  {{"op": "revise", "id": "R0007", "statement": "...", "when": "...", "then": "...", "tags": [...], "confidence": ...}},
  {{"op": "merge", "ids": ["R0003","R0009"], "statement": "...", "when": "...", "then": "...", "kind": "...", "tags": [...]}},
  {{"op": "retire", "id": "R0004", "reason": "..."}},
  {{"op": "support", "id": "R0002"}},
  {{"op": "contradict", "id": "R0005", "reason": "..."}}
 ]}}
Return at most 6 edits. Return {{"analysis": "...", "edits": []}} if nothing general was learned."""

MAP_PROMPT = """You are building a MAP of a software environment: for each action (tool), what it does, argument formats,
effects on state, preconditions, error modes (with the cause and the fix), and data-flow (which other action's output
provides an argument). Update the map entries below using ONLY what these observations prove.

CURRENT ENTRIES for the actions involved:
{entries}

OBSERVED CALLS (action, args, ok/error, observation excerpt):
{calls}

Return JSON {{"entries": [{{"action": "...", "summary": "...", "args": {{"arg": "format / valid values"}}, "returns": "...",
 "effects": ["..."], "preconditions": ["..."], "errors": [{{"pattern": "<short substring of the error text>", "cause": "...",
 "fix": "..."}}], "depends_on": ["other_action.field -> arg"]}}]}}. Include only actions whose entry should change; keep
each field short; merge with existing content rather than dropping it."""

SKILL_PROMPT = """You turn a successful episode into reusable EXECUTABLE SKILLS: Python functions that perform a recurring unit
of work with the environment's actions, so next time it takes one call instead of many reasoning steps.

Restricted dialect (enforced): exactly one top-level `def`; no imports, no dunder attributes, no classes.
Available inside the function: call(action_name, **kwargs) -> parsed JSON (dict/list) or text, raises ToolError on
error; require(cond, msg) for PRECONDITIONS (checked before acting); check(cond, msg) for POSTCONDITIONS (verify the
effect after acting); other existing skills by name; builtins len, range, str, int, float, dict, list, min, max,
sorted, any, all, enumerate, zip, isinstance, round, sum, abs, set, tuple, bool, map, filter, reversed.
Parameterise everything instance-specific (ids, names, amounts). Encode the business rules that the knowledge base
says apply (as require/check or branches), and handle the known error modes. Keep each skill focused (one unit of
work), general, and short (< 40 lines). Do not duplicate an existing skill: revise it instead (same name).

ENVIRONMENT ACTIONS (name: description):
{actions}

EXISTING SKILLS:
{skills}

RELEVANT RULES:
{rules}

SUCCESSFUL EPISODE:
{episode}
{second}
Return JSON {{"skills": [{{"name": "snake_case_name", "params": {{"param": "type: description"}},
 "doc": "one line purpose. PRE: ... POST: ...", "preconditions": ["..."], "postconditions": ["..."],
 "code": "def snake_case_name(...):\\n    ...",
 "replay_args": {{"param": "the value that reproduces this skill's part of the SUCCESSFUL EPISODE"}}}}]}}
with at most {n} skills, or {{"skills": []}} if no reusable procedure (with >= 2 actions) appears. Each skill will be
tested by running it with replay_args on a fresh copy of that episode's starting state: it must succeed and must not
change anything the episode did not change."""

CONSOLIDATE_PROMPT = """You maintain a compact symbolic model of a job. Below are ALL active rules. Compress them: merge
duplicates and near-duplicates; replace families of specific rules with one general parameterised rule; retire rules that
are contradicted by their evidence counts or subsumed by others. Never drop a distinct mechanism or a rare exception that
still has supporting evidence -- keep exceptions as explicit rules. Preserve ids of rules you keep unchanged.

RULES (id | kind | status | conf | +evidence/-evidence | text):
{rules}

Return JSON {{"edits": [ {{"op": "merge", "ids": [...], "statement": "...", "when": "...", "then": "...", "kind": "...",
 "tags": [...]}}, {{"op": "retire", "id": "...", "reason": "..."}}, {{"op": "revise", "id": "...", "statement": "...",
 "when": "...", "then": "..."}} ]}}"""


class Learner:
    def __init__(self, llm: LLMClient, swm: SWM, config: LearnerConfig | None = None,
                 action_descriptions: dict[str, str] | None = None, action_key: Any = None) -> None:
        self.action_key = action_key or (lambda name, args: name)
        self.llm = llm
        self.swm = swm
        self.cfg = config or LearnerConfig()
        self.actions = action_descriptions or {}
        self.usage = Usage()
        self.log: list[dict[str, Any]] = []  # per-episode learning record (what was learned and why)
        # set per episode by the harness when cfg.replay_gate: (skill_sources, skill_name, args) -> SkillRun
        self.replay_fn: Any = None
        self.is_write: Any = lambda key: True  # which action keys change state (adapter-specific)
        self._successes: list[tuple[set[str], str]] = []  # (action keys, episode summary) of successful episodes

    # ------------------------------------------------------------------ public
    def learn(self, ep: Episode, outcome: Outcome) -> dict[str, Any]:
        rec: dict[str, Any] = {"episode": ep.task.id, "outcome": dataclasses.asdict(outcome), "edits": [],
                               "analysis": "", "cost_usd": 0.0}
        before = self.usage.cost_usd
        self.swm.episodes_seen.append(ep.task.id)
        self._update_skill_status(ep, outcome)
        if self.cfg.learn_map:
            self._learn_map(ep, rec)
        if self.cfg.learn_rules:
            self._learn_rules(ep, outcome, rec)
        if self.cfg.learn_skills and outcome.success:
            self._learn_skills(ep, rec)
        n = len(self.swm.episodes_seen)
        if self.cfg.learn_rules and (
            (self.cfg.consolidate_every and n % self.cfg.consolidate_every == 0)
            or len(self.swm.active_rules()) > self.cfg.max_rules_active
        ):
            self.consolidate(ep.task.id, rec)
        rec["cost_usd"] = self.usage.cost_usd - before
        rec["size"] = self.swm.size_stats()
        self.log.append(rec)
        return rec

    # ------------------------------------------------------------------ map
    def _learn_map(self, ep: Episode, rec: dict[str, Any]) -> None:
        calls: list[tuple[str, dict[str, Any], bool, str]] = []
        for s in ep.steps:
            if s.kind == "action":
                calls.append((self.action_key(s.name, s.args), s.args, s.ok, s.obs))
            elif s.kind == "skill":
                for a in getattr(s, "_actions", []):
                    calls.append((self.action_key(a["action"], a["args"]), a["args"], a["ok"],
                                  json.dumps(a["obs"], default=str)))
        if not calls:
            return
        novel: set[str] = set()
        for name, args, ok, obs in calls:  # LLM-free statistics
            m = self.swm.map.get(name)
            if m is None:
                m = MapEntry(action=name, summary=self.actions.get(name, "")[:200])
                self.swm.apply("add", "map", name, m, episode=ep.task.id, reason="first use")
                novel.add(name)
            m.n_calls += 1
            if not ok:
                m.n_errors += 1
                if not any(e.get("pattern", "") and e["pattern"].lower() in obs.lower() for e in m.errors):
                    novel.add(name)
            if ep.task.id not in m.evidence[-5:]:
                m.evidence = (m.evidence + [ep.task.id])[-20:]
        if not novel:
            return
        entries = {a: dataclasses.asdict(self.swm.map[a]) for a in novel}
        for e in entries.values():
            for k in ("n_calls", "n_errors", "evidence", "updated"):
                e.pop(k, None)
        call_txt = "\n".join(
            f"- {n}({json.dumps(a, default=str)[:200]}) -> {'ok' if ok else 'ERROR'}: {o[:300]}"
            for n, a, ok, o in calls if n in novel
        )[:12000]
        prompt = MAP_PROMPT.format(entries=json.dumps(entries, indent=0)[:8000], calls=call_txt)
        out = self._call(prompt, "learn_map", ep.task.id)
        for e in (out or {}).get("entries", []) if isinstance(out, dict) else []:
            name = e.get("action")
            if name not in self.swm.map:
                continue
            m = self.swm.map[name]
            new = dataclasses.replace(
                m,
                summary=str(e.get("summary") or m.summary)[:300],
                args={**m.args, **{str(k): str(v)[:150] for k, v in (e.get("args") or {}).items()}},
                returns=str(e.get("returns") or m.returns)[:300],
                effects=_merge_list(m.effects, e.get("effects"), 6),
                preconditions=_merge_list(m.preconditions, e.get("preconditions"), 6),
                errors=_merge_errors(m.errors, e.get("errors")),
                depends_on=_merge_list(m.depends_on, e.get("depends_on"), 6),
            )
            self.swm.apply("update", "map", name, new, episode=ep.task.id, reason="observed calls",
                           model=self.llm.alias)
            rec["edits"].append({"kind": "map", "op": "update", "id": name})

    # ------------------------------------------------------------------ rules
    def _rules_table(self, rules: list[Rule]) -> str:
        return "\n".join(
            f"{r.id} | {r.kind} | {r.status} | {r.confidence:.2f} | +{len(r.evidence_for)}/-{len(r.evidence_against)} | "
            f"{r.text()}" for r in rules
        ) or "(none yet)"

    def _learn_rules(self, ep: Episode, outcome: Outcome, rec: dict[str, Any]) -> None:
        domain = ep.task.domain if self.cfg.domain_scoped else None
        rules = self.swm.retrieve_rules(ep.task.instruction + " " + ep.task.context, k=self.cfg.rule_context_k,
                                        domain=domain)
        oc = "PASSED" if outcome.success else ("FAILED" if outcome.success is False else "UNKNOWN (no feedback)")
        if outcome.score is not None:
            oc += f" (score {outcome.score})"
        prompt = RULE_PROMPT.format(rules=self._rules_table(rules), episode=ep.summary_text()[:16000],
                                    surprises="; ".join(ep.surprises[:10]) or "none", outcome=oc,
                                    feedback=outcome.feedback[:3000] or "none", kinds=list(RULE_KINDS))
        out = self._call(prompt, "learn_rules", ep.task.id)
        if not isinstance(out, dict):
            return
        rec["analysis"] = str(out.get("analysis", ""))[:1000]
        self._apply_rule_edits(out.get("edits") or [], ep.task.id, ep.task.domain, rec, outcome)

    def _apply_rule_edits(self, edits: list[dict[str, Any]], episode: str, domain: str, rec: dict[str, Any],
                          outcome: Outcome | None = None) -> None:
        dom = domain if self.cfg.domain_scoped else ""
        for e in edits[:12]:
            op = e.get("op")
            try:
                if op == "add":
                    kind = e.get("kind") if e.get("kind") in RULE_KINDS else "policy"
                    rid = self.swm.new_rule_id()
                    ev_for = [episode] if outcome and outcome.success else []
                    r = Rule(id=rid, kind=kind, statement=str(e.get("statement", ""))[:500],
                             when=str(e.get("when", ""))[:300], then=str(e.get("then", ""))[:300],
                             tags=[str(t)[:40] for t in (e.get("tags") or [])][:8],
                             confidence=_clip(e.get("confidence", 0.5)), evidence_for=ev_for,
                             source_model=self.llm.alias, domain=dom)
                    if not r.statement:
                        continue
                    self.swm.apply("add", "rule", rid, r, episode=episode, reason=str(e.get("reason", "learned")),
                                   model=self.llm.alias)
                    rec["edits"].append({"kind": "rule", "op": "add", "id": rid, "text": r.text()})
                elif op == "revise" and e.get("id") in self.swm.rules:
                    old = self.swm.rules[e["id"]]
                    new = dataclasses.replace(
                        old, statement=str(e.get("statement") or old.statement)[:500],
                        when=str(e.get("when", old.when))[:300], then=str(e.get("then", old.then))[:300],
                        tags=[str(t)[:40] for t in (e.get("tags") or old.tags)][:8],
                        confidence=_clip(e.get("confidence", old.confidence)), version=old.version + 1,
                        status="hypothesis" if old.status == "refuted" else old.status)
                    self.swm.apply("update", "rule", old.id, new, episode=episode, reason="revised",
                                   model=self.llm.alias)
                    rec["edits"].append({"kind": "rule", "op": "revise", "id": old.id, "text": new.text()})
                elif op == "merge":
                    ids = [i for i in (e.get("ids") or []) if i in self.swm.rules]
                    if len(ids) < 2:
                        continue
                    rid = self.swm.new_rule_id()
                    olds = [self.swm.rules[i] for i in ids]
                    r = Rule(id=rid, kind=e.get("kind") if e.get("kind") in RULE_KINDS else olds[0].kind,
                             statement=str(e.get("statement", ""))[:500], when=str(e.get("when", ""))[:300],
                             then=str(e.get("then", ""))[:300],
                             tags=[str(t)[:40] for t in (e.get("tags") or [])][:8],
                             evidence_for=sorted({x for o in olds for x in o.evidence_for})[-30:],
                             evidence_against=sorted({x for o in olds for x in o.evidence_against})[-30:],
                             confidence=max(o.confidence for o in olds), supersedes=ids,
                             status="supported" if any(o.status == "supported" for o in olds) else "hypothesis",
                             source_model=self.llm.alias, domain=olds[0].domain if all(
                                 o.domain == olds[0].domain for o in olds) else "")
                    if not r.statement:
                        continue
                    self.swm.apply("add", "rule", rid, r, episode=episode, reason=f"merge of {ids}",
                                   model=self.llm.alias)
                    for i in ids:
                        self.swm.rules[i].superseded_by = rid
                        self.swm.apply("retire", "rule", i, None, episode=episode, reason=f"merged into {rid}",
                                       model=self.llm.alias)
                    rec["edits"].append({"kind": "rule", "op": "merge", "id": rid, "from": ids, "text": r.text()})
                elif op == "retire" and e.get("id") in self.swm.rules:
                    self.swm.apply("retire", "rule", e["id"], None, episode=episode,
                                   reason=str(e.get("reason", ""))[:300], model=self.llm.alias)
                    rec["edits"].append({"kind": "rule", "op": "retire", "id": e["id"]})
                elif op in ("support", "contradict") and e.get("id") in self.swm.rules:
                    r = self.swm.rules[e["id"]]
                    new = dataclasses.replace(r)
                    if op == "support":
                        new.evidence_for = (r.evidence_for + [episode])[-30:]
                        new.confidence = min(0.99, r.confidence + 0.1 * (1 - r.confidence) + 0.05)
                        if len(new.evidence_for) >= 2 and len(new.evidence_for) > 2 * len(new.evidence_against):
                            new.status = "supported"
                    else:
                        new.evidence_against = (r.evidence_against + [episode])[-30:]
                        new.confidence = max(0.01, r.confidence - 0.25)
                        if len(new.evidence_against) >= max(2, len(new.evidence_for)):
                            new.status = "refuted"
                    self.swm.apply("update", "rule", r.id, new, episode=episode, reason=op, model=self.llm.alias)
                    rec["edits"].append({"kind": "rule", "op": op, "id": r.id})
            except Exception as ex:  # a malformed edit must not crash learning
                rec.setdefault("edit_errors", []).append(f"{op}: {ex}")

    def consolidate(self, episode: str, rec: dict[str, Any] | None = None) -> None:
        rules = self.swm.active_rules()
        if len(rules) < 4:
            return
        prompt = CONSOLIDATE_PROMPT.format(rules=self._rules_table(rules))
        out = self._call(prompt, "consolidate", episode, max_tokens=8000)
        if isinstance(out, dict):
            r = rec if rec is not None else {"edits": []}
            self._apply_rule_edits(out.get("edits") or [], episode, "", r)
            r.setdefault("consolidated", True)

    # ------------------------------------------------------------------ skills
    def _update_skill_status(self, ep: Episode, outcome: Outcome) -> None:
        for s in ep.steps:
            if s.kind != "skill" or s.name not in self.swm.skills:
                continue
            sk = self.swm.skills[s.name]
            if s.ok and outcome.success and sk.status == "candidate" and sk.n_ok >= 1:
                self.swm.apply("update", "skill", sk.name, dataclasses.replace(sk, status="validated"),
                               episode=ep.task.id, reason="succeeded in a passing episode")
            elif not s.ok and sk.n_fail >= 3 and sk.n_fail > sk.n_ok:
                self.swm.apply("retire", "skill", sk.name, None, episode=ep.task.id,
                               reason=f"fails more than it succeeds: {sk.last_error[:200]}")

    def _learn_skills(self, ep: Episode, rec: dict[str, Any]) -> None:
        n_prim = sum(1 for s in ep.steps if s.kind == "action" and s.ok)
        if n_prim < self.cfg.skill_min_actions:
            return
        used = {s.name for s in ep.steps if s.kind == "action"}
        keys = {self.action_key(s.name, s.args) for s in ep.steps if s.kind == "action" and s.ok}
        second = ""
        if self.cfg.skill_pair_jaccard > 0:
            best, partner = 0.0, None
            for k2, summ in self._successes:
                j = len(keys & k2) / max(1, len(keys | k2))
                if j > best:
                    best, partner = j, summ
            self._successes.append((keys, ep.summary_text(300)[:7000]))
            if partner is None or best < self.cfg.skill_pair_jaccard:
                rec["skill_deferred"] = f"no earlier success with action overlap >= {self.cfg.skill_pair_jaccard}"
                return
            second = ("\nA SECOND SUCCESSFUL EPISODE with overlapping actions (abstract what is COMMON to both; "
                      "parameterise what differs):\n" + partner + "\n")
        acts = "\n".join(f"- {a}: {self.actions.get(a, '')[:200]}" for a in sorted(used | set(self.actions))[:80])
        existing = "\n".join(f"- {s.name}{s.signature[s.signature.find('('):]}: {s.doc[:150]} [{s.status} "
                             f"{s.n_ok}/{s.n_runs}]" for s in self.swm.active_skills()) or "(none)"
        rules = "\n".join(f"- {r.text()}" for r in self.swm.retrieve_rules(ep.task.instruction, k=10)) or "(none)"
        prompt = SKILL_PROMPT.format(actions=acts[:6000], skills=existing[:4000], rules=rules[:3000],
                                     episode=ep.summary_text(400)[:14000], second=second, n=self.cfg.max_new_skills)
        out = self._call(prompt, "learn_skills", ep.task.id, max_tokens=8000)
        if not isinstance(out, dict):
            return
        for sk in (out.get("skills") or [])[: self.cfg.max_new_skills]:
            name = re.sub(r"[^a-z0-9_]", "_", str(sk.get("name", "")).lower())[:60]
            code = str(sk.get("code", ""))
            if not name or not code:
                continue
            try:
                fname, params = validate_skill_source(code, name)
            except SkillValidationError as e:
                rec.setdefault("skill_rejected", []).append({"name": name, "error": str(e)})
                continue
            unknown = [a for a in re.findall(r'call\(\s*["\']([A-Za-z0-9_]+)["\']', code)
                       if self.actions and a not in self.actions]
            if unknown:
                rec.setdefault("skill_rejected", []).append({"name": name, "error": f"unknown actions {unknown}"})
                continue
            pdesc = {p: str((sk.get("params") or {}).get(p, ""))[:120] for p in params}
            old = self.swm.skills.get(name)
            new = Skill(name=name, signature=f"{name}({', '.join(params)})", doc=str(sk.get("doc", ""))[:600],
                        code=code, params=pdesc, preconditions=[str(x)[:200] for x in sk.get("preconditions") or []],
                        postconditions=[str(x)[:200] for x in sk.get("postconditions") or []],
                        uses=sorted(set(re.findall(r'call\(\s*["\']([A-Za-z0-9_]+)["\']', code))),
                        version=(old.version + 1) if old else 1, created_from=[ep.task.id],
                        source_model=self.llm.alias,
                        domain=ep.task.domain if self.cfg.domain_scoped else "")
            if self.cfg.replay_gate:
                verdict = self._replay_gate(ep, new, sk.get("replay_args"), keys)
                rec.setdefault("skill_gate", []).append({"name": name, **verdict})
                if not verdict["admitted"]:
                    continue
            self.swm.apply("update" if old else "add", "skill", name, new, episode=ep.task.id,
                           reason="abstracted from successful episode" +
                                  (" (replay gate passed)" if self.cfg.replay_gate else ""), model=self.llm.alias)
            rec["edits"].append({"kind": "skill", "op": "revise" if old else "add", "id": name})

    def _replay_gate(self, ep: Episode, skill: Skill, args: Any, ep_keys: set[str]) -> dict[str, Any]:
        if self.replay_fn is None:
            return {"admitted": False, "reason": "no replay function supplied"}
        if not isinstance(args, dict):
            return {"admitted": False, "reason": "no replay_args"}
        params = list(skill.params)
        args = {k: v for k, v in args.items() if k in params}
        sources = {s.name: s.code for s in self.swm.active_skills()}
        sources[skill.name] = skill.code
        try:
            run = self.replay_fn(sources, skill.name, args)
        except Exception as e:  # noqa: BLE001
            return {"admitted": False, "reason": f"replay crashed: {type(e).__name__}: {str(e)[:200]}"}
        if not run.ok:
            return {"admitted": False, "reason": f"{run.error_type}: {run.error[:200]}", "n_actions": len(run.actions)}
        run_keys = [self.action_key(a.get("action", ""), a.get("args") or {}) for a in run.actions]
        extra = sorted({k for k in run_keys if self.is_write(k) and k not in ep_keys})
        if extra:
            return {"admitted": False, "reason": f"state changes the episode never made: {extra[:5]}",
                    "n_actions": len(run.actions)}
        if not any(self.is_write(k) for k in run_keys) and any(self.is_write(k) for k in ep_keys):
            # a read-only skill is fine; record it so analyses can separate lookup skills from action skills
            return {"admitted": True, "reason": "ok (read-only)", "n_actions": len(run.actions)}
        return {"admitted": True, "reason": "ok", "n_actions": len(run.actions)}

    # ------------------------------------------------------------------ llm
    def _call(self, prompt: str, purpose: str, episode: str, max_tokens: int = 6000) -> Any:
        try:
            res = self.llm.chat([{"role": "user", "content": prompt}], purpose=purpose, max_tokens=max_tokens,
                                json_mode=True, meta={"episode": episode})
        except Exception as e:
            self.log.append({"episode": episode, "error": f"{purpose}: {e}"})
            return None
        self.usage.add(res.usage)
        try:
            return extract_json(res.text)
        except ValueError:
            return None


def _clip(x: Any) -> float:
    try:
        return max(0.01, min(0.99, float(x)))
    except (TypeError, ValueError):
        return 0.5


def _merge_list(old: list[str], new: Any, cap: int) -> list[str]:
    out = list(old)
    for x in new or []:
        x = str(x)[:200]
        if x and x not in out:
            out.append(x)
    return out[-cap:]


def _merge_errors(old: list[dict[str, str]], new: Any) -> list[dict[str, str]]:
    out = list(old)
    pats = {e.get("pattern", "").lower() for e in out}
    for e in new or []:
        if not isinstance(e, dict):
            continue
        p = str(e.get("pattern", ""))[:120]
        if p and p.lower() not in pats:
            out.append({"pattern": p, "cause": str(e.get("cause", ""))[:200], "fix": str(e.get("fix", ""))[:200]})
            pats.add(p.lower())
    return out[-8:]
