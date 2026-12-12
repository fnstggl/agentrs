"""Block-level reasoning learner (SWM3, ``SWMConfig.l2_block``): one L2 session per block of N graded episodes.

Why a block: an unpublished decision rule (a roster of particular entities, a closed corridor, a threshold that
differs from the documents) cannot be read off one episode -- a bare score of 0 says only that the chosen decision was
wrong there. It shows when graded episodes of the same kind are put next to each other (100s against 0s). The older
ServeLearnBench integration (``swm2.slb.method`` / ``swm2.slb.material``) did exactly this through the official block
protocol; this module is the same idea inside ``SWMv2.run_task`` for any environment: the reasoning guidance of
``swm2.slb.material.SLB_L2_INSTRUCTIONS`` (compare 100s with 0s; a 0 says what was wrong, not what is right; claim a
change only on old-success / new-failure of the same situation; thresholds as intervals; state the scope) is kept,
the material is built from the system's own episode records instead of the SLB record text.

What the learner sees (``build_material``) -- only what the agent saw, plus the scalar score:
  * the block's episodes: request text, the agent's actions with their observations, the score;
  * one line per graded episode so far (facts looked up, decision taken, score), so that contrasts across blocks
    stay visible after the detailed block is gone;
  * the documents the agent read (text observations of read actions);
  * the current rulebook.
Never: grader output beyond the score, task categories, task references or upstream task ids, rule files.
Episodes are named by the system's own evidence ids (``<env>:epNNNN``).

What it writes: the RULEBOOK, through two tools (``rule_set``, ``rule_retire``). A rule has a situation
(``applies_to``), what to do (``rule``), where it does not apply (``not_when``), cited evidence episodes and an
evidence class that is COMPUTED, never claimed: ``settled`` only if a cited full-score episode executed the rule's
decision (``decision_action`` with ``decision_args``); otherwise ``tentative`` (a best guess after failures, shown
to the executor as such). The rulebook is bounded by a token budget; a write that would exceed it is refused.

Delivery: ``RulebookPlugin`` puts the whole rulebook (header + one line per rule, <= ``budget`` tokens) into the
executor's system prompt at turn 0. The header states the precedence: a rule applies only inside its stated
situation; where no rule matches the written policy holds; what the request itself explicitly specifies wins.

State: the rulebook, the pending block and the list of graded episodes live in ``SWMv2.state["l2_block"]``, so they
are checkpointed atomically with everything else and a restart resumes exactly at the checkpoint. Compact episode
records are files under ``<root>/rules/records`` (rewritten when a task is re-run after a kill); every session's
instructions, material and tool log go to ``<root>/rules/blocks/bNNN.json``; rule changes are appended to
``<root>/rules/history.jsonl``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import BasePlugin, ToolResult, ToolSpec

from .engine import AgentEngine, LearnBudget, LearnSession

FORMAT = "swm3.l2block/1"
STATE_KEY = "l2_block"
OBS_STORE_CHARS = 2400   # per observation in a stored record
OBS_CHARS = 500          # per observation in the block detail
ARGS_CHARS = 300
REQUEST_CHARS = 700
DOC_MIN_CHARS = 120      # a text observation at least this long is shown once, in the documents section
DOC_CHARS = 1600
DOCS_TOTAL_CHARS = 9000
TABLE_LINE_CHARS = 760
TABLE_MAX_LINES = 240
APPLIES_CHARS = 300
RULE_CHARS = 460
NOT_WHEN_CHARS = 300

HEADER = (
    "=== Learned decision rules (from the graded outcomes of earlier requests of this job) ===\n"
    "The written documents are incomplete or partly out of date; the rules below were learned from the scores of "
    "earlier requests. First gather the facts of the case with your tools. Then: a rule applies ONLY inside the "
    "situation it states (check it against what you observed); the most specific matching rule wins; where no rule "
    "matches, follow the written policy exactly as documented. Anything the request itself explicitly specifies "
    "takes precedence over these rules. Rules marked (tentative) are best guesses after failures, not yet confirmed "
    "by a full score.")

INSTRUCTIONS = """You maintain the decision rulebook of an agent that does a {domain} job again and again. After each block of served
requests you get the block as the agent saw it: each request, the agent's actions and observations, and the score the
request received (100 = fully correct, 0 = wrong final decision/answer or wrong state change; no reasons are ever
given). You also get the documents the agent read -- they may be INCOMPLETE, WRONG or OUTDATED: part of the true
policy is unpublished and it can CHANGE over time ("t" is the stream position and orders events) -- one line for
every graded request so far (facts looked up, decision, score) and the current rulebook.

The agent will NOT see this material. Before every request it is shown only the rulebook: one line per rule, at most
{budget} tokens in total. So every rule must be complete in itself: the observable situation (the kind of request and
the attribute values the agent can check with its tools -- including the concrete entity ids or names when the
outcome depends on the particular entity), the exact decision / answer / reason code to use, and where it does not
apply.

How to reason (from the scores alone):
- Compare requests of the same kind: what distinguishes the 100s from the 0s? Use concrete attributes and entity ids
  the agent observes with its tools. Unpublished policy is typically a roster of particular entities, a closed
  combination of attribute values, or a threshold other than the documented one.
- A 0 tells you the chosen decision was wrong for that situation, not what the right one is. When the right one is
  unknown, write a TENTATIVE rule: the situation, every decision that already scored 0 there, and the ONE untested
  alternative the tools allow that the agent should try next time (the most plausible one given the documents). The
  agent's next attempt is the only way to find out.
- Do not lump failures together. Several unpublished rules can hide in one kind of request: split the 0s by every
  attribute they differ in (category, type, region, entity, level, amount band) and look at each group against the
  100s with the same values. A tentative rule covers only attribute values that ALL of its failing requests share,
  and it must exclude every situation in which the documented decision has scored 100 or was never tried.
- The scope of a rule is its evidence: name the attribute values (categories, entities, levels) that graded
  requests actually cover, and do not extend a rule to values no graded request has shown ("and similar", "etc.").
  Add an amount condition only when requests with the SAME other attribute values scored differently on its two sides.
- A documented number can be the outdated part: when following a documented threshold scored 0 close to it while it
  scored 100 further away, the real threshold is probably elsewhere -- say between which observed values it lies.
- A 100 for a decision the documents already prescribe needs no rule: do not restate the documents. Write a rule
  only where graded outcomes show something the documents do not say or get wrong.
- A rule must not change what scored 100: before writing, check it against EVERY listed request it covers -- it must
  agree with each 100 and must not prescribe a decision that scored 0 there. State the scope narrowly (the kind of
  request and the attribute values the evidence covers) and say where the rule does not apply. A rule never
  overrides what a request itself explicitly specifies.
- Keep thresholds as intervals bracketed by evidence ("between 600 and 650").
- If a rule held on earlier requests and fails on NEWER ones in the same situation, the policy may have changed:
  replace it (rule_set with its id) citing the newer requests. Retire a rule the evidence refutes (rule_retire).
- When the alternative suggested by a tentative rule has now scored 100, replace it by a settled rule; when it
  scored 0, replace it naming the next alternative and everything that has failed.
- Keep the rulebook small: one rule per kind of situation and decision (for example ONE roster rule listing every
  known entity), replace or merge instead of adding near-duplicates. The rule text is for the agent: state the
  situation and the decision, not the history -- no evidence ids and no narrative in a settled rule (the evidence
  goes in the evidence argument); a tentative rule names only what already failed and what to try.

Tools: rule_set (add a rule, or replace the rule whose id you give) and rule_retire. Cite as evidence ONLY ids that
appear in the material (for example {ep_example}). Give decision_action / decision_args (the decision tool call the
rule prescribes): a rule is recorded as "settled" only if a cited request that scored 100 executed exactly that call;
otherwise it is recorded as "tentative" and shown to the agent as such. At most {max_writes} writes; you may issue
several tool calls in one turn. When finished, reply with a one-paragraph summary and no tool call."""

_STAMP = re.compile(r"^\s*Current timestamp:\s*\d+\s*", re.I)


# ================================================================================================ state
def new_state() -> dict[str, Any]:
    return {"format": FORMAT, "n_blocks": 0, "pending": [], "episodes": [], "rules": {}, "retired": [], "seq": 0,
            "version": 0}


def state_of(state: dict[str, Any], create: bool = False) -> dict[str, Any] | None:
    st = state.get(STATE_KEY)
    if st is None and create:
        st = state[STATE_KEY] = new_state()
    return st


def _one_line(x: Any) -> str:
    return " ".join(str(x or "").split())


def _json(x: Any) -> str:
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str, sort_keys=True)


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


# ================================================================================================ rulebook
def rule_line(r: dict[str, Any]) -> str:
    line = f"- [{r['id']}] WHEN {r['applies_to']}: {r['rule']}"
    if r.get("not_when"):
        line += f" NOT when: {r['not_when']}"
    if r.get("status") != "settled":
        line += " (tentative)"
    return line


def ordered(rules: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Settled rules first, each group in creation order (a stable prompt prefix between blocks)."""
    return sorted(rules.values(), key=lambda r: (r.get("status") != "settled", int(r["id"][1:])))


def render(rules: dict[str, dict[str, Any]], budget_tokens: int | None = None) -> str:
    """The executor's briefing: ``""`` for an empty rulebook; never longer than ``budget_tokens`` (whole lines are
    dropped from the end and counted in a last line -- writes are refused before that can happen)."""
    rs = ordered(rules)
    if not rs:
        return ""
    lines = [HEADER] + [rule_line(r) for r in rs]
    text = "\n".join(lines)
    if budget_tokens is None or approx_tokens(text) <= budget_tokens:
        return text
    kept = list(lines)
    while len(kept) > 1 and approx_tokens("\n".join(kept) + f"\n(+{len(lines) - len(kept) + 1} more rules not "
                                                             "shown)") > budget_tokens:
        kept.pop()
    return "\n".join(kept) + f"\n(+{len(lines) - len(kept)} more rules not shown)"


def rulebook_tokens(rules: dict[str, dict[str, Any]]) -> int:
    return approx_tokens(render(rules))


class RulebookPlugin(BasePlugin):
    """Puts the rulebook into the executor's system prompt (turn 0). No tool, no later notes."""

    name = "rules"

    def __init__(self, st: dict[str, Any], budget_tokens: int, trace: dict[str, Any] | None = None) -> None:
        self.st, self.budget, self.trace = st, int(budget_tokens), trace if trace is not None else {}

    def brief(self, task: Any) -> str:
        rules = self.st.get("rules") or {}
        text = render(rules, self.budget)
        self.trace.update(tokens=approx_tokens(text) if text else 0, budget=self.budget, rules=len(rules),
                          settled=sum(1 for r in rules.values() if r.get("status") == "settled"),
                          version=int(self.st.get("version", 0)),
                          sha256=hashlib.sha256(text.encode()).hexdigest()[:16] if text else "")
        return text


# ================================================================================================ episode records
def episode_record(*, evidence_id: str, t: int, instruction: str, transitions: list[dict[str, Any]], score: float,
                   is_read: Callable[[str, dict[str, Any]], bool]) -> dict[str, Any]:
    """The compact record of one graded episode: the request, the actions with their observations (the agent's own
    and those its skills ran for it) and the score. Nothing else crosses to the learner."""
    steps = []
    for x in transitions:
        args = x.get("args") if isinstance(x.get("args"), dict) else {}
        steps.append({"action": str(x.get("action", "")), "args": args, "ok": bool(x.get("ok")),
                      "obs": _cut(_json(x.get("observation", "")), OBS_STORE_CHARS),
                      "read": bool(is_read(str(x.get("action", "")), args))})
    return {"id": evidence_id, "t": int(t), "instruction": str(instruction), "score": float(score), "steps": steps}


def _records_dir(root: Path) -> Path:
    return Path(root) / "rules" / "records"


def _rec_name(evidence_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", evidence_id) + ".json"


def save_record(root: Path, rec: dict[str, Any]) -> None:
    d = _records_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (_rec_name(rec["id"]) + ".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False))
    tmp.replace(d / _rec_name(rec["id"]))


def load_record(root: Path, evidence_id: str) -> dict[str, Any] | None:
    p = _records_dir(root) / _rec_name(evidence_id)
    return json.loads(p.read_text()) if p.exists() else None


def _obj(obs: str) -> dict[str, Any] | None:
    try:
        v = json.loads(obs)
    except (ValueError, TypeError):
        return None
    return v if isinstance(v, dict) else None


def _is_doc(step: dict[str, Any]) -> bool:
    o = step["obs"]
    return bool(step["read"] and step["ok"] and len(o) >= DOC_MIN_CHARS and not o.lstrip().startswith(("{", "[")))


def _doc_key(step: dict[str, Any]) -> str:
    return f"{step['action']}({_json(step['args'])})"


def collect_docs(records: list[dict[str, Any]]) -> dict[str, str]:
    """Text the agent read, by the call that returned it (the newest text of each call)."""
    docs: dict[str, str] = {}
    for r in records:
        for s in r["steps"]:
            if _is_doc(s):
                docs[_doc_key(s)] = s["obs"]
    return docs


def _kv(v: Any) -> str:
    return _cut(_one_line(_json(v)), 60)


def decisions(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The successful write actions of an episode (what was decided / changed)."""
    return [s for s in rec["steps"] if not s["read"] and s["ok"]]


def table_line(rec: dict[str, Any], mark: str = "") -> str:
    """One line for a graded episode: id, t, score | request | facts looked up | decision(s)."""
    req = _cut(_one_line(_STAMP.sub("", rec["instruction"])), 80)
    facts, seen = [], set()
    for s in rec["steps"]:
        if not (s["read"] and s["ok"]):
            continue
        o = _obj(s["obs"])
        key = (s["action"], _json(s["args"]))
        if o is None or key in seen:
            continue
        seen.add(key)
        own = {str(v) for v in s["args"].values()}
        kv = [f"{k}={_kv(v)}" for k, v in o.items()
              if v is not None and not isinstance(v, (dict, list)) and str(v) not in own]
        if kv:
            facts.append(f"{s['action']}{{{', '.join(kv)}}}")
    ds = []
    for s in decisions(rec):
        if not s["args"] and len(decisions(rec)) > 1:
            continue  # a bare closing call next to the decision itself
        a = ", ".join(f"{k}={_kv(v)}" for k, v in s["args"].items() if str(v) not in rec["instruction"])
        ds.append(f"{s['action']}({a})")
    ds = ds or ["(no decision)"]
    line = (f"{mark}[{rec['id']}] t={rec['t']} {round(100 * rec['score'])} | {req} | {' '.join(facts) or '-'} | "
            f"{' ; '.join(dict.fromkeys(ds))}")
    return _cut(line, TABLE_LINE_CHARS)


def episode_text(rec: dict[str, Any], doc_ids: dict[str, str]) -> str:
    lines = [f"[{rec['id']}] t={rec['t']} SCORE {round(100 * rec['score'])}/100 | REQUEST: "
             f"{_cut(_one_line(rec['instruction']), REQUEST_CHARS)}"]
    seen: set[tuple[str, str, str]] = set()
    for s in rec["steps"]:
        a = _cut(_json(s["args"]), ARGS_CHARS)
        if _is_doc(s):
            key = (s["action"], a, "doc")
            if key not in seen:
                lines.append(f"  {s['action']}({a}) -> (document {doc_ids.get(_doc_key(s), '?')})")
            seen.add(key)
            continue
        key = (s["action"], a, s["obs"])
        if s["read"] and key in seen:
            continue  # the same lookup with the same result again (e.g. a read-back run by a skill)
        seen.add(key)
        lines.append(f"  {s['action']}({a}) -> {_cut(_one_line(s['obs']), OBS_CHARS)}")
    if len(lines) == 1:
        lines.append("  (no actions)")
    return "\n".join(lines)


def build_material(block: list[dict[str, Any]], earlier: list[dict[str, Any]], st: dict[str, Any], *, domain: str,
                   budget_tokens: int) -> tuple[str, dict[str, Any]]:
    """The learner's material for one block and what the instructions need (an example evidence id)."""
    n = int(st["n_blocks"]) + 1
    docs = collect_docs(earlier + block)
    doc_ids = {k: f"D{i}" for i, k in enumerate(docs, 1)}
    mean = round(100 * sum(r["score"] for r in block) / len(block))
    lines = [f"## Block {n}: {len(block)} graded requests of the {domain or 'operations'} job "
             f"(t={block[0]['t']}..{block[-1]['t']}; mean score {mean}/100)", "",
             "DOCUMENTS the agent read (agent-visible; possibly incomplete, wrong or outdated):"]
    used = 0
    for k, text in docs.items():
        body = _cut(_one_line(text), DOC_CHARS)
        if used + len(body) > DOCS_TOTAL_CHARS:
            lines.append(f"[{doc_ids[k]}] {k}: (omitted: material cap)")
            continue
        used += len(body)
        lines.append(f"[{doc_ids[k]}] {k}: {body}")
    if not docs:
        lines.append("(none read)")
    rules = st.get("rules") or {}
    lines += ["", f"CURRENT RULEBOOK (shown to the agent before every request; {rulebook_tokens(rules)} of "
                  f"{budget_tokens} tokens used):"]
    for r in ordered(rules):
        lines.append(f"[{r['id']}] {r['status']} (cites {r['n_full']} full-score, {r['n_zero']} lower-score; "
                     f"evidence {', '.join(r['evidence'][:8])}) | WHEN {r['applies_to']} | DO {r['rule']}"
                     + (f" | NOT WHEN {r['not_when']}" if r.get("not_when") else ""))
    if not rules:
        lines.append("(empty)")
    if st.get("retired"):
        lines += ["RETIRED EARLIER (do not re-add unchanged):"] + [
            f"  [{x['id']}] WHEN {x['applies_to']} | DO {x['rule']} -- {x.get('reason', '')}" for x in st["retired"][-6:]]
    lines += ["", "THIS BLOCK in full (id = evidence id; action(args) -> observation):"]
    lines.append("\n\n".join(episode_text(r, doc_ids) for r in block))
    table = [table_line(r) for r in earlier][-TABLE_MAX_LINES:] + [table_line(r, mark="*") for r in block]
    lines += ["", "ALL GRADED REQUESTS SO FAR, oldest first (id t score | request | facts looked up | decision; "
                  "* = this block):"] + table
    text = "\n".join(lines)
    return text, {"ep_example": block[-1]["id"], "chars": len(text), "docs": len(docs)}


# ================================================================================================ tools
def _str_list(x: Any) -> list[str]:
    if isinstance(x, str):
        x = [p for p in re.split(r"[\s,]+", x) if p]
    return list(dict.fromkeys(str(i).strip().strip("[]") for i in (x or []) if str(i).strip()))


class Rulebook:
    """The write side of one session: tool handlers over the state dict, with the evidence and budget checks."""

    def __init__(self, st: dict[str, Any], records: dict[str, dict[str, Any]], *, budget_tokens: int,
                 max_writes: int, block: int, history: list[dict[str, Any]]) -> None:
        self.st, self.records, self.budget = st, records, int(budget_tokens)
        self.max_writes, self.block, self.history = int(max_writes), int(block), history
        self.writes = 0

    def _support(self, ev: list[str], action: str, dargs: dict[str, Any]) -> tuple[int, int, int]:
        full = [e for e in ev if self.records[e]["score"] >= 1.0]
        did = 0
        if action:
            for e in full:
                if any(s["action"] == action and all(str(s["args"].get(k)) == str(v) for k, v in dargs.items())
                       for s in decisions(self.records[e])):
                    did += 1
        return len(full), len(ev) - len(full), did

    def rule_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up; finish with "
                                     "a summary")
        rid = str(a.get("rule_id", "") or "").strip().strip("[]")
        rules = self.st["rules"]
        if rid and rid not in rules:
            return ToolResult(False, f"no active rule {rid!r}; active: {sorted(rules)} (omit rule_id to add a rule)")
        fields = {"applies_to": (_one_line(a.get("applies_to")), APPLIES_CHARS),
                  "rule": (_one_line(a.get("rule")), RULE_CHARS),
                  "not_when": (_one_line(a.get("not_when")), NOT_WHEN_CHARS)}
        for k, (v, cap) in fields.items():
            if k != "not_when" and not v:
                return ToolResult(False, f"{k} is required")
            if len(v) > cap:
                return ToolResult(False, f"{k} is {len(v)} characters; at most {cap} (state it more compactly)")
        ev = _str_list(a.get("evidence"))
        if not ev:
            return ToolResult(False, "cite at least one evidence id from the material")
        bad = [e for e in ev if e not in self.records]
        if bad:
            return ToolResult(False, f"unknown evidence ids {bad[:5]} -- cite only request ids that appear in the "
                                     "material")
        action = str(a.get("decision_action", "") or "").strip()
        dargs = a.get("decision_args") if isinstance(a.get("decision_args"), dict) else {}
        n_full, n_zero, did = self._support(ev, action, dargs)
        status = "settled" if did >= 1 else "tentative"
        old = rules.get(rid) if rid else None
        new_id = rid or f"R{int(self.st['seq']) + 1}"
        rule = {"id": new_id, "applies_to": fields["applies_to"][0], "rule": fields["rule"][0],
                "not_when": fields["not_when"][0], "decision_action": action, "decision_args": dargs,
                "evidence": ev[:24], "status": status, "n_full": n_full, "n_zero": n_zero, "n_decision_full": did,
                "created_block": old["created_block"] if old else self.block, "updated_block": self.block}
        trial = {**rules, new_id: rule}
        tok = rulebook_tokens(trial)
        if tok > self.budget:
            return ToolResult(False, f"not written: the rulebook would take {tok} tokens, the budget is "
                                     f"{self.budget}. Merge rules, state them more compactly or retire one first")
        rules[new_id] = rule
        if not rid:
            self.st["seq"] = int(self.st["seq"]) + 1
        self._changed("replace" if rid else "add", rule, old)
        why = (f"a cited full-score request executed {action}" if did else
               "no cited full-score request executed the decision" + ("" if action else " (no decision_action given)"))
        return ToolResult(True, f"{'replaced' if rid else 'added'} [{new_id}] as {status} ({why}; cites {n_full} "
                                f"full-score, {n_zero} lower-score); rulebook {tok}/{self.budget} tokens")

    def rule_retire(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up")
        rid = str(a.get("rule_id", "") or "").strip().strip("[]")
        rules = self.st["rules"]
        if rid not in rules:
            return ToolResult(False, f"no active rule {rid!r}; active: {sorted(rules)}")
        ev = _str_list(a.get("evidence"))
        bad = [e for e in ev if e not in self.records]
        if bad:
            return ToolResult(False, f"unknown evidence ids {bad[:5]}")
        old = rules.pop(rid)
        gone = {**old, "reason": _cut(_one_line(a.get("reason")), 200), "retired_block": self.block,
                "retire_evidence": ev[:12]}
        self.st["retired"] = (self.st.get("retired") or [])[-11:] + [gone]
        self._changed("retire", gone, old)
        return ToolResult(True, f"retired [{rid}]; rulebook {rulebook_tokens(rules)}/{self.budget} tokens")

    def _changed(self, op: str, rule: dict[str, Any], old: dict[str, Any] | None) -> None:
        self.writes += 1
        self.st["version"] = int(self.st.get("version", 0)) + 1
        self.history.append({"block": self.block, "version": self.st["version"], "op": op, "rule": rule,
                             "previous": old})

    def tools(self) -> list[ToolSpec]:
        s, sl = {"type": "string"}, {"type": "array", "items": {"type": "string"}}
        return [
            ToolSpec("rule_set", "Add a rule to the rulebook, or replace the rule whose id is given (rule_id).",
                     {"type": "object", "properties": {
                         "rule_id": {**s, "description": "id of the rule to replace (e.g. R2); omit to add a rule"},
                         "applies_to": {**s, "description": "the observable situation: kind of request and the "
                                        f"attribute values / entity ids that must hold (<= {APPLIES_CHARS} chars)"},
                         "rule": {**s, "description": "what to do there: the exact decision call and reason code or "
                                  "answer; for a tentative rule also what already scored 0 "
                                  f"(<= {RULE_CHARS} chars)"},
                         "not_when": {**s, "description": "where the rule does NOT apply (optional)"},
                         "decision_action": {**s, "description": "name of the decision tool the rule prescribes"},
                         "decision_args": {"type": "object", "description": "its arguments other than the case's "
                                           "own id, e.g. {\"reason\": \"...\"}"},
                         "evidence": {**sl, "description": "request ids from the material that support the rule"}},
                      "required": ["applies_to", "rule", "evidence"]}, self.rule_set),
            ToolSpec("rule_retire", "Remove a rule the evidence refutes or that another rule now covers.",
                     {"type": "object", "properties": {"rule_id": s, "reason": s, "evidence": sl},
                      "required": ["rule_id", "reason"]}, self.rule_retire)]


# ================================================================================================ the session
def run_block(root: Path, state: dict[str, Any], llm: Any, *, domain: str, budget_tokens: int, max_turns: int,
              max_tool_calls: int, max_tokens: int, max_writes: int, flush: bool = False) -> dict[str, Any]:
    """One learner session over the pending episodes (exactly those), then the block is closed. With no model the
    block is closed without a session (the episodes stay in the table of later blocks). A session that ends with a
    model error is retried once from the rulebook as it was; whatever happens is recorded in the summary."""
    st = state_of(state, create=True)
    ids = list(st["pending"])
    if not ids:
        return {"block": None, "stopped": "empty", "episodes": []}
    recs = {i: r for i in st["episodes"] if (r := load_record(root, i)) is not None}
    block = [recs[i] for i in ids if i in recs]
    earlier = [recs[i] for i in st["episodes"] if i in recs and i not in set(ids)]
    n = int(st["n_blocks"]) + 1
    summary: dict[str, Any] = {"block": n, "episodes": ids, "n": len(block), "flush": bool(flush),
                               "mean_score": round(sum(r["score"] for r in block) / max(1, len(block)), 4)}
    detail: dict[str, Any] = {"block": n, "episodes": ids, "rulebook_before": copy.deepcopy(st["rules"])}
    if llm is None or not block:
        summary.update(stopped="no learner" if llm is None else "no records")
    else:
        material, ex = build_material(block, earlier, st, domain=domain, budget_tokens=budget_tokens)
        instr = INSTRUCTIONS.format(domain=domain or "operations", budget=budget_tokens, max_writes=max_writes,
                                    ep_example=ex["ep_example"])
        before = copy.deepcopy({k: st[k] for k in ("rules", "retired", "seq", "version")})
        rep, book, history = None, None, []
        for attempt in (1, 2):
            st.update(copy.deepcopy(before))
            history = []
            book = Rulebook(st, recs, budget_tokens=budget_tokens, max_writes=max_writes, block=n, history=history)
            session = LearnSession("L2B", material, book.tools(),
                                   LearnBudget(max_turns=max_turns, max_tool_calls=max_tool_calls,
                                               max_tokens=max_tokens), meta={"block": n, "attempt": attempt})
            rep = AgentEngine(llm).learn(session, instr)
            summary.setdefault("usage_attempts", []).append(rep.usage.as_dict())
            if rep.stopped != "error":
                break
        tools = [e for e in rep.log if e.get("kind") == "tool"]
        ops: dict[str, int] = {}
        for e in tools:
            if e.get("ok"):
                ops[e["tool"]] = ops.get(e["tool"], 0) + 1
        summary.update(stopped=rep.stopped, turns=rep.turns, tool_calls=rep.tool_calls, ok_calls=rep.ok_calls,
                       ops=dict(sorted(ops.items())), writes=book.writes, attempts=attempt,
                       refused=[_cut(str(e.get("result")), 160) for e in tools if not e.get("ok")][:6],
                       errors=[_cut(str(e.get("error")), 200) for e in rep.log if e.get("kind") == "error"][:3],
                       final=rep.final[:1500], material_chars=len(material),
                       material_sha=hashlib.sha256(material.encode()).hexdigest()[:16])
        detail.update(instructions=instr, material=material, log=rep.log, history=history)
        if history:
            d = Path(root) / "rules"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "history.jsonl", "a", encoding="utf-8") as f:
                for h in history:
                    f.write(json.dumps(h, ensure_ascii=False, default=str) + "\n")
    st["pending"] = []
    st["n_blocks"] = n
    rules = st["rules"]
    summary.update(rules=len(rules), settled=sum(1 for r in rules.values() if r["status"] == "settled"),
                   tentative=sum(1 for r in rules.values() if r["status"] != "settled"),
                   briefing_tokens=rulebook_tokens(rules), version=int(st["version"]))
    detail.update(summary=summary, rulebook_after=copy.deepcopy(rules), briefing=render(rules, budget_tokens))
    d = Path(root) / "rules" / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(detail, ensure_ascii=False, default=str, indent=1))
    return summary


def add_episode(root: Path, state: dict[str, Any], rec: dict[str, Any]) -> int:
    """Record a graded learning episode and queue it for the next block. -> number of pending episodes."""
    st = state_of(state, create=True)
    save_record(root, rec)
    for key in ("episodes", "pending"):
        if rec["id"] not in st[key]:
            st[key].append(rec["id"])
    return len(st["pending"])


__all__ = ["FORMAT", "HEADER", "INSTRUCTIONS", "STATE_KEY", "Rulebook", "RulebookPlugin", "add_episode",
           "build_material", "episode_record", "episode_text", "load_record", "new_state", "render", "rule_line",
           "rulebook_tokens", "run_block", "state_of", "table_line"]
