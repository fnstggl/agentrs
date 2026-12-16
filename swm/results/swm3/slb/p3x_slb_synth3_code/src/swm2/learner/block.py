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

What it writes: the RULEBOOK, through two tools (``rule_set``, ``rule_retire``). A rule has a situation in prose
(``applies_to``) AND as machine-checkable conditions over looked-up fields (``when``), what to do (``rule``) with
the decision call it prescribes (``decision_action`` + ``decision_args``), and where it does not apply
(``not_when``). Its evidence class is COMPUTED by ``swm2.learner.rulecheck`` from the table of ALL graded episodes,
never claimed: ``settled`` = at least ``MIN_SUPPORT`` episodes inside the situation took the decision and scored
100, none contradicts it, and no settle requirement is open (every listed value has its own 100, every condition
is shown to matter by the episodes just outside it, the supports are not all about one entity the rule does not
name, no possible contradiction among episodes that skipped a conditioned lookup); ``tentative`` = no
contradiction, but fewer supports or something open (a best guess, shown as such, with what is open listed for the
learner); ``contradicted`` = some episode inside the situation took the decision and scored below 100, or took
another one and scored 100. A write that is contradicted at write time, lists unconfirmed values next to confirmed
ones, carries a numeric bound no graded contrast shows, or uses an ambiguous field name is REFUSED with the reason.
The whole check is repeated after EVERY graded episode (``recheck``) -- with the same requirements as a write, so
nothing is promoted that could not be written: a settled rule that starts scoring 0 (the policy moved) is demoted
at once, shown to the executor with the contradicting case, and listed for the learner in the next block.
``valid_from`` (the learner's ``since_t``, a claimed policy change) limits the check to episodes from that stream
position on; it is accepted only with evidence of an actual change (``rulecheck.change_evidence``), and the
episodes it removes from the check stay listed with the rule for learner and executor. The rulebook is bounded by
a token budget; a write that would exceed it is refused.

Delivery: ``RulebookPlugin`` puts the whole rulebook (header + one line per rule, <= ``budget`` tokens) into the
executor's system prompt at turn 0. A rule's line is rendered FROM its conditions and its decision call (what was
checked); the learner's wording follows as a note. The header states the precedence: a rule applies only inside
its stated situation; where no rule matches the written policy holds; what the request itself explicitly specifies
wins. The fair free-text baseline of this learner is ``swm2.learner.notes_block`` (same sessions and material, one
document, none of the above).

State: the rulebook, the pending block, the list of graded episodes and their compact checkable form (``cases``:
looked-up facts, decision, score) live in ``SWMv2.state["l2_block"]``, so they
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

from . import analysis as an_
from . import rulecheck as rc
from .engine import AgentEngine, LearnBudget, LearnSession, exhaustion

FORMAT = "swm3.l2block/2"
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

HEAD_COMMON = (
    "=== Learned decision rules (from the graded outcomes of earlier requests of this job) ===\n"
    "The written documents are incomplete or partly out of date; the rules below were learned from the scores of "
    "earlier requests. First gather the facts of the case with your tools. Then: a rule applies ONLY inside the "
    "situation it states (check it against what you observed); the most specific matching rule wins; where no rule "
    "matches, follow the written policy exactly as documented. Anything the request itself explicitly specifies "
    "takes precedence over these rules.")
RULE_LEGEND = (
    " Each rule: WHEN <conditions on looked-up fields, all must hold> DO <decision call> -- these were checked "
    "against the graded requests; the note after them is unchecked wording. (tentative) = a best guess after "
    "failures, not yet confirmed by enough full scores. (CONTRADICTED ...) = it failed on the newer cases listed: "
    "do not apply it to cases like those (where a listed case scored 100, its decision is right for cases like it).")
HEADER = HEAD_COMMON + RULE_LEGEND
FOCUS_LEGEND = (
    " Each rule: [request type] WHEN <conditions on looked-up fields, all must hold; a+b / a-b is the sum / "
    "difference of two looked-up fields> DO <decision call> -- checked against the graded requests; the note after "
    "it is unchecked wording. (tentative) = a best guess after failures, not yet confirmed by enough full scores: "
    "follow it, its outcome is how it gets confirmed. Field names: x/f = field f inside x; x@only/f = of the single "
    "member of the list x; x@req1/f, x@req2/f = of the first / second member of x that the request itself refers to "
    "(by its id or name, in the order of mention); x/count = how many members x has. [intent=<tool>] = the request "
    "asks for what that tool does. A request with several parts (ranked alternatives, the lines of a batch) is judged "
    "PART BY PART by the rules of the type a part would be on its own: look up what each part refers to; the system "
    "then shows PARTS OF THIS REQUEST with each part's decision and how to combine them.")
EXPLORE_HEAD = ("DECISIONS TO TAKE in unsolved situations (they rank above the documents and above tentative rules): "
                "in each situation below every decision made so far, the documented one included, scored 0. When the "
                "facts of your case match one, the decision named there IS the decision for this request -- make "
                "exactly that call, do not repeat a decision listed as failed.")   # text only: the guard does not
#                                                                                   enforce it (``bind_explore``)
FREE_HEAD = ("Notes in plain language (UNCHECKED: written by the learner from the graded requests it cites, not "
             "machine-tested -- use them where no rule above decides):")
PARTS_HEAD = ("Multi-part requests (the system computes the per-part decisions for you after your lookups and shows "
              "them as PARTS OF THIS REQUEST):")   # the learner's view; the executor gets the combination rule with
#                                                    the parts briefing of the request at hand, not at turn 0
FREE_CHARS = 280
FREE_MAX_PER_KIND = 3
FREE_AFTER_REFUSALS = 2
FOCUS_OBS_CHARS = 1100
FOCUS_EPISODES = 6
MAX_FOCUS_SESSIONS = 5

FOCUS_REASONING = """
This session is about ONE request type: [{kind}]. Every rule you write here is limited to that type automatically
(leave the type out of `when`).

How to work -- keep your reasoning SHORT: the comparisons are already made in the PRE-ANALYSIS (computed
mechanically from every graded request of this type). Do not redo them request by request; verify and write.
1. REPAIR FIRST. A rule marked CONTRADICTED failed on the requests listed with it. Replace it (rule_set with its
   rule_id: a narrower `when`, or another decision; since_t only for a real policy change) or retire it
   (rule_retire). A rule that is still contradicted when you finish is retired automatically.
2. Section B lists conditions that separate the full scores of the decisions, as ready rule_set arguments. Write
   every candidate that says something the documents do NOT say (a bound other than the documented one, a decision
   the documents do not prescribe there, a sum of two fields the documents do not mention): copy when /
   decision_action / decision_args, set a bound to a sensible value inside its bracket. Skip a candidate that only
   restates the documents, and one that is an accident of very few requests (a condition on an identifier or an
   unrelated field that merely happens to separate two requests).
3. Sections C and D: where everything tried scored below 100, write ONE tentative rule per situation -- the
   narrowest `when` covering the failing requests and, as its decision, the most plausible decision NOT yet tried
   there (also consider reason codes and tools of the documents that no request has used yet). The agent's next
   attempt is the test. A 0 says the decision was wrong there, not what is right: never prescribe a decision that
   already scored below 100 inside the rule's `when`.
4. Prefer general attributes (categories, number bands, sums) to lists of particular ids; name ids only when the
   same attribute values score differently for different entities.
5. The policy can change over time (t orders the requests): when a rule held and the same situation now fails,
   replace it (since_t = the first t of the new behaviour).
6. A rule must agree with every 100 inside its `when`. Keep the note (`rule`) under 150 characters: no history, no
   evidence ids.
7. Conditions that change nothing on the graded requests are removed by the system (an accidental value such as
   one state or one tier that merely happened to occur); the answer of rule_set says what was dropped.
8. `when` CAN state a sum or difference of two looked-up numeric fields: use the field name "a+b" or "a-b" (for
   example amount+same_day_approved_total) with a numeric op. What the check cannot express (a comparison of two
   fields with each other, a property of a list, the wording of the request) or
   keeps refusing -- two refused writes about a situation -- goes into a plain-language note: note_set(text,
   evidence). The agent sees it marked as unchecked. At most {free_max} notes per request type, {free_chars}
   characters each; cite the graded requests that support it. Prefer a checked rule whenever one can say it.
9. A MULTI-PART type (the material then has a section G): its requests are decided part by part with the rules of
   the parts' own type; here you write the COMBINATION with combine_set (first, if there is none or it is
   contradicted). Do not write rules about a single part here -- they belong to the parts' type.
"""

INTRO = """You maintain the {what} of an agent that does a {domain} job again and again. After each block of served
requests you get the block as the agent saw it: each request, the agent's actions and observations, and the score the
request received (100 = fully correct, 0 = wrong final decision/answer or wrong state change; no reasons are ever
given). You also get the documents the agent read -- they may be INCOMPLETE, WRONG or OUTDATED: part of the true
policy is unpublished and it can CHANGE over time ("t" is the stream position and orders events) -- one line for
every graded request so far (facts looked up, decision, score) and the current {what}.

The agent will NOT see this material. Before every request it is shown only the {what}: {shape}, at most
{budget} tokens in total. So every rule must be complete in itself: the observable situation (the kind of request and
the attribute values the agent can check with its tools -- including the concrete entity ids or names when the
outcome depends on the particular entity), the exact decision / answer / reason code to use, and where it does not
apply.
"""

REASONING = """
How to reason (from the scores alone):
- Compare requests of the same kind: what distinguishes the 100s from the 0s? Use concrete attributes and entity ids
  the agent observes with its tools. Unpublished policy is typically a roster of particular entities, a closed
  combination of attribute values, or a threshold other than the documented one.
- A 0 tells you the chosen decision was wrong for that situation, not what the right one is. When the right one is
  unknown, write a TENTATIVE rule: the situation, every decision that already scored 0 there, and the ONE untested
  alternative the tools allow that the agent should try next time (the most plausible one given the documents). The
  agent's next attempt is the only way to find out.
- Do not lump failures together. Several unpublished rules can hide in one kind of request: split the 0s by every
  attribute they differ in (each categorical field, each entity, each numeric band) and look at each group against
  the 100s with the same values. A tentative rule covers only attribute values that ALL of its failing requests
  share, and it must exclude every situation in which the documented decision has scored 100 or was never tried.
- The scope of a rule is its evidence: name the attribute values and entities that graded requests actually cover,
  and do not extend a rule to values no graded request has shown ("and similar", "etc.").
  Add a numeric condition only when requests with the SAME other attribute values scored differently on its two
  sides.
- A documented number can be the outdated part: when following a documented threshold scored 0 close to it while it
  scored 100 further away, the real threshold is probably elsewhere -- say between which observed values it lies.
- A 100 for a decision the documents already prescribe needs no rule: do not restate the documents. Write a rule
  only where graded outcomes show something the documents do not say or get wrong.
- A rule must not change what scored 100: before writing, check it against EVERY listed request it covers -- it must
  agree with each 100 and must not prescribe a decision that scored 0 there. State the scope narrowly (the kind of
  request and the attribute values the evidence covers) and say where the rule does not apply. A rule never
  overrides what a request itself explicitly specifies.
- Keep thresholds as intervals bracketed by evidence (between the two observed values that enclose it).
- When a 0 came from a decision the documents do NOT prescribe for that case, the documented decision is the first
  untested alternative there and needs no rule.
- If a rule held on earlier requests and fails on NEWER ones in the same situation, the policy has changed: replace
  it by what holds now. Claim a change only when the SAME situation scored 100 with a decision earlier and scores
  below 100 with that decision (or 100 with another) later -- a failure in a different situation (another entity,
  another value, further beyond a threshold) is a narrower rule, not a change.
- When the alternative suggested by a tentative rule has now scored 100, state it as confirmed; when it scored 0,
  name the next alternative and everything that has failed.
- Keep it small: one rule per kind of situation and decision (for example ONE roster rule listing every known
  entity), replace or merge instead of adding near-duplicates. The text is for the agent: state the situation and
  the decision, not the history -- no evidence ids and no narrative; a tentative rule names only what already
  failed and what to try.
"""

RULE_TOOLS = """
The machine check. Every rule states its situation twice: in words (applies_to) and as conditions `when` over the
looked-up fields exactly as named in the table: [{{"field": "<field>", "op": "=", "value": "<value>"}},
{{"field": "<numeric field>", "op": "<=", "value": <number>}}], op one of = != in not_in > >= < <= ; all conditions
must hold. Fields looked up so far: {fields}. When two lookups return the same field name with different values,
name the field as <lookup>.<field>. With decision_action / decision_args (the decision tool call the rule
prescribes) the system tests the rule against EVERY graded request whose looked-up facts satisfy `when`. The agent is
shown the rule as "WHEN <the conditions> DO <the decision call>" with your `rule` text as a note: what is not in
`when` and the decision call is not part of the rule, so keep the note short (it counts against the budget).
- a write is REFUSED when a request inside `when` took the rule's decision and scored below 100, or took another
  decision and scored 100 (the refusal lists them: add the condition that separates them); when `when` matches no
  graded request; when an `in` list mixes values that have their own 100 with values that have none (unconfirmed
  values go into a separate rule, which will be tentative); and when a numeric bound has no graded request on its
  other side with a different outcome (drop the bound).
- a rule is "settled" with at least {min_support} matching requests that took its decision and scored 100 AND
  nothing left open; otherwise "tentative" (shown to the agent as such). Left open means: a listed value without
  its own 100; a condition whose neighbouring requests (the other conditions hold, this one does not) all behave
  like the inside; every 100 being about one and the same entity that `when` does not name; or a request that MAY
  be inside (a field of `when` was not looked up there) and speaks against the rule. The rulebook below says what
  is open for each rule ("not settled because").
- since_t (requests before it are not counted) is accepted ONLY for a real policy change: some request inside
  `when` scored 100 with a decision before since_t, and a request in the same situation (the same entity, the
  same value of every listed field, not further beyond a numeric bound) scored below 100 with that decision, or
  100 with another, from since_t on.
  Otherwise the write is refused: the older requests then show that the rule is too wide -- narrow it. The requests
  a since_t leaves out are listed with the rule, to you and to the agent.
- the test is repeated after every new graded request. A rule that newer requests contradict is marked CONTRADICTED
  in the rulebook below, with the requests: repair every such rule FIRST (narrow it, replace it with since_t if the
  policy changed, or retire it with rule_retire) -- the agent is shown the contradiction until you do.
Keep applies_to and `when` saying the same thing. No evidence ids in the rule text (they go in the evidence
argument).

Tools: rule_set (add a rule, or replace the rule whose id you give) and rule_retire; in a session about one
request type also note_set / note_retire (plain-language notes) and, for a multi-part type, combine_set. Evidence ids are optional; cite
ONLY ids that appear in the material (for example {ep_example}). At most {max_writes} writes; you may issue several
tool calls in one turn. When finished, reply with a one-paragraph summary and no tool call."""

INSTRUCTIONS = (INTRO.replace("{what}", "decision rulebook").replace("{shape}", "one line per rule")
                + REASONING + RULE_TOOLS)

_STAMP = re.compile(r"^\s*Current timestamp:\s*\d+\s*", re.I)


# ================================================================================================ state
def new_state() -> dict[str, Any]:
    return {"format": FORMAT, "n_blocks": 0, "pending": [], "episodes": [], "cases": {}, "rules": {}, "retired": [],
            "seq": 0, "version": 0}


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
def _shown_case(x: dict[str, Any]) -> str:
    facts = ", ".join(f"{k}={v}" for k, v in (x.get("facts") or {}).items())
    return f"t={x['t']}: {facts} -> {x['decision']} scored {x['score']}"


def rule_line(r: dict[str, Any]) -> str:
    """One rule as the executor sees it. With machine conditions the line is rendered FROM them and the decision
    call -- exactly what was checked -- and the learner's wording follows as a note; a rule from before the check
    existed keeps its prose form."""
    if r.get("when") and r.get("decision_action"):
        line = (f"- [{r['id']}] {shown_when(r['when'])} DO "
                f"{rc.call_text(r['decision_action'], r.get('decision_args'))}")
        if r.get("valid_from"):
            line += f" (since t={r['valid_from']}"
            if r.get("n_erased"):
                line += (f"; {r['n_erased']} earlier request(s) that speak against it are not counted, newest: "
                         + "; ".join(_shown_case(x) for x in (r.get("erased") or [])[-1:]))
            line += ")"
        note = r.get("rule") or ""
        if r.get("not_when"):
            note += f" NOT when: {r['not_when']}"
        if note:
            line += f" -- note: {note}"
    else:
        line = f"- [{r['id']}] WHEN {r['applies_to']}: {r['rule']}"
        if r.get("not_when"):
            line += f" NOT when: {r['not_when']}"
    if r.get("status") == "contradicted":
        line += " " + contra_text(r)
    elif r.get("status") != "settled":
        own = "; ".join(f"{f}: {', '.join(str(v) for v in vs)}" for f, vs in (r.get("confirmed") or {}).items())
        focus = rule_kind(r) is not None   # the decision-time policy for tentative rules (focus mode): apply them
        line += (f" (tentative; a full score of its own only for {own})" if own else " (tentative)" if not focus else
                 " (tentative, scored 100 once: apply it)" if int(r.get("n_support") or 0) >= 1 else
                 " (tentative: the best untested guess where the documented decision failed -- apply it)")
    return line


def shown_when(when: list[dict[str, Any]]) -> str:
    """Conditions as the executor reads them: the request type (``rulecheck.KIND_FIELD``) in brackets first."""
    kind = [c for c in when if c["field"] == rc.KIND_FIELD]
    rest = [c for c in when if c["field"] != rc.KIND_FIELD]
    head = f"[{kind[0]['value']}] " if kind else ""
    return head + (f"WHEN {rc.when_text(rest)}" if rest else "ALWAYS, unless a more specific rule matches,")


def rule_kind(r: dict[str, Any]) -> str | None:
    return next((str(c["value"]) for c in r.get("when") or [] if c["field"] == rc.KIND_FIELD), None)


def contra_text(r: dict[str, Any]) -> str:
    """The contradicting cases of a rule as the executor sees them (facts over the fields rules condition on)."""
    return ("(CONTRADICTED by newer graded requests: "
            + "; ".join(_shown_case(x) for x in r.get("contradicted_by") or []) + ")")


_RANK = {"settled": 0, "tentative": 1, "contradicted": 2}


def ordered(rules: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Settled rules first, then tentative, then contradicted ones; each group in creation order (a stable prompt
    prefix between blocks)."""
    return sorted(rules.values(), key=lambda r: (_RANK.get(str(r.get("status")), 1), int(r["id"][1:])))


def render(rules: dict[str, dict[str, Any]], budget_tokens: int | None = None, st: dict[str, Any] | None = None,
           explore: bool = False) -> str:
    """The executor's briefing: ``""`` for an empty rulebook; never longer than ``budget_tokens`` (whole lines are
    dropped from the end and counted in a last line -- writes are refused before that can happen). In focus mode
    (``st["focus"]``) a CONTRADICTED rule is withheld -- the executor is never asked to weigh a rule the evidence
    refutes; it is the learner's repair item -- and, with ``explore`` (learning runs only), the open experiments of
    ``analysis.agenda`` follow the rules."""
    focus = bool((st or {}).get("focus"))
    if (st or {}).get("xp") is not None:   # per-request delivery: turn 0 carries the head only
        return HEAD_COMMON + XP_HEAD
    rs = ordered(rules)
    held = [r for r in rs if r.get("status") == "contradicted"] if focus else []
    rs = [r for r in rs if r not in held]
    ex = an_.agenda_lines((st or {}).get("explore") or []) if focus and explore else []
    extra = extras_lines(st) if focus else []
    if not rs and not ex and not extra:
        return ""
    lines = [HEAD_COMMON + FOCUS_LEGEND if focus else HEADER] + [rule_line(r) for r in rs] + extra
    if ex:
        lines += [EXPLORE_HEAD] + ex
    if held:
        lines.append(f"({len(held)} rule(s) that newer requests contradict are withheld until repaired: for their "
                     "situations follow the documents)")
    text = "\n".join(lines)
    if budget_tokens is None or approx_tokens(text) <= budget_tokens:
        return text
    kept = list(lines)
    while len(kept) > 1 and approx_tokens("\n".join(kept) + f"\n(+{len(lines) - len(kept) + 1} more rules not "
                                                             "shown)") > budget_tokens:
        kept.pop()
    return "\n".join(kept) + f"\n(+{len(lines) - len(kept)} more rules not shown)"


def combo_line(kind: str, c: dict[str, Any]) -> str:
    unit = str(c.get("unit") or "part")
    return (f"- [{c['id']}] [{kind}] judge each {unit} as a [{c['part_kind']}] request with its own facts, THEN "
            f"{rc.combo_text(c, unit)}"
            + ("" if c.get("status") == "settled" else " (tentative)" if c.get("status") != "contradicted"
               else " (CONTRADICTED by newer requests: follow the documents for combining)"))


def extras_lines(st: dict[str, Any] | None) -> list[str]:
    """What follows the rules in the briefing: the combination rules of multi-part types and the unchecked
    plain-language notes, per request type."""
    st = st or {}
    out: list[str] = []
    # (combination rules are not listed here: a multi-part request gets its combination with the parts briefing
    # after the lookups -- at turn 0 four of them took a fifth of the budget away from the rules)
    free = [(k, x) for k in sorted(st.get("free") or {}) for x in st["free"][k]]
    if free:
        out += [FREE_HEAD] + [f"- [{x['id']}] [{k}] {x['text']} (unchecked; from {len(x.get('evidence') or [])} "
                              "graded request(s))" for k, x in free]
    return out


def rulebook_tokens(rules: dict[str, dict[str, Any]], st: dict[str, Any] | None = None) -> int:
    """The size the budget is checked against: in focus mode the briefing exactly as the executor gets it at test
    (focus legend, rules, combination rules, notes), so that a write is refused before a line could be cut."""
    if st and st.get("xp") is not None:   # per request: the largest briefing any one request type gets
        kinds = {rule_kind(r) for r in rules.values()} | set(st.get("free") or {})
        return max([approx_tokens(render_kind({**st, "rules": rules}, k, None, serving=True)) for k in kinds if k]
                   + [0])
    if st and st.get("focus"):
        return approx_tokens(render(rules, None, st))
    return approx_tokens(render(rules))


XP_HEAD = (" The rules that apply to THIS request are shown after your first lookup (RULES FOR THIS REQUEST). Where a "
           "learned rule with a full score of its own covers the facts you gathered, the system makes that decision "
           "itself when you decide; you decide the cases no rule covers, by the written policy.")
KIND_HEAD = ("RULES FOR THIS REQUEST [{kind}] (learned from graded requests of this type; WHEN <conditions on looked-up "
             "fields; a+b / a-b = sum / difference of two fields> DO <decision>; (tentative) = one full score so far):")


def _kind_rules(st: dict[str, Any], kind: str, *, serving: bool) -> list[dict[str, Any]]:
    """The live rules of one request type as a request of that type gets them: settled first, then by support. At
    TEST a rule without a single full score of its own is not shown (an untested guess is not knowledge)."""
    rs = [r for r in ordered(st.get("rules") or {}) if rule_kind(r) == kind and r.get("status") != "contradicted"
          and (serving or r.get("status") == "settled" or int(r.get("n_support") or 0) >= 1)]
    return sorted(rs, key=lambda r: (_RANK.get(str(r.get("status")), 1), -int(r.get("n_support") or 0)))


def render_kind(st: dict[str, Any], kind: str, budget_tokens: int | None, *, serving: bool) -> str:
    """The per-request briefing: the rules and unchecked notes of the request's type and, for a multi-part type,
    of the type its parts are judged as. The budget applies to THIS text; whole lines are dropped from the end."""
    kinds = [kind]
    pk = ((st.get("part_kinds") or {}).get(kind) or {}).get("pk")
    if pk and pk != kind:
        kinds.append(pk)
    lines: list[str] = []
    for k in kinds:
        rs = _kind_rules(st, k, serving=serving)
        free = [x for x in (st.get("free") or {}).get(k) or []]
        if not rs and not free:
            continue
        lines.append(KIND_HEAD.format(kind=k))
        for r in rs:
            line = rule_line(r)
            lines.append(line.replace(f"[{k}] ", "", 1) if r.get("source") != "explore"
                         else line.split(" -- note:")[0].replace(f"[{k}] ", "", 1)
                         + ("" if r.get("status") == "settled" else " (tentative)"))
        lines += [f"- [{x['id']}] note (UNCHECKED, use where no rule decides): {x['text']}" for x in free]
    if not lines:
        return ""
    text = "\n".join(lines)
    if budget_tokens is None or approx_tokens(text) <= budget_tokens:
        return text
    kept = list(lines)
    while len(kept) > 1 and approx_tokens("\n".join(kept)) + 12 > budget_tokens:
        kept.pop()
    return "\n".join(kept) + f"\n(+{len(lines) - len(kept)} more not shown)"


def live_rule(st: dict[str, Any], case: dict[str, Any]) -> dict[str, Any] | None:
    """The learner's own rule that binds on a case: its conditions hold on the looked-up facts and it is settled
    or has a full score of its own; when several hold they must prescribe one decision (the best supported is
    returned), else None."""
    live = [r for r in (st.get("rules") or {}).values()
            if r.get("when") and r.get("source") != "explore" and r.get("status") in ("settled", "tentative")
            and (r["status"] == "settled" or int(r.get("n_support") or 0) >= 1) and rc.matches(r["when"], case["facts"])]
    if not live:
        return None
    wants = {(r["decision_action"], json.dumps(r.get("decision_args") or {}, sort_keys=True)) for r in live}
    if len(wants) != 1:
        return None
    return max(live, key=lambda r: int(r.get("n_support") or 0))


class RulebookPlugin(BasePlugin):
    """Puts the rulebook into the executor's system prompt (turn 0). No tool, no later notes."""

    name = "rules"

    def __init__(self, st: dict[str, Any], budget_tokens: int, trace: dict[str, Any] | None = None,
                 explore: bool = False) -> None:
        self.st, self.budget, self.trace = st, int(budget_tokens), trace if trace is not None else {}
        self.explore = bool(explore)

    def brief(self, task: Any) -> str:
        rules = self.st.get("rules") or {}
        text = render(rules, self.budget, self.st, self.explore)
        self.trace.update(tokens=approx_tokens(text) if text else 0, budget=self.budget, rules=len(rules),
                          explore=len(self.st.get("explore") or []) if self.explore and self.st.get("focus") else 0,
                          settled=sum(1 for r in rules.values() if r.get("status") == "settled"),
                          contradicted=sum(1 for r in rules.values() if r.get("status") == "contradicted"),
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
    own_pairs = rc.own_arg_pairs(rec["steps"])  # the case's own ids: arguments that were also lookup arguments
    for s in decisions(rec):
        if not s["args"] and len(decisions(rec)) > 1:
            continue  # a bare closing call next to the decision itself
        a = ", ".join(f"{k}={_kv(v)}" for k, v in s["args"].items() if (str(k), str(v)) not in own_pairs)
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
                   budget_tokens: int, current: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """The learner's material for one block and what the instructions need (an example evidence id). ``current``
    (lines) replaces the CURRENT RULEBOOK section -- the notes baseline shows its own document there; everything
    else is the same text for both learners."""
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
    rules = (st.get("rules") or {}) if current is None else {}
    lines += [""] + (list(current) if current is not None else [
        f"CURRENT RULEBOOK (shown to the agent before every request; {rulebook_tokens(rules)} of "
        f"{budget_tokens} tokens used):"])
    for r in ordered(rules):
        if r.get("when"):
            chk = (f"check: when {rc.when_text(r['when'])}"
                   + (f" (requests from t={r['valid_from']} on"
                      + (f"; NOT COUNTED, {r['n_erased']} earlier request(s) that speak against it, newest: "
                         + "; ".join(f"[{x['id']}] {_shown_case(x)}" for x in r.get("erased") or [])
                         if r.get("n_erased") else "") + ")" if r.get("valid_from") else "")
                   + f" => {r.get('decision_action')}({', '.join(f'{k}={v}' for k, v in (r.get('decision_args') or {}).items())}); "
                   f"{r.get('n_matched', 0)} graded requests inside, {r.get('n_support', 0)} took the decision and "
                   "scored 100")
            if r.get("status") == "contradicted":
                chk += "; CONTRADICTED by " + "; ".join(
                    f"[{x['id']}] t={x['t']} {', '.join(f'{k}={v}' for k, v in x['facts'].items())} -> "
                    f"{x['decision']} scored {x['score']}" for x in r.get("contradicted_by") or [])
            elif r.get("status") != "settled" and r.get("unverified"):
                chk += "; not settled because: " + " | ".join(_cut(str(x), 300) for x in r["unverified"][:3])
        else:
            chk = "check: none (no machine conditions) -- rewrite it with `when` and decision_action"
        lines.append(f"[{r['id']}] {str(r['status']).upper() if r.get('status') == 'contradicted' else r['status']} "
                     f"({chk}) | WHEN {r['applies_to']} | DO {r['rule']}"
                     + (f" | NOT WHEN {r['not_when']}" if r.get("not_when") else ""))
    if not rules and current is None:
        lines.append("(empty)")
    if st.get("retired") and current is None:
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
    """The write side of one session: tool handlers over the state dict, with the machine check and budget checks."""

    def __init__(self, st: dict[str, Any], records: dict[str, dict[str, Any]], *, budget_tokens: int,
                 max_writes: int, block: int, history: list[dict[str, Any]],
                 cases: list[dict[str, Any]] | None = None, kind: str | None = None) -> None:
        self.kind = kind  # focus mode: the request type this session is about (every write is limited to it)
        self.st, self.records, self.budget = st, records, int(budget_tokens)
        self.max_writes, self.block, self.history = int(max_writes), int(block), history
        self.cases = cases if cases is not None else sorted((rc.case_of(r) for r in records.values()),
                                                            key=lambda c: c["t"])
        self.writes = 0
        self.refused = 0      # rule writes the check refused in this session (opens the plain-language note)
        self.pruned = 0       # conditions the system dropped as accidental

    def _refuse(self, msg: str) -> ToolResult:
        self.refused += 1
        if self.kind is not None and self.refused >= FREE_AFTER_REFUSALS:
            msg += (f" || {self.refused} writes were refused in this session: if the check cannot express this "
                    "situation, state it in plain language with note_set (cite the supporting request ids)")
        return ToolResult(False, msg)

    def _decision_tools(self) -> list[str]:
        return sorted({a for c in self.cases for a, _ in c["decisions"]})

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
        bad = [e for e in ev if e not in self.records]
        if bad:
            return ToolResult(False, f"unknown evidence ids {bad[:5]} -- cite only request ids that appear in the "
                                     "material")
        raw_when = a.get("when")
        if self.kind is not None:
            if rid and rule_kind(rules[rid]) not in (None, self.kind):
                return ToolResult(False, f"[{rid}] belongs to another request type ({rule_kind(rules[rid])}); this "
                                         f"session is about [{self.kind}] -- omit rule_id to add a rule")
            if isinstance(raw_when, str):
                try:
                    raw_when = json.loads(raw_when)
                except ValueError:
                    pass
            raw_when = [c for c in (raw_when if isinstance(raw_when, list) else [raw_when] if raw_when else [])
                        if not (isinstance(c, dict) and str(c.get("field", "")).strip() == rc.KIND_FIELD)]
            raw_when = [{"field": rc.KIND_FIELD, "op": "=", "value": self.kind}] + raw_when
        when, errs = rc.normalize_when(raw_when)
        if errs:
            return ToolResult(False, "not written: " + "; ".join(errs[:3]))
        action = str(a.get("decision_action", "") or "").strip()
        known = self._decision_tools()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]*", action):
            return ToolResult(False, "not written: decision_action is required -- the name of the decision tool the "
                                     f"rule prescribes (decision tools used so far: {known})")
        dargs = a.get("decision_args")
        if isinstance(dargs, str):
            try:
                dargs = json.loads(dargs)
            except ValueError:
                dargs = None
        dargs = {str(k): v for k, v in (dargs if isinstance(dargs, dict) else {}).items()
                 if v is not None and not isinstance(v, (dict, list))}
        try:
            since = max(0, int(a.get("since_t") or 0))
        except (TypeError, ValueError):
            since = 0
        probe = {"when": when, "decision_action": action, "decision_args": dargs, "valid_from": 0}
        dropped: list[str] = []
        if self.kind is not None:   # focus mode: accidental conditions and unseen list values go, mechanically
            when, dropped = prune_when(probe, self.cases)
            probe["when"] = when
            self.pruned += len(dropped)
        show = rc.relevant_fields(rules.values(), when)
        n_erased, erased = 0, []
        if since and rc.check(probe, self.cases)["status"] != "contradicted":
            since = 0  # nothing before it speaks against the rule: the whole history counts
        if since:
            # a claimed policy change: accepted only on old-success / new-failure of the SAME situation, never
            # because the unrestricted check is contradicted (that alone says the rule is too wide)
            n_erased, erased = rc.erased_by(probe, self.cases, since, show)
            if not n_erased:
                since = 0  # nothing before it speaks against the rule: since_t would remove nothing
            elif not rc.change_evidence(when, self.cases, since):
                gone = "; ".join(f"[{x['id']}] {_shown_case(x)}" for x in erased) or "none before it"
                return self._refuse(f"not written: since_t={since} is not accepted -- no graded request inside "
                                         "these conditions scored 100 with a decision before it while a request in "
                                         "the SAME situation (same entity, same value of every listed field, not "
                                         "further beyond a numeric bound) scored below 100 with that decision, or 100 with another, from it "
                                         f"on. Nothing shows a policy change; the {n_erased} earlier request(s) "
                                         f"that speak against the rule stay counted (newest: {gone}). They differ "
                                         "from the rule's supports in some looked-up value: narrow `when` to "
                                         "exclude them, or change the decision")
        probe["valid_from"] = since
        errs = rc.write_errors(probe, self.cases, fields=show)
        if self.kind is not None:
            # focus mode: a numeric bound without a graded contrast no longer refuses the write -- the rule is
            # written and stays TENTATIVE for that reason (the same requirement as a settle requirement, S1)
            errs = [e for e in errs if not e.startswith("the bound ")]
        if errs:
            return self._refuse("not written: " + " | ".join(errs[:3]))
        res = rc.check(probe, self.cases)
        ev = ev or (res["support"][-12:] + [i for i in res["matched"] if i not in res["support"]][-12:])
        full = [e for e in ev if self.records[e]["score"] >= 1.0] if all(e in self.records for e in ev) else []
        old = rules.get(rid) if rid else None
        new_id = rid or f"R{int(self.st['seq']) + 1}"
        rule = {"id": new_id, "applies_to": fields["applies_to"][0], "rule": fields["rule"][0],
                "not_when": fields["not_when"][0], "when": when, "valid_from": since, "decision_action": action,
                "decision_args": dargs, "evidence": ev[:24], "status": res["status"], "n_full": len(full),
                "n_zero": len(ev) - len(full), "n_support": len(res["support"]), "n_matched": len(res["matched"]),
                "contradicted_by": [], "unverified": [_cut(str(x), 400) for x in res["unverified"][:4]],
                "confirmed": res["confirmed"], "n_erased": n_erased if since else 0,
                "erased": erased if since else [],
                "created_block": old["created_block"] if old else self.block, "updated_block": self.block}
        trial = {**rules, new_id: rule}
        tok = rulebook_tokens(trial, self.st)
        if tok > self.budget:
            return ToolResult(False, f"not written: the rulebook would take {tok} tokens, the budget is "
                                     f"{self.budget}. Merge rules, state them more compactly or retire one first")
        rules[new_id] = rule
        if not rid:
            self.st["seq"] = int(self.st["seq"]) + 1
        self._changed("replace" if rid else "add", rule, old)
        why = (f"{len(res['matched'])} graded requests inside its conditions"
               + (f" from t={since} on" if since else "") + f", {len(res['support'])} took the decision and scored 100"
               + ("" if res["status"] == "settled" or len(res["support"]) >= rc.MIN_SUPPORT
                  else f"; settled needs {rc.MIN_SUPPORT}")
               + ("" if res["status"] == "settled" or not res["unverified"]
                  else "; not settled because: " + " | ".join(_cut(str(x), 300) for x in res["unverified"][:3]))
               + (f"; since_t={since} accepted, NOT COUNTED: {n_erased} earlier request(s) that speak against it "
                  f"(newest: {'; '.join('[' + x['id'] + '] ' + _shown_case(x) for x in erased)})" if since else "")
               + ("" if action in known else f"; note: no graded request has used the tool {action} yet")
               + (f"; the system DROPPED {'; '.join(dropped)} -- on the graded requests the rule decides the same "
                  "without" if dropped else ""))
        return ToolResult(True, f"{'replaced' if rid else 'added'} [{new_id}] as {res['status']} ({why}); rulebook "
                                f"{tok}/{self.budget} tokens")

    def rule_retire(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up")
        rid = str(a.get("rule_id", "") or "").strip().strip("[]")
        rules = self.st["rules"]
        if rid not in rules:
            return ToolResult(False, f"no active rule {rid!r}; active: {sorted(rules)}")
        if self.kind is not None and rule_kind(rules[rid]) not in (None, self.kind):
            return ToolResult(False, f"[{rid}] belongs to another request type; not retired")
        ev = _str_list(a.get("evidence"))
        bad = [e for e in ev if e not in self.records]
        if bad:
            return ToolResult(False, f"unknown evidence ids {bad[:5]}")
        old = rules.pop(rid)
        gone = {**old, "reason": _cut(_one_line(a.get("reason")), 200), "retired_block": self.block,
                "retire_evidence": ev[:12]}
        self.st["retired"] = (self.st.get("retired") or [])[-11:] + [gone]
        self._changed("retire", gone, old)
        return ToolResult(True, f"retired [{rid}]; rulebook {rulebook_tokens(rules, self.st)}/{self.budget} tokens")

    # ---- plain-language notes (unchecked) ----
    def note_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.kind is None:
            return ToolResult(False, "notes exist only in a session about one request type")
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up")
        text = _one_line(a.get("text"))
        why = _one_line(a.get("not_checkable_because"))
        if not text:
            return ToolResult(False, "text is required")
        if len(text) > FREE_CHARS:
            return ToolResult(False, f"text is {len(text)} characters; at most {FREE_CHARS}")
        if self.refused < FREE_AFTER_REFUSALS and len(why) < 15:
            return ToolResult(False, "not written: a note is for what the check cannot express or keeps refusing -- "
                                     f"either {FREE_AFTER_REFUSALS} rule_set writes were refused in this session "
                                     f"({self.refused} so far), or say in not_checkable_because what `when` cannot "
                                     "state. Try rule_set first")
        mine = {c["id"] for c in self.cases if c["facts"].get(rc.KIND_FIELD) == self.kind}
        ev = [e for e in _str_list(a.get("evidence")) if e in self.records]
        if not [e for e in ev if e in mine]:
            return ToolResult(False, "not written: cite in evidence at least one graded request of this type that "
                                     "supports the note (ids as in the material)")
        notes = self.st.setdefault("free", {}).setdefault(self.kind, [])
        nid = str(a.get("note_id", "") or "").strip().strip("[]")
        old = next((x for x in notes if x["id"] == nid), None) if nid else None
        if nid and old is None:
            return ToolResult(False, f"no note {nid!r} of this type; notes: {[x['id'] for x in notes]}")
        if old is None and len(notes) >= FREE_MAX_PER_KIND:
            return ToolResult(False, f"this type already has {FREE_MAX_PER_KIND} notes; replace one (note_id) or "
                                     "retire one first")
        new = {"id": nid or f"N{int(self.st['seq']) + 1}", "text": text, "evidence": ev[:12], "why": why[:200],
               "after_refusals": self.refused, "block": self.block}
        keep = copy.deepcopy(notes)
        if old is not None:
            notes[notes.index(old)] = new
        else:
            notes.append(new)
        tok = rulebook_tokens(self.st["rules"], self.st)
        if tok > self.budget:
            self.st["free"][self.kind] = keep
            return ToolResult(False, f"not written: the rulebook would take {tok} tokens, the budget is {self.budget}")
        if old is None:
            self.st["seq"] = int(self.st["seq"]) + 1
        self._changed("note", {"id": new["id"], "kind": self.kind, **new}, old)
        return ToolResult(True, f"note [{new['id']}] written (shown to the agent as unchecked); rulebook "
                                f"{tok}/{self.budget} tokens")

    def note_retire(self, s: Any, a: dict[str, Any]) -> ToolResult:
        nid = str(a.get("note_id", "") or "").strip().strip("[]")
        notes = (self.st.get("free") or {}).get(self.kind or "", [])
        old = next((x for x in notes if x["id"] == nid), None)
        if old is None:
            return ToolResult(False, f"no note {nid!r} of this type; notes: {[x['id'] for x in notes]}")
        notes.remove(old)
        if not notes:
            self.st["free"].pop(self.kind, None)
        self._changed("note_retire", {"id": nid, "kind": self.kind}, old)
        return ToolResult(True, f"note [{nid}] removed")

    # ---- the combination rule of a multi-part type ----
    def combine_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up")
        view = parts_setup(self.st, self.kind, self.cases) if self.kind is not None else None
        if view is None:
            return ToolResult(False, "this request type has no parts (no list of alternatives / lines in its first "
                                     "lookup), or no single-request type matches its parts")
        mode = str(a.get("mode", "") or "").strip()
        if mode not in rc.COMBO_MODES:
            return ToolResult(False, f"mode must be one of {list(rc.COMBO_MODES)}")
        da = str(a.get("decision_action", "") or "").strip()
        ia = str(a.get("index_arg", "") or "").strip()
        if not da or not ia:
            return ToolResult(False, "decision_action (the tool that decides the multi-part request) and index_arg "
                                     "(the argument / entry key that names a part) are required")
        combo: dict[str, Any] = {"mode": mode, "decision_action": da, "index_arg": ia, "part_kind": view["pk"],
                                 "member": view["member"], "unit": view["unit"]}
        if mode == "first_pass":
            combo["pass_decision"] = str(a.get("pass_decision", "") or "").strip()
            combo["fallback"] = "part1" if str(a.get("fallback", "part1") or "").strip() == "part1" else "none"
            if not combo["pass_decision"]:
                return ToolResult(False, "pass_decision is required: the single-request decision tool that means a "
                                         "part can be carried out")
        else:
            ia_map = a.get("item_actions")
            if isinstance(ia_map, str):
                try:
                    ia_map = json.loads(ia_map)
                except ValueError:
                    ia_map = None
            combo["list_arg"] = str(a.get("list_arg", "") or "").strip()
            combo["action_key"] = str(a.get("action_key", "action") or "action").strip()
            combo["item_actions"] = {str(k): str(v) for k, v in (ia_map if isinstance(ia_map, dict) else {}).items()}
            if not combo["list_arg"] or not combo["item_actions"]:
                return ToolResult(False, "list_arg (the argument holding one entry per part) and item_actions "
                                         "({single-request decision tool: the entry's action}) are required")
        rows = combo_rows(self.st, self.kind, self.cases, view)
        res = rc.combo_check(combo, rows)
        if res["status"] == "contradicted":
            self.refused += 1
            by_id = {r["case"]["id"]: r for r in rows}
            bad = [f"[{i}] took {rc.decision_text(by_id[i]['case']) if by_id[i]['case']['decisions'] else by_id[i]['case'].get('calls')}"
                   f" scored {round(100 * by_id[i]['case']['score'])}: {'; '.join(res['why'].get(i) or [])}"
                   for i in (res["contra_other"] + res["contra_same"])[-3:]]
            return ToolResult(False, "not written: contradicted by graded multi-part requests -- " + " | ".join(bad)
                              + ". Either the combination is another one, or a rule of the parts' type "
                                f"[{view['pk']}] is wrong for a part (repair it in that type's session)")
        old = (self.st.get("combos") or {}).get(self.kind)
        combo.update(id=old["id"] if old else f"C{int(self.st['seq']) + 1}", status=res["status"],
                     n_support=len(res["support"]), n_matched=len(res["matched"]), contradicted_by=[],
                     note=_cut(_one_line(a.get("note")), 160), block=self.block)
        keep = copy.deepcopy(self.st.get("combos") or {})
        self.st.setdefault("combos", {})[self.kind] = combo
        tok = rulebook_tokens(self.st["rules"], self.st)
        if tok > self.budget:
            self.st["combos"] = keep
            return ToolResult(False, f"not written: the rulebook would take {tok} tokens, the budget is {self.budget}")
        if not old:
            self.st["seq"] = int(self.st["seq"]) + 1
        self._changed("combine", {**combo, "kind": self.kind}, old)
        return ToolResult(True, f"combination [{combo['id']}] written as {res['status']}: {len(res['matched'])} graded "
                                f"multi-part requests, {len(res['support'])} agree with it and scored 100; shown as: "
                                f"{combo_line(self.kind, combo)}")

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
                         "rule": {**s, "description": "a SHORT note shown to the agent after the rendered "
                                  "'WHEN <conditions> DO <decision call>': what the call itself cannot say; for a "
                                  "tentative rule what already scored 0 and what to try "
                                  f"(<= {RULE_CHARS} chars)"},
                         "not_when": {**s, "description": "where the rule does NOT apply (optional)"},
                         "when": {"type": "array", "description": "the same situation as machine-checkable "
                                  "conditions over looked-up fields; all must hold",
                                  "items": {"type": "object", "properties": {
                                      "field": {**s, "description": "a looked-up field as named in the table "
                                                "(<lookup>.<field> when two lookups return the name)"},
                                      "op": {**s, "enum": list(rc.OPS)},
                                      "value": {"description": "a string or number; a list for in / not_in"}},
                                      "required": ["field", "op", "value"]}},
                         "decision_action": {**s, "description": "name of the decision tool the rule prescribes"},
                         "decision_args": {"type": "object", "description": "its arguments other than the case's "
                                           "own id, e.g. {\"reason\": \"...\"}"},
                         "since_t": {"type": "integer", "description": "ONLY for a policy change: the t of the first "
                                     "request under the new policy; earlier requests are not counted. Refused "
                                     "unless the same situation scored 100 with a decision before it and below "
                                     "100 with that decision (or 100 with another) from it on"},
                         "evidence": {**sl, "description": "request ids from the material (optional)"}},
                      "required": ["applies_to", "rule", "when", "decision_action"]}, self.rule_set),
            ToolSpec("rule_retire", "Remove a rule the evidence refutes or that another rule now covers.",
                     {"type": "object", "properties": {"rule_id": s, "reason": s, "evidence": sl},
                      "required": ["rule_id", "reason"]}, self.rule_retire)] + self._focus_tools()

    def plan_rank(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        """The learner proposes, the system stores and executes: one ranking per region (``explore.plan``)."""
        from . import explore_run as xr  # noqa: PLC0415
        region = _one_line(args.get("region"))
        open_ = xr.open_regions(self.st, self.kind)
        hit = next((r for r in open_ if r["region"] == region or r["region"].startswith(region)
                    or region.startswith(r["region"])), None)
        if hit is None:
            return ToolResult(False, "no such unsolved region of this type; the regions are: "
                              + " || ".join(r["region"] for r in open_)[:900])
        rank = self.st["xp"].setdefault("rank", {})
        if hit["region"] in rank:
            return ToolResult(False, "this region already has its ranking (one per region)")
        order = [d for d in (_one_line(x) for x in _str_list(args.get("decisions"))) if d in hit["untried"]]
        if not order:
            return ToolResult(False, "none of these is an untried decision of the region; untried: "
                              + "; ".join(hit["untried"])[:900])
        rank[hit["region"]] = {"order": order, "why": _cut(_one_line(args.get("reason")), 200), "block": self.block}
        return ToolResult(True, f"stored: in {hit['region']} the system will try {'; '.join(order)} (after what scored "
                                "100 in neighbouring regions and what the documents attach to the region's fields)")

    def _focus_tools(self) -> list[ToolSpec]:
        if self.kind is None:
            return []
        s, sl = {"type": "string"}, {"type": "array", "items": {"type": "string"}}
        out = [
            ToolSpec("note_set", "Write (or with note_id replace) a plain-language note for this request type: what "
                     "the machine check cannot express or refused twice. Shown to the agent marked as unchecked.",
                     {"type": "object", "properties": {
                         "text": {**s, "description": f"the situation and what to do, <= {FREE_CHARS} chars"},
                         "evidence": {**sl, "description": "graded request ids of this type that support it"},
                         "not_checkable_because": {**s, "description": "what `when` cannot state (needed unless "
                                                   "two rule_set writes were refused in this session)"},
                         "note_id": {**s, "description": "id of the note to replace (optional)"}},
                      "required": ["text", "evidence"]}, self.note_set),
            ToolSpec("note_retire", "Remove a plain-language note.",
                     {"type": "object", "properties": {"note_id": s}, "required": ["note_id"]}, self.note_retire)]
        if self.st.get("xp") is not None:
            out.append(ToolSpec(
                "plan_rank", "Propose, ONCE per unsolved region listed under UNSOLVED REGIONS, the order in which the "
                "system should try the untried decisions there. The system stores it and runs the trials itself.",
                {"type": "object", "properties": {
                    "region": {**s, "description": "the region exactly as listed (copy its text)"},
                    "decisions": {**sl, "description": "untried decisions, most promising first, written as listed "
                                                       "(e.g. escalate_case(reason=daily_cap))"},
                    "reason": {**s, "description": "one line: why this order"}},
                 "required": ["region", "decisions", "reason"]}, self.plan_rank))
        if parts_setup(self.st, self.kind, self.cases) is not None:
            out.append(ToolSpec(
                "combine_set", "Write (or replace) the COMBINATION rule of this multi-part request type: how the "
                "decisions of the single parts give the decision of the whole request. It is checked against "
                "every graded multi-part request of this type.",
                {"type": "object", "properties": {
                    "mode": {**s, "enum": list(rc.COMBO_MODES), "description": "first_pass: carry out the first "
                             "part whose own decision is pass_decision; each: one entry per part with its own "
                             "decision"},
                    "decision_action": {**s, "description": "the tool that decides the multi-part request"},
                    "index_arg": {**s, "description": "the argument (first_pass) or entry key (each) naming a part"},
                    "pass_decision": {**s, "description": "first_pass: the single-request decision tool that means "
                                      "the part can be carried out"},
                    "fallback": {**s, "enum": ["part1", "none"], "description": "first_pass, no part passes: part1 "
                                 "= the whole request takes the decision of part 1"},
                    "list_arg": {**s, "description": "each: the argument holding the entries"},
                    "action_key": {**s, "description": "each: the entry key of the action (default action)"},
                    "item_actions": {"type": "object", "description": "each: {single-request decision tool: the "
                                     "entry's action value}"},
                    "note": {**s, "description": "optional short note"}},
                 "required": ["mode", "decision_action", "index_arg"]}, self.combine_set))
        return out


# ================================================================================================ accidental conditions
def prune_when(rule: dict[str, Any], cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Mechanical removal of ACCIDENTAL conditions (one state, one tier that merely happened to occur; they
    fragment the rulebook). A condition is dropped when the graded requests show that the rule holds without it:
    dropping it lets in at least one graded request that took the rule's decision and scored 100, and none on
    which the rule would be wrong (its decision below 100, or another decision at 100). A condition whose removal
    would let in a request the rule gets wrong stays; so does one with nothing at all outside it (no evidence
    either way -- first tried in the smoke run of round 4 as "drop unless a request speaks against it", which
    removed documented conditions such as a payee-age bound while no request outside it had been graded yet).
    A listed value without a 100 of its own next to values that have one leaves the list. Never applied to the
    request type or to a rule that has no full score of its own. -> (conditions, what was dropped)"""
    when = [dict(c) for c in rule["when"]]
    res = rc.check({**rule, "when": when}, cases)
    if res["status"] == "contradicted" or not res["support"]:
        return when, []
    dropped: list[str] = []
    by_id = {c["id"]: c for c in cases}
    for c in list(when):
        if c["field"] == rc.KIND_FIELD or len(when) <= 1:
            continue
        trial = [x for x in when if x is not c]
        now = rc.check({**rule, "when": when}, cases)
        r2 = rc.check({**rule, "when": trial}, cases)
        if r2["status"] == "contradicted" or not (set(r2["support"]) - set(now["support"])):
            continue
        when = trial
        dropped.append(rc.cond_text(c))
    res = rc.check({**rule, "when": when}, cases)
    for c in when:   # then list values
        if c["op"] != "in" or c["field"] == rc.KIND_FIELD:
            continue
        sup = [by_id[i] for i in res["support"]]
        keep = [v for v in c["value"] if any(rc.holds({"field": c["field"], "op": "=", "value": v}, k["facts"]) is True
                                             for k in sup)]
        if keep and len(keep) < len(c["value"]):
            dropped.append(f"{c['field']} value(s) {[v for v in c['value'] if v not in keep]} (no 100 of their own)")
            c["value"] = keep
    return when, dropped


# ================================================================================================ multi-part requests
def _base_kind(kind: str) -> str:
    return ", ".join(p for p in kind.split(", ") if not p.startswith("with "))


def parts_setup(st: dict[str, Any], kind: str | None, cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    """For a multi-part request type: the member that lists its parts and the single-request type a part is
    judged as. That type is the same type without the multi-part marker when it exists; otherwise the
    single-request type whose first-lookup fields the parts' own fields overlap most (a batch line with payee and
    amount is a transfer). Cached in ``st["part_kinds"]`` (the guard reads it while serving). None: no parts."""
    spec = st.get("kind_spec")
    if not kind or not spec:
        return None
    mine = [c for c in cases if c["facts"].get(rc.KIND_FIELD) == kind]
    member = next((m for c in mine if (m := rc.composite_member(c, spec))), None)
    if member is None:
        return None
    kinds = by_kind(cases)
    singles = [k for k in kinds if not any(p.startswith("with ") for p in k.split(", "))]
    pk = _base_kind(kind) if _base_kind(kind) in singles else None
    if pk is None:
        keys = {k for c in mine for m in (c.get("parts") or {}).get(member) or [] for k in m}
        score = {}
        for k in singles:
            cs = [c for c in kinds[k] if (c.get("first") or {}).get("tool") == spec["tool"]]
            n: dict[str, int] = {}
            for c in cs:
                for f in c["facts"]:
                    if f.startswith(spec["tool"] + ".") and "/" not in f and "@" not in f:
                        n[f[len(spec["tool"]) + 1:]] = n.get(f[len(spec["tool"]) + 1:], 0) + 1
            score[k] = len(keys & {f for f, m in n.items() if m >= 0.5 * len(cs)}) if cs else 0
        top = sorted(score.items(), key=lambda kv: -kv[1])
        if top and top[0][1] >= 2 and (len(top) == 1 or top[0][1] > top[1][1]):
            pk = top[0][0]
    if pk is None:
        pk = (st.get("part_kinds") or {}).get(kind, {}).get("pk")
        if pk is None:
            return None
    unit = member[:-1] if member.endswith("s") and len(member) > 3 else "part"
    out = {"member": member, "pk": pk, "unit": unit, **part_sources(spec, mine, member, kinds.get(pk, []))}
    st.setdefault("part_kinds", {})[kind] = out
    return out


def view_of(st: dict[str, Any], kind: str) -> dict[str, Any] | None:
    """The parts setup of a multi-part type as cached in the state; one written before ``part_sources`` existed
    is completed from the stored cases (a frozen snapshot at test)."""
    view = (st.get("part_kinds") or {}).get(kind)
    if view and "lookups" not in view and st.get("kind_spec"):
        cs = list((st.get("cases") or {}).values())
        view.update(part_sources(st["kind_spec"], [c for c in cs if c["facts"].get(rc.KIND_FIELD) == kind],
                                 view["member"], [c for c in cs if c["facts"].get(rc.KIND_FIELD) == view["pk"]]))
    return view


def part_sources(spec: dict[str, Any], multi: list[dict[str, Any]], member: str, singles: list[dict[str, Any]]
                 ) -> dict[str, Any]:
    """Where a part's facts come from, read off the single requests of the parts' type:
      alias    {field: the part's own field that states the same thing} -- two fields that had the same value in
               every single request, and every part with its own lookup, that had both (at least three, with at
               least two different values): the
               payee's ``added_days_ago`` is the case's ``payee_added_days_ago``. A rule on the one holds on a part
               that only has the other.
      lookups  {field: [lookup tool, its argument]} for fields that a lookup about the part answers -- the
               argument is one of the part's own fields (``get_payee_details(payee_id)``): what to call for a part
               when a rule needs the field and it was not looked up."""
    tool = spec["tool"]
    keys = sorted({k for c in multi for m in (c.get("parts") or {}).get(member) or [] for k in m})
    alias: dict[str, str] = {}
    lookups: dict[str, list[str]] = {}
    for c in singles:
        for lk_tool, args, flat in c.get("lk") or []:
            if lk_tool == tool:
                continue
            arg = next((a for a in args if a in keys), None)
            if arg is not None:
                for f in flat:
                    lookups.setdefault(f, [lk_tool, arg])
    for f in lookups:
        for k in keys:
            if f == k:
                continue
            pairs = [(c["facts"].get(f"{lookups[f][0]}.{f}"), c["facts"].get(f"{tool}.{k}")) for c in singles]
            # ... and the parts of the multi-part requests themselves, where the part's own lookup was made
            pairs += [(p["facts"].get(f"{lookups[f][0]}.{f}"), p["member"].get(k))
                      for c in multi for p in rc.part_cases(c, member)]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if len(pairs) >= 3 and len({str(a) for a, _ in pairs}) >= 2 and all(rc._same(a, b) for a, b in pairs):
                alias[f] = k
    return {"alias": alias, "lookups": {f: v for f, v in lookups.items() if f not in keys}}


def part_rule(st: dict[str, Any], pk: str, facts: dict[str, Any], *, binding: bool = False) -> dict[str, Any] | None:
    """The single-request rule that decides a part: the most specific live rule of the parts' type whose
    conditions hold on the part's own facts (``binding``: only a settled rule or one with a full score of its
    own), or None -- then the documents decide."""
    f = {**facts, rc.KIND_FIELD: pk}
    live = [r for r in (st.get("rules") or {}).values() if r.get("when") and r.get("decision_action")
            and r.get("status") in ("settled", "tentative") and rule_kind(r) == pk and rc.matches(r["when"], f)
            and (not binding or r["status"] == "settled" or int(r.get("n_support") or 0) >= 1)]
    return max(live, key=lambda r: (len(r["when"]), r["status"] == "settled", int(r["id"][1:]))) if live else None


def parts_of_case(st: dict[str, Any], case: dict[str, Any], view: dict[str, Any], *, binding: bool = False
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any] | None]]:
    parts = rc.part_cases(case, view["member"])
    for p in parts:   # a field the part states under another name (``part_sources``)
        for f, k in (view.get("alias") or {}).items():
            if f not in p["facts"] and k in p["facts"]:
                p["facts"][f] = p["facts"][k]
    return parts, [part_rule(st, view["pk"], p["facts"], binding=binding) for p in parts]


def parts_missing(st: dict[str, Any], view: dict[str, Any], parts: list[dict[str, Any]]) -> list[str]:
    """The lookups still to make for the parts of a request: for every field a live rule of the parts' type
    conditions on, that a part does not have and that a lookup about the part answers -- the call, once."""
    need = {f.strip() for r in (st.get("rules") or {}).values() if rule_kind(r) == view["pk"]
            and r.get("status") in ("settled", "tentative")
            for c in r.get("when") or [] if c["field"] != rc.KIND_FIELD
            for f in re.split(r"(?<=.)[+-]", c["field"].rsplit(".", 1)[-1])}
    calls: list[str] = []
    for p in parts:
        for f in sorted(need):
            src = (view.get("lookups") or {}).get(f)
            if src and f not in p["facts"] and src[1] in p["member"]:
                call = f"{src[0]}({src[1]}={p['member'][src[1]]})"
                if call not in calls:
                    calls.append(call)
    return calls


def _outs(rules: list[dict[str, Any] | None]) -> list[tuple[str, dict[str, Any]] | None]:
    return [None if r is None else (r["decision_action"], dict(r.get("decision_args") or {})) for r in rules]


def combo_rows(st: dict[str, Any], kind: str, cases: list[dict[str, Any]], view: dict[str, Any]
               ) -> list[dict[str, Any]]:
    """Per multi-part case of a type: its parts, the live rule that decides each (``rules``, what the learner and
    the executor are shown) and the per-part decisions the CHECK of a combination counts (``outs``): only those of
    binding rules -- settled, or with a full score of their own. A guess that has never scored says nothing
    about whether the combination is right (in the first counted streams such guesses got correct combinations
    refused)."""
    rows = []
    for c in cases:
        if c["facts"].get(rc.KIND_FIELD) != kind or not (c.get("parts") or {}).get(view["member"]):
            continue
        parts, rules = parts_of_case(st, c, view)
        bound = [r if r is not None and (r["status"] == "settled" or int(r.get("n_support") or 0) >= 1) else None
                 for r in rules]
        bound = [b if b is not None else part_rule(st, view["pk"], p["facts"], binding=True)
                 for b, p in zip(bound, parts)]
        rows.append({"case": c, "parts": parts, "rules": rules, "outs": _outs(bound)})
    return rows


def combo_candidate(rows: list[dict[str, Any]], pk_cases: list[dict[str, Any]], view: dict[str, Any]
                    ) -> dict[str, Any] | None:
    """A combination rule read off the recorded multi-part decisions (ready ``combine_set`` arguments; the check
    decides): a decision call with one entry per part is ``each``; one that names a part is ``first_pass``."""
    tools: dict[str, int] = {}
    for c in pk_cases:
        if c["score"] >= 1.0:
            for a, _ in c["decisions"][:1]:
                tools[a] = tools.get(a, 0) + 1
    order = sorted(tools, key=lambda k: (-tools[k], k))
    for r in sorted(rows, key=lambda r: -r["case"]["score"]):
        keys = {k for p in r["parts"] for k in p["member"]}
        for a, args in r["case"].get("calls") or []:
            for k, v in (args or {}).items():
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    ik = next((x for x in v[0] if x in keys), None)
                    vals = {str(x.get(kk)) for x in v for kk in x if kk != ik}
                    ak = next((kk for kk in v[0] if kk != ik and all(kk in x for x in v)), None)
                    if ik is None or ak is None:
                        continue
                    acts = sorted({str(x.get(ak)) for rr in rows for aa, ag in rr["case"].get("calls") or []
                                   if aa == a for x in (ag.get(k) or []) if isinstance(x, dict)})
                    m = {t: next((v_ for v_ in acts if t.startswith(v_) or v_ in t.split("_")), None)
                         for t in sorted(set(order) | {t for c in pk_cases for t, _ in c["decisions"][:1]})}
                    del vals
                    return {"mode": "each", "decision_action": a, "list_arg": k, "index_arg": ik, "action_key": ak,
                            "item_actions": {t: v_ for t, v_ in m.items() if v_}}
                if k in keys and isinstance(v, int) and order:
                    # which single decision means "this part is carried out": the first, in the order
                    # (calls without arguments of their own first, then the most frequent), that the recorded
                    # multi-part requests do not contradict
                    bare = {t: sum(1 for c in pk_cases for x, g in c["decisions"][:1] if x == t and not g)
                            for t in order}
                    best = None
                    for t in sorted(order, key=lambda t: (-(bare[t] / max(1, tools[t])), -tools[t], t)):
                        cand = {"mode": "first_pass", "decision_action": a, "index_arg": k, "pass_decision": t,
                                "fallback": "part1"}
                        best = best or cand
                        if rc.combo_check(cand, rows)["status"] != "contradicted":
                            return cand
                    return best
    return None


def _part_line(p: dict[str, Any], r: dict[str, Any] | None, fields: list[str], pk: str) -> str:
    kv = ", ".join(f"{k}={p['facts'][k]}" for k in fields if k in p["facts"])
    return (f"{p['label']}: {kv} -> "
            + (f"[{r['id']}] {rc.call_text(r['decision_action'], r.get('decision_args'))}"
               + ("" if r.get("status") == "settled" else " (tentative)") if r is not None
               else f"no rule of [{pk}] matches (the documents decide)"))


def part_fields(st: dict[str, Any], view: dict[str, Any], parts: list[dict[str, Any]], limit: int = 7) -> list[str]:
    """The facts a part is shown with: its own fields, then what the rules of its type condition on."""
    own = [k for k in (parts[0]["member"] if parts else {}) if k != parts[0].get("key")]
    cond = [f.strip() for r in (st.get("rules") or {}).values() if rule_kind(r) == view["pk"]
            for c in r.get("when") or [] if c["field"] != rc.KIND_FIELD
            for f in re.split(r"(?<=.)[+-]", c["field"])]
    return list(dict.fromkeys(own + cond))[:limit]


def parts_text(st: dict[str, Any], kind: str, cases: list[dict[str, Any]], *, limit: int = 10) -> str:
    """Section G of a multi-part type's material: each graded multi-part request as parts with their own facts,
    the rule of the parts' type that decides each part, the recorded decision and the score."""
    view = parts_setup(st, kind, cases)
    if view is None:
        return ""
    rows = combo_rows(st, kind, cases, view)
    combo = (st.get("combos") or {}).get(kind)
    L = [f"G. PARTS. A request of this type consists of several {view['unit']}s; each {view['unit']} on its own is a "
         f"[{view['pk']}] request and is judged by the rules of THAT type with its own facts (the lookups about that "
         f"{view['unit']}). The COMBINATION rule says how the per-part decisions give the decision of the whole "
         "request; write or repair it with combine_set (checked against the requests below). Rules about a single "
         f"part belong to the [{view['pk']}] session, not here."]
    if combo:
        L.append(f"  Current combination [{combo['id']}] ({combo.get('status')}; {combo.get('n_support', 0)} of "
                 f"{combo.get('n_matched', 0)} agree and scored 100): {rc.combo_text(combo, view['unit'])}"
                 + ("; CONTRADICTED by " + "; ".join(f"[{x['id']}] {x['why']}" for x in combo.get("contradicted_by") or [])
                    if combo.get("status") == "contradicted" else ""))
    else:
        cand = combo_candidate(rows, [c for c in cases if c["facts"].get(rc.KIND_FIELD) == view["pk"]], view)
        L.append("  No combination rule yet."
                 + (f" Read off the recorded decisions (ready combine_set arguments; verify against the documents): "
                    f"{json.dumps(cand, ensure_ascii=False)}" if cand else ""))
    for r in rows[-limit:]:
        c = r["case"]
        fields = part_fields(st, view, r["parts"])
        call = "; ".join(f"{a}({json.dumps(x, ensure_ascii=False, default=str)[:300]})" for a, x in c.get("calls") or []) \
            or "(no decision)"
        L.append(f"  [{c['id']}] t={c['t']} score {round(100 * c['score'])} | decided: {call}")
        L += ["    " + _part_line(p, x, fields, view["pk"]) for p, x in zip(r["parts"], r["rules"])]
    return "\n".join(L)


def parts_as_seen_by(st: dict[str, Any], pk: str, cases: list[dict[str, Any]], *, limit: int = 5) -> str:
    """Section H of a single-request type's material: the multi-part requests whose parts are judged by this
    type's rules and that scored below 100 -- a missing or wrong rule for one part fails the whole request."""
    L: list[str] = []
    for kind, view in sorted((st.get("part_kinds") or {}).items()):
        if view.get("pk") != pk:
            continue
        rows = [r for r in combo_rows(st, kind, cases, view) if r["case"]["score"] < 1.0][-limit:]
        for r in rows:
            c = r["case"]
            fields = part_fields(st, view, r["parts"])
            call = "; ".join(f"{a}({json.dumps(x, ensure_ascii=False, default=str)[:240]})" for a, x in c.get("calls") or [])
            L.append(f"  [{c['id']}] [{kind}] t={c['t']} score {round(100 * c['score'])} | decided: {call}")
            L += ["    " + _part_line(p, x, fields, pk) for p, x in zip(r["parts"], r["rules"])]
    if not L:
        return ""
    return ("H. PARTS of multi-part requests are judged by the rules of THIS type (each part with its own facts). "
            "These multi-part requests scored below 100 -- one wrongly judged part fails the whole request; check "
            "whether a rule of this type is missing or wrong for a part (they are not counted in the check):\n"
            + "\n".join(L))


def recheck_combos(st: dict[str, Any], cases: list[dict[str, Any]], *, block: int | None = None
                   ) -> list[dict[str, Any]]:
    changes = []
    for kind, combo in (st.get("combos") or {}).items():
        view = parts_setup(st, kind, cases)
        if view is None:
            continue
        rows = combo_rows(st, kind, cases, view)
        res = rc.combo_check(combo, rows)
        cb = [{"id": i, "why": "; ".join(res["why"].get(i) or [])} for i in (res["contra_other"] + res["contra_same"])[-2:]]
        combo["n_support"], combo["n_matched"] = len(res["support"]), len(res["matched"])
        if res["status"] != combo.get("status") or cb != (combo.get("contradicted_by") or []):
            changes.append({"block": block, "op": "auto", "id": combo["id"], "from": combo.get("status"),
                            "to": res["status"], "contradicted_by": cb, "n_support": combo["n_support"]})
            combo["status"], combo["contradicted_by"] = res["status"], cb
            st["version"] = int(st.get("version", 0)) + 1
            changes[-1]["version"] = st["version"]
    return changes


# ================================================================================================ cases and recheck
def cases_of(root: Path, st: dict[str, Any]) -> list[dict[str, Any]]:
    """The checkable form of every graded episode, oldest first (kept in the state; rebuilt from the record files
    for a state written before cases existed)."""
    cs = st.setdefault("cases", {})
    for i in st.get("episodes") or []:
        if i not in cs or cs[i].get("v") != rc.CASE_V:  # absent, or stored in an older checkable form
            r = load_record(root, i)
            if r is not None:
                cs[i] = rc.case_of(r)
    return with_kinds(st, sorted((cs[i] for i in st.get("episodes") or [] if i in cs), key=lambda c: c["t"]))


def with_kinds(st: dict[str, Any], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Focus mode: every case carries its request type as the fact ``rulecheck.KIND_FIELD``. What a type is made
    of (``rulecheck.kind_spec``) is recomputed while few cases exist and kept from ``KIND_FREEZE_CASES`` on; a
    member that marks a multi-part request is added whenever it first shows up. A rule bound to a type that no
    longer exists after a redefinition is retired by the next block session (``run_focus``)."""
    if not st.get("focus"):
        return cases
    spec = st.get("kind_spec")
    if len(cases) >= rc.KIND_MIN_CASES and (spec is None or (spec.get("n", 0) < rc.KIND_FREEZE_CASES
                                                             and len(cases) > spec.get("n", 0))):
        new = rc.kind_spec(cases)
        if new is not None:
            if spec is not None:
                new["rare"] = sorted(set(new["rare"]) | set(spec.get("rare") or []))
            spec = st["kind_spec"] = new
    elif spec is not None and len(cases) > 1:
        more = sorted(set(spec.get("rare") or []) | set(rc.rare_members(cases, spec["tool"])))
        if more != spec.get("rare"):
            spec["rare"] = more
    if spec is not None and len(cases) > 1 and int(spec.get("intent_n", 0)) < len(cases) <= rc.INTENT_FREEZE_CASES:
        # typing by INTENT (what the request asks for, from its wording and the decision tools attempted): looked
        # for with every new case up to INTENT_FREEZE_CASES; once found it stays and only its word counts are
        # refreshed. A rule bound to a type of the older definition is moved or retired by the next session.
        m = rc.intent_model(cases)
        spec["intent_n"] = len(cases)
        if m is not None:
            spec["intent"] = m
    for c in cases:
        c["facts"][rc.KIND_FIELD] = rc.kind_of(c, spec)
    if st.get("xp"):   # systematic exploration: the generic features of the request text are facts of the case
        from . import explore_run as xr  # noqa: PLC0415
        xr.annotate(st, cases)
    return cases


def by_kind(cases: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        out.setdefault(str(c["facts"].get(rc.KIND_FIELD, "any")), []).append(c)
    return out


def recheck(st: dict[str, Any], cases: list[dict[str, Any]], *, block: int | None = None) -> list[dict[str, Any]]:
    """Repeat the machine check of every rule that has conditions; update status, counts and the contradicting
    cases. -> the status changes (also appended to nothing here: the caller logs them)."""
    rules = st.get("rules") or {}
    fields = rc.relevant_fields(rules.values())
    changes = []
    for r in rules.values():
        if not r.get("when"):
            continue  # a rule from before the check existed keeps the class it was written with
        res = rc.check(r, cases)  # with every settle requirement: nothing is promoted that could not be written
        cb = rc.contradictions(r, res, cases, fields) if res["status"] == "contradicted" else []
        r["n_support"], r["n_matched"] = len(res["support"]), len(res["matched"])
        r["unverified"] = [_cut(str(x), 400) for x in res["unverified"][:4]]
        r["confirmed"] = res["confirmed"]
        if res["status"] != r.get("status") or [x["id"] for x in cb] != [x["id"] for x in r.get("contradicted_by") or []]:
            changes.append({"block": block, "op": "auto", "id": r["id"], "from": r.get("status"),
                            "to": res["status"], "contradicted_by": cb, "n_support": r["n_support"],
                            "unverified": r["unverified"]})
            r["status"], r["contradicted_by"] = res["status"], cb
            st["version"] = int(st.get("version", 0)) + 1
            changes[-1]["version"] = st["version"]
    if st.get("combos"):
        changes += recheck_combos(st, cases, block=block)
    return changes


def _log_history(root: Path, items: list[dict[str, Any]]) -> None:
    if not items:
        return
    d = Path(root) / "rules"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "history.jsonl", "a", encoding="utf-8") as f:
        for h in items:
            f.write(json.dumps(h, ensure_ascii=False, default=str) + "\n")


# ================================================================================================ settled-rule guard
def _at_least_as_specific(r: dict[str, Any], s: dict[str, Any]) -> bool:
    """``r`` conditions on every field ``s`` conditions on (both hold on the case at hand, so ``r``'s situation is
    the same one or a part of it)."""
    bare = lambda x: {c["field"].rsplit(".", 1)[-1] for c in x.get("when") or []}  # noqa: E731
    return bare(s) <= bare(r)


def guard_decision(st: dict[str, Any], steps: list[dict[str, Any]], action: str, args: dict[str, Any],
                   instruction: str = "") -> dict[str, Any] | None:
    """The settled rule that speaks against a decision call about to be made, or None. ``steps`` are the running
    episode's actions so far in record form (``episode_record``'s steps). It answers only when (a) at least one
    SETTLED rule's conditions hold on the facts looked up in THIS episode (a field that was not looked up is
    unknown: the rule does not hold), (b) all such settled rules prescribe one and the same decision, and (c) the
    call is not backed by evidence of its own: it agrees with no settled rule whose conditions hold, and with no
    tentative rule that has at least one full score of its own AND is at least as specific as every settled rule
    it goes against. A guess without a single 100, or a wider one, does not silence a settled rule."""
    case = rc.case_of({"id": "now", "t": 0, "score": 0.0, "instruction": instruction,
                       "steps": [x for x in steps if x["read"]]
                       + [{"action": action, "args": dict(args or {}), "ok": True, "obs": "", "read": False}]})
    with_kinds(st, [case]) if st.get("kind_spec") else None
    live = [r for r in (st.get("rules") or {}).values()
            if r.get("when") and r.get("status") in ("settled", "tentative") and rc.matches(r["when"], case["facts"])]
    # binding rules: settled; in focus mode also tentative with at least one full score of its own (a tentative
    # rule is by construction not contradicted)
    settled = [r for r in live if r["status"] == "settled"
               or (st.get("focus") and int(r.get("n_support") or 0) >= 1)]
    if not settled:
        return None
    ag = lambda r: rc.agrees(case, r["decision_action"], r.get("decision_args") or {})  # noqa: E731
    against = [r for r in settled if not ag(r)]
    if len(against) < len(settled):
        return None                                # a settled rule that holds here prescribes this very call
    for r in live:
        if r not in settled and r["status"] == "tentative" and ag(r) and int(r.get("n_support") or 0) >= 1 \
                and all(_at_least_as_specific(r, x) for x in against):
            return None
    wants = {(r["decision_action"], json.dumps(r.get("decision_args") or {}, sort_keys=True)) for r in settled}
    return settled[0] if len(wants) == 1 else None


class GuardPlugin(BasePlugin):
    """The guard on the agent's OWN decision calls (``RunContext.execute`` asks ``veto`` before an action of the
    model reaches the environment). Reads are never held. With ``parts`` (``make_parts_note``) it also briefs a
    multi-part request: after a lookup, the per-part decisions as far as the rules give them."""

    name = "rules_guard"

    def __init__(self, guard: Callable[[Any, str, dict[str, Any]], str | None],
                 is_read: Callable[[str, dict[str, Any]], bool],
                 parts: Callable[[Any], str | None] | None = None) -> None:
        self.guard, self.is_read, self.parts = guard, is_read, parts

    def veto(self, ctx: Any, action: str, args: dict[str, Any]) -> str | None:
        return None if self.is_read(action, dict(args or {})) else self.guard(ctx, action, dict(args or {}))

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        if self.parts is None or not self.is_read(tr.action, dict(tr.args or {})):
            return None
        try:
            return self.parts(ctx)
        except Exception:  # noqa: BLE001 -- the parts briefing is advice; an error costs the note, not the task
            return None


def _now_case(st: dict[str, Any], steps: list[dict[str, Any]], instruction: str, action: str | None = None,
              args: dict[str, Any] | None = None) -> dict[str, Any]:
    case = rc.case_of({"id": "now", "t": 0, "score": 0.0, "instruction": instruction,
                       "steps": [x for x in steps if x["read"]]
                       + ([{"action": action, "args": dict(args or {}), "ok": True, "obs": "", "read": False}]
                          if action else [])})
    with_kinds(st, [case]) if st.get("kind_spec") else None
    return case


def parts_briefing(st: dict[str, Any], case: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The briefing of a multi-part request once its parts are known: per part its own facts -> the rule of the
    parts' type that decides it -> that decision; then the combination rule and, when every part it needs is
    decided by a rule, the decision of the whole request. None for a single request or an unknown type."""
    kind = str(case["facts"].get(rc.KIND_FIELD) or "")
    view = view_of(st, kind)
    if not view or not (case.get("parts") or {}).get(view["member"]):
        return None
    parts, rules = parts_of_case(st, case, view)
    combo = (st.get("combos") or {}).get(kind)
    combo = combo if combo and combo.get("status") != "contradicted" else None
    if not any(r is not None for r in rules) and combo is None and not parts_missing(st, view, parts):
        return None
    fields = part_fields(st, view, parts)
    unit = view["unit"]
    L = [f"PARTS OF THIS REQUEST (computed from your lookups): each {unit} is judged as a [{view['pk']}] request "
         "with its own facts."]
    for p, r in zip(parts, rules):
        L.append("- " + _part_line(p, r, fields, view["pk"]))
    todo = parts_missing(st, view, parts)
    if todo:
        L.append(f"LOOK UP FIRST (rules of [{view['pk']}] depend on what these return; the {unit}s above are judged "
                 f"again afterwards): {'; '.join(todo[:8])}")
    info = {"kind": kind, "parts": len(parts), "ruled": sum(1 for r in rules if r is not None), "decided": None,
            "to_look_up": len(todo)}
    if combo:
        call, det = rc.combo_predict(combo, parts, _outs(rules))
        L.append(f"COMBINATION [{combo['id']}]: {rc.combo_text(combo, unit)}.")
        if det and call is not None:
            shown = f"{call[0]}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v}' for k, v in call[1].items())})"
            L.append(f"=> every {unit} that matters is decided by a rule: the decision is {shown} (unless the request "
                     "itself explicitly specifies otherwise).")
            info["decided"] = shown
        else:
            L.append(f"=> decide each {unit} marked 'the documents decide' by the written policy, keep the rule "
                     "decisions above, then combine.")
    else:
        L.append(f"=> keep the rule decisions above for those {unit}s, decide the others by the written policy, and "
                 "combine them as the documents say.")
    return "\n".join(L), info


def make_parts_note(st: dict[str, Any], *, is_read: Callable[[str, dict[str, Any]], bool], instruction: str,
                    trace: dict[str, Any] | None = None, max_notes: int = 4) -> Callable[[Any], str | None]:
    """``GuardPlugin.parts``: after a lookup of a multi-part request, the parts briefing -- again only when it
    changed (a further lookup let a rule decide another part), at most ``max_notes`` times per request, and not
    after the decision."""
    trace = trace if trace is not None else {}
    seen: list[str] = []

    def note(ctx: Any) -> str | None:
        if not st.get("part_kinds") or len(seen) >= max_notes:
            return None
        steps = [{"action": x.action, "args": dict(x.args or {}), "ok": bool(x.ok), "obs": str(x.observation),
                  "read": bool(is_read(x.action, dict(x.args or {})))} for x in ctx.transitions]
        if any(x["ok"] and not x["read"] for x in steps):
            return None
        out = parts_briefing(st, _now_case(st, steps, instruction))
        if out is None or out[0] in seen:
            return None
        seen.append(out[0])
        trace.setdefault("parts_notes", []).append(out[1])
        return out[0]
    return note


def guard_parts(st: dict[str, Any], steps: list[dict[str, Any]], action: str, args: dict[str, Any],
                instruction: str = "") -> tuple[str, str, str] | None:
    """The guard for a multi-part request: a decision call that goes against what the combination rule gives
    from the per-part decisions of BINDING rules (settled, or with a full score of their own). Parts no such rule
    decides are left to the agent. -> (rule id, wanted, message) or None."""
    case = _now_case(st, steps, instruction, action, args)
    kind = str(case["facts"].get(rc.KIND_FIELD) or "")
    view = view_of(st, kind)
    combo = (st.get("combos") or {}).get(kind)
    if not view or not (case.get("parts") or {}).get(view["member"]):
        return None
    parts, rules = parts_of_case(st, case, view, binding=True)
    todo = parts_missing(st, view, parts)
    if todo:   # the decision is held once until every part has the facts the rules of its type condition on
        return ("lookups", "; ".join(todo[:8]),
                f"Not executed (nothing was written): this request has several {view['unit']}s and the learned rules "
                f"for a [{view['pk']}] request depend on facts not looked up yet for some of them. First call: "
                f"{'; '.join(todo[:8])}. Then decide again (the per-part decisions are computed for you after the "
                "lookups).")
    if not combo or combo.get("status") == "contradicted" or int(combo.get("n_support") or 0) < 1:
        return None
    if not any(r is not None for r in rules):
        return None
    outs = _outs(rules)
    ok, _, why = rc.combo_judge(combo, parts, outs, [[action, dict(args or {})]])
    if ok:
        return None
    fields = part_fields(st, view, parts)
    lines = "; ".join(_part_line(p, r, fields, view["pk"]) for p, r in zip(parts, rules) if r is not None)
    call, det = rc.combo_predict(combo, parts, outs)
    want = (f"{call[0]}({json.dumps(call[1], ensure_ascii=False, default=str)})" if det and call is not None
            else rc.combo_text(combo, view["unit"]))
    return (combo["id"], want,
            f"Not executed (nothing was written): this call goes against the learned rules for the {view['unit']}s of "
            f"this request -- {'; '.join(why)}. Per-part decisions by rule: {lines}. Combination [{combo['id']}]: "
            f"{rc.combo_text(combo, view['unit'])}. "
            + (f"Make this decision instead: {want}. " if det and call is not None else
               f"Decide the remaining {view['unit']}s by the written policy and combine accordingly. ")
            + "Only if the request itself explicitly specifies your decision, repeat this exact call and it will be "
              "executed.")


def make_guard(st: dict[str, Any], *, is_read: Callable[[str, dict[str, Any]], bool], instruction: str,
               trace: dict[str, Any] | None = None, explore: bool = False, bind_explore: bool = False
               ) -> Callable[[Any, str, dict[str, Any]], str | None]:
    """The skills plugin's ``decision_guard``: refuses a compiled act skill's write ONCE per episode and call when
    ``guard_decision`` names a settled rule; the same call again goes through (what the request itself explicitly
    specifies takes precedence, and the executor is told so)."""
    asked: set[str] = set()
    trace = trace if trace is not None else {}

    def guard(ctx: Any, action: str, args: dict[str, Any]) -> str | None:
        key = action + " " + json.dumps(args, sort_keys=True, default=str)
        if key in asked:
            trace.setdefault("overridden", []).append(key)
            return None
        steps = [{"action": x.action, "args": dict(x.args or {}), "ok": bool(x.ok), "obs": str(x.observation),
                  "read": bool(is_read(x.action, dict(x.args or {})))} for x in ctx.transitions]
        if any(x["ok"] and not x["read"] for x in steps):
            return None   # the decision of this request was already made; what follows is its closing call
        r = guard_decision(st, steps, action, args, instruction)
        if r is None and st.get("focus") and st.get("part_kinds"):
            msg = guard_parts(st, steps, action, args, instruction)
            if msg:
                asked.add(key)
                trace.setdefault("fired", []).append({"rule": msg[0], "call": key, "want": msg[1], "parts": True})
                return msg[2]
        if r is None and explore and bind_explore and st.get("focus"):
            # serving only: an open experiment whose situation holds on the looked-up facts is binding once
            case = rc.case_of({"id": "now", "t": 0, "score": 0.0, "instruction": instruction,
                               "steps": [x for x in steps if x["read"]]
                               + [{"action": action, "args": dict(args or {}), "ok": True, "obs": "", "read": False}]})
            with_kinds(st, [case]) if st.get("kind_spec") else None
            live = [q for q in (st.get("rules") or {}).values() if q.get("when")
                    and q.get("status") in ("settled", "tentative") and rc.matches(q["when"], case["facts"])]
            took = an_.decision_key(case, None)
            for x in st.get("explore") or []:
                want = x["try"]
                if live or not rc.matches(x["when"], case["facts"]):
                    continue
                if took.split("(")[0] == want.split("(")[0] and all(
                        part.strip() in took for part in want[want.find("(") + 1:-1].split(",") if part.strip()):
                    return None   # the suggested decision itself
                asked.add(key)
                trace.setdefault("explore_fired", []).append({"call": key, "want": want})
                return (f"Not executed (nothing was written): in this situation every decision made so far scored 0 "
                        f"({'; '.join(x['tried'])}). Make this decision instead: {want}. Only if the request itself "
                        "explicitly specifies your decision, repeat this exact call and it will be executed.")
        if r is None:
            return None
        asked.add(key)
        want = rc.call_text(r["decision_action"], r.get("decision_args"))
        trace.setdefault("fired", []).append({"rule": r["id"], "call": key, "want": want})
        return (f"Not executed (nothing was written): the settled learned rule [{r['id']}] covers this case -- "
                f"{shown_when(r['when'])} (note: {r['rule']}) -- and prescribes {want}; this call makes a "
                "different decision. "
                "Make the prescribed decision instead. Only if the request itself explicitly specifies this decision, "
                "repeat this exact call and it will be executed.")
    return guard


# ================================================================================================ the session
def run_block(root: Path, state: dict[str, Any], llm: Any, *, domain: str, budget_tokens: int, max_turns: int,
              max_tool_calls: int, max_tokens: int, max_writes: int, flush: bool = False,
              focus: bool = False) -> dict[str, Any]:
    """One learner session over the pending episodes (exactly those), then the block is closed. With no model the
    block is closed without a session (the episodes stay in the table of later blocks). A session that ends with a
    model error is retried once from the rulebook as it was; whatever happens is recorded in the summary.
    ``focus``: one bounded sub-session per request type instead (``run_focus``)."""
    st = state_of(state, create=True)
    if focus:
        st["focus"] = True
        return run_focus(root, state, llm, domain=domain, budget_tokens=budget_tokens, max_turns=max_turns,
                         max_tool_calls=max_tool_calls, max_tokens=max_tokens, max_writes=max_writes, flush=flush)
    ids = list(st["pending"])
    if not ids:
        return {"block": None, "stopped": "empty", "episodes": []}
    recs = {i: r for i in st["episodes"] if (r := load_record(root, i)) is not None}
    cases = cases_of(root, st)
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
                                    ep_example=ex["ep_example"], min_support=rc.MIN_SUPPORT,
                                    fields=", ".join(rc.known_fields(cases, 16)) or "(none yet)")
        before = copy.deepcopy({k: st[k] for k in ("rules", "retired", "seq", "version")})
        rep, book, history = None, None, []
        for attempt in (1, 2):
            st.update(copy.deepcopy(before))
            history = []
            book = Rulebook(st, recs, budget_tokens=budget_tokens, max_writes=max_writes, block=n, history=history,
                            cases=cases)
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
                       final=rep.final[:1500], material_chars=len(material), **exhaustion(rep.log),
                       material_sha=hashlib.sha256(material.encode()).hexdigest()[:16])
        detail.update(instructions=instr, material=material, log=rep.log, history=history)
        _log_history(root, history)
    st["pending"] = []
    st["n_blocks"] = n
    rules = st["rules"]
    _log_history(root, recheck(st, cases, block=n))  # a no-op after a session (writes are checked); kept for safety
    summary.update(rules=len(rules), settled=sum(1 for r in rules.values() if r["status"] == "settled"),
                   tentative=sum(1 for r in rules.values() if r["status"] == "tentative"),
                   contradicted=sum(1 for r in rules.values() if r["status"] == "contradicted"),
                   briefing_tokens=rulebook_tokens(rules), version=int(st["version"]))
    detail.update(summary=summary, rulebook_after=copy.deepcopy(rules), briefing=render(rules, budget_tokens))
    d = Path(root) / "rules" / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(detail, ensure_ascii=False, default=str, indent=1))
    return summary


# ================================================================================================ focus mode
def update_agenda(st: dict[str, Any], cases: list[dict[str, Any]], only: str | None = None) -> None:
    """The serving-time exploration list (``analysis.agenda``) over every request type. (``only`` is accepted for
    callers that know which type changed; what scored elsewhere changes with every episode, so all are redone.)"""
    kinds = by_kind(cases)
    try:
        st["explore"] = an_.agenda(cases, st.get("rules") or {}, kinds, list((st.get("doc_codes") or {}).values()),
                                   st.get("explore_ignored") or {})
    except Exception:  # noqa: BLE001 -- the agenda is advice; an analysis error must not stop serving
        st["explore"] = []
    st.pop("explore_by_kind", None)


def _rule_text(r: dict[str, Any]) -> str:
    """One rule as the learner reads it in a focus session (its check, and for a contradicted one the evidence)."""
    chk = (f"when {rc.when_text([c for c in r['when'] if c['field'] != rc.KIND_FIELD]) or '(the whole type)'}"
           + (f" (requests from t={r['valid_from']} on)" if r.get("valid_from") else "")
           + f" => {rc.call_text(r.get('decision_action') or '', r.get('decision_args'))}; "
           f"{r.get('n_matched', 0)} graded requests inside, {r.get('n_support', 0)} took the decision and scored 100")
    if r.get("status") == "contradicted":
        chk += "; CONTRADICTED by " + "; ".join(
            f"[{x['id']}] t={x['t']} {', '.join(f'{k}={v}' for k, v in x['facts'].items() if k != rc.KIND_FIELD)} -> "
            f"{x['decision']} scored {x['score']}" for x in r.get("contradicted_by") or [])
    elif r.get("status") != "settled" and r.get("unverified"):
        chk += "; not settled because: " + " | ".join(_cut(str(x), 260) for x in r["unverified"][:2])
    return (f"[{r['id']}] {str(r['status']).upper() if r.get('status') == 'contradicted' else r['status']} ({chk})"
            + (f" | note: {r['rule']}" if r.get("rule") else ""))


def focus_kinds(st: dict[str, Any], cases: list[dict[str, Any]], block_ids: set[str], *, rules_mode: bool = True
                ) -> tuple[list[str], list[str]]:
    """The request types that get a sub-session for this block, most urgent first, and those left out. A type
    is due when one of its rules is contradicted (repair), when a request of it in this block scored below 100,
    or when it has a tentative rule and the block brought requests of it. At most ``MAX_FOCUS_SESSIONS``."""
    kinds = by_kind(cases)
    rules = (st.get("rules") or {}) if rules_mode else {}
    due = []
    for k, cs in kinds.items():
        mine = [c for c in cs if c["id"] in block_ids]
        zeros = sum(1 for c in mine if c["score"] < 1.0)
        contra = sum(1 for r in rules.values() if r.get("status") == "contradicted" and rule_kind(r) in (None, k))
        tent = sum(1 for r in rules.values() if r.get("status") == "tentative" and rule_kind(r) == k)
        if contra or zeros or (tent and mine):
            due.append((-contra, -zeros, -len(mine), k))
    have = {k for *_, k in due}
    if rules_mode:   # a multi-part type without a (valid) combination rule gets a session to write it
        for k, cs in kinds.items():
            combo = (st.get("combos") or {}).get(k)
            if k not in have and k in (st.get("part_kinds") or {}) and len(cs) >= 2 \
                    and (combo is None or combo.get("status") == "contradicted"):
                due.append((0, -1, -len([c for c in cs if c["id"] in block_ids]), k))
                have.add(k)
    for *_, k in list(due):   # a multi-part type failed in this block: the type its parts are judged as is due too
        pk = ((st.get("part_kinds") or {}).get(k) or {}).get("pk")
        if rules_mode and pk in kinds and pk not in have and any(
                c["score"] < 1.0 for c in kinds[k] if c["id"] in block_ids):
            due.append((0, -1, 0, pk))
            have.add(pk)
    due.sort()
    return [k for *_, k in due[:MAX_FOCUS_SESSIONS]], [k for *_, k in due[MAX_FOCUS_SESSIONS:]]


def build_focus_material(kind: str, block: list[dict[str, Any]], recs: dict[str, dict[str, Any]],
                         cases: list[dict[str, Any]], st: dict[str, Any], *, domain: str, budget_tokens: int,
                         n: int, current: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """The material of one focus sub-session: the documents, the rules of this request type (``current`` replaces
    that section for the notes baseline), the mechanical pre-analysis of the type and the block's requests of the
    type in full (those below 100 first, at most ``FOCUS_EPISODES``)."""
    kc = by_kind(cases).get(kind, [])
    ids = {c["id"] for c in kc}
    mine = [r for r in block if r["id"] in ids]
    docs = collect_docs(list(recs.values()))
    doc_ids = {k: f"D{i}" for i, k in enumerate(docs, 1)}
    lines = [f"## Block {n}, request type [{kind}]: {len(mine)} of the block's {len(block)} graded requests of the "
             f"{domain or 'operations'} job are of this type; {len(kc)} graded so far", "",
             "DOCUMENTS the agent read (agent-visible; possibly incomplete, wrong or outdated):"]
    used = 0
    for k, text in docs.items():
        body = _cut(_one_line(text), DOC_CHARS)
        if used + len(body) > DOCS_TOTAL_CHARS:
            lines.append(f"[{doc_ids[k]}] {k}: (omitted: material cap)")
            continue
        used += len(body)
        lines.append(f"[{doc_ids[k]}] {k}: {body}")
    rules = st.get("rules") or {}
    if current is not None:
        lines += [""] + list(current)
    else:
        own = [r for r in ordered(rules) if rule_kind(r) in (None, kind)]
        lines += ["", f"RULES OF THIS TYPE (the whole rulebook uses {rulebook_tokens(rules)} of {budget_tokens} "
                      f"tokens; {len(rules) - len(own)} rule(s) of other types not shown):"]
        lines += [_rule_text(r) for r in own] or ["(none)"]
        bad = [r["id"] for r in own if r.get("status") == "contradicted"]
        if bad:
            lines.append(f"REPAIR: {', '.join(bad)} -- replace or retire each; the contradicting requests are listed "
                         "with the rule and appear in table F.")
        gone = [x for x in (st.get("retired") or []) if rule_kind(x) in (None, kind)][-4:]
        if gone:
            lines += ["RETIRED EARLIER (do not re-add unchanged):"] + [
                f"  [{x['id']}] when {rc.when_text([c for c in x.get('when') or [] if c['field'] != rc.KIND_FIELD])} => "
                f"{rc.call_text(x.get('decision_action') or '', x.get('decision_args'))} -- {x.get('reason', '')}"
                for x in gone]
        notes = (st.get("free") or {}).get(kind) or []
        if notes:
            lines += ["PLAIN-LANGUAGE NOTES OF THIS TYPE (unchecked; replace with note_set + note_id, or note_retire; "
                      "turn one into a checked rule when the check can now say it):"] + [
                f"  [{x['id']}] {x['text']} (evidence: {', '.join(x.get('evidence') or [])})" for x in notes]
    analysis = an_.analyse(kc, kind, an_.generic_args(cases))
    lines += ["", an_.text(analysis, block_ids={r["id"] for r in mine})]
    if st.get("xp") is not None:
        from . import explore_run as xr  # noqa: PLC0415
        regs = xr.open_regions(st, kind)
        if regs:
            lines += ["", "UNSOLVED REGIONS of this type (the SYSTEM tries one untried decision per request there and "
                          "writes the rule of the first full score itself -- do not write guess rules for them; you may "
                          "propose the order of the trials ONCE per region with plan_rank):"]
            lines += [f"- {r['region']} -- {r['n']} requests; failed there: {'; '.join(r['tried']) or '(nothing yet)'}; "
                      f"untried, in the system's order: {'; '.join(r['untried'][:14])}"
                      + (f" [your ranking: {'; '.join(r['ranked'])}]" if r.get("ranked") else "") for r in regs[:8]]
    if current is None:
        for extra in (parts_text(st, kind, cases), parts_as_seen_by(st, kind, cases)):
            if extra:
                lines += ["", extra]
    show = sorted(mine, key=lambda r: (r["score"] >= 1.0, -r["t"]))[:FOCUS_EPISODES]
    if show:
        lines += ["", f"REQUESTS OF THIS TYPE IN THIS BLOCK in full ({len(show)} of {len(mine)}; below 100 first; "
                      "action(args) -> observation):"]
        global OBS_CHARS
        keep, OBS_CHARS = OBS_CHARS, FOCUS_OBS_CHARS
        try:
            lines.append("\n\n".join(episode_text(r, doc_ids) for r in sorted(show, key=lambda r: r["t"])))
        finally:
            OBS_CHARS = keep
    text = "\n".join(lines)
    return text, {"ep_example": (mine or block)[-1]["id"], "chars": len(text), "docs": len(docs),
                  "candidates": len(analysis["candidates"]), "dead": len(analysis["dead"])}


def run_focus(root: Path, state: dict[str, Any], llm: Any, *, domain: str, budget_tokens: int, max_turns: int,
              max_tool_calls: int, max_tokens: int, max_writes: int, flush: bool = False) -> dict[str, Any]:
    """The block session in focus mode: one bounded sub-session per request type that is due (``focus_kinds``),
    each with only that type's rules, pre-analysis and requests. After a type's sub-session a rule of it that was
    contradicted before and still is, is retired by the system (``op: auto_retire``): a contradiction is repaired
    or the rule goes, in the session that follows it."""
    st = state_of(state, create=True)
    ids = list(st["pending"])
    if not ids:
        return {"block": None, "stopped": "empty", "episodes": []}
    recs = {i: r for i in st["episodes"] if (r := load_record(root, i)) is not None}
    cases = cases_of(root, st)
    block = [recs[i] for i in ids if i in recs]
    n = int(st["n_blocks"]) + 1
    summary: dict[str, Any] = {"block": n, "episodes": ids, "n": len(block), "flush": bool(flush), "focus": True,
                               "mean_score": round(sum(r["score"] for r in block) / max(1, len(block)), 4),
                               "sessions": [], "usage_attempts": []}
    detail: dict[str, Any] = {"block": n, "episodes": ids, "rulebook_before": copy.deepcopy(st["rules"]),
                              "sessions": []}
    tot = {"turns": 0, "tool_calls": 0, "ok_calls": 0, "writes": 0, "exhausted": 0, "forced": 0,
           "forced_with_calls": 0, "auto_retired": 0}
    stops: list[str] = []
    if llm is None or not block or st.get("kind_spec") is None:
        summary.update(stopped="no learner" if llm is None else "no records" if not block else "no request types yet")
    else:
        stale = []
        kinds_now = by_kind(cases)
        for kname in (st.get("part_kinds") or {}, ):
            for k in [k for k in kname if k not in kinds_now]:
                kname.pop(k, None)
        for k in [k for k in (st.get("combos") or {}) if k not in kinds_now]:
            st["combos"].pop(k, None)
        kind_of_id = {c["id"]: str(c["facts"].get(rc.KIND_FIELD)) for c in cases}
        for k in [k for k in (st.get("free") or {}) if k not in kinds_now]:
            for x in st["free"].pop(k):   # a note follows the requests it cites into their type of the new definition
                to = [kind_of_id[e] for e in x.get("evidence") or [] if e in kind_of_id]
                if to:
                    best = max(sorted(set(to)), key=to.count)
                    if len(st["free"].setdefault(best, [])) < FREE_MAX_PER_KIND:
                        st["free"][best].append(x)
        for k in kinds_now:
            parts_setup(st, k, cases)
        for rid in sorted(st["rules"]):   # a rule of a request type that a redefinition removed matches nothing
            k = rule_kind(st["rules"][rid])
            if k is not None and k not in kinds_now:
                # moved to the type of the new definition that holds most of the requests it decided rightly
                r0 = st["rules"][rid]
                rest = [c for c in r0["when"] if c["field"] != rc.KIND_FIELD]
                cnt: dict[str, int] = {}
                for c in cases:
                    if (not rest or rc.matches(rest, c["facts"])) and c["score"] >= 1.0 and rc.agrees(
                            c, r0["decision_action"], r0.get("decision_args") or {}):
                        kk = str(c["facts"].get(rc.KIND_FIELD))
                        cnt[kk] = cnt.get(kk, 0) + 1
                if cnt and rest:
                    best = max(sorted(cnt), key=lambda x: cnt[x])
                    r0["when"] = [{"field": rc.KIND_FIELD, "op": "=", "value": best}] + rest
                    st["version"] = int(st.get("version", 0)) + 1
                    stale.append({"block": n, "version": st["version"], "op": "auto_move",
                                  "rule": copy.deepcopy(r0), "previous": {"kind": k}})
                    continue
                gone = {**st["rules"].pop(rid), "retired_block": n,
                        "reason": "retired by the system: its request type was redefined"}
                st["retired"] = (st.get("retired") or [])[-11:] + [gone]
                st["version"] = int(st.get("version", 0)) + 1
                stale.append({"block": n, "version": st["version"], "op": "auto_retire", "rule": gone,
                              "previous": gone})
        _log_history(root, stale)
        if stale:
            recheck(st, cases, block=n)
        due, left = focus_kinds(st, cases, set(ids))
        summary.update(kinds=due, kinds_left_out=left,
                       retired_stale=[x["rule"]["id"] for x in stale if x["op"] == "auto_retire"],
                       moved_stale=[x["rule"]["id"] for x in stale if x["op"] == "auto_move"])
        for kind in due:
            material, ex = build_focus_material(kind, block, recs, cases, st, domain=domain,
                                                budget_tokens=budget_tokens, n=n)
            instr = ((INTRO.replace("{what}", "decision rulebook").replace("{shape}", "one line per rule")
                      + FOCUS_REASONING + RULE_TOOLS)
                     .format(domain=domain or "operations", budget=budget_tokens, max_writes=max_writes, kind=kind,
                             ep_example=ex["ep_example"], min_support=rc.MIN_SUPPORT, free_max=FREE_MAX_PER_KIND,
                             free_chars=FREE_CHARS,
                             fields=", ".join(rc.known_fields(by_kind(cases).get(kind, []), 20)) or "(none yet)"))
            before = copy.deepcopy({k: st.get(k) if k in ("free", "combos") else st[k]
                                    for k in ("rules", "retired", "seq", "version", "free", "combos")})
            before["free"], before["combos"] = before["free"] or {}, before["combos"] or {}
            was_bad = {r["id"] for r in st["rules"].values()
                       if r.get("status") == "contradicted" and rule_kind(r) in (None, kind)}
            rep, book, history, attempt = None, None, [], 0
            for attempt in (1, 2):
                st.update(copy.deepcopy(before))
                history = []
                book = Rulebook(st, recs, budget_tokens=budget_tokens, max_writes=max_writes, block=n,
                                history=history, cases=cases, kind=kind)
                session = LearnSession("L2B", material, book.tools(),
                                       LearnBudget(max_turns=max_turns, max_tool_calls=max_tool_calls,
                                                   max_tokens=max_tokens),
                                       meta={"block": n, "attempt": attempt, "kind": kind})
                rep = AgentEngine(llm).learn(session, instr)
                summary["usage_attempts"].append(rep.usage.as_dict())
                if rep.stopped != "error":
                    break
            _log_history(root, history)
            auto = []
            if rep.stopped != "error":   # repaired or retired: a rule contradicted before the session and still
                recheck(st, cases, block=n)
                for rid in sorted(was_bad):
                    r = st["rules"].get(rid)
                    if r is not None and r.get("status") == "contradicted":
                        gone = {**st["rules"].pop(rid), "retired_block": n,
                                "reason": "retired by the system: contradicted and not repaired in the session "
                                          "that followed"}
                        st["retired"] = (st.get("retired") or [])[-11:] + [gone]
                        st["version"] = int(st.get("version", 0)) + 1
                        auto.append({"block": n, "version": st["version"], "op": "auto_retire", "rule": gone,
                                     "previous": gone})
                _log_history(root, auto)
            tools = [e for e in rep.log if e.get("kind") == "tool"]
            ex_n = exhaustion(rep.log)
            one = {"kind": kind, "stopped": rep.stopped, "turns": rep.turns, "tool_calls": rep.tool_calls,
                   "ok_calls": rep.ok_calls, "writes": book.writes, "attempts": attempt, **ex_n,
                   "auto_retired": [a["rule"]["id"] for a in auto], "material_chars": len(material),
                   "refused_writes": book.refused, "pruned": book.pruned,
                   "notes": sum(1 for h in history if h["op"] == "note"),
                   "combos": sum(1 for h in history if h["op"] == "combine"),
                   "candidates": ex["candidates"], "dead": ex["dead"], "usage": rep.usage.as_dict(),
                   "refused": [_cut(str(e.get("result")), 200) for e in tools if not e.get("ok")][:6],
                   "errors": [_cut(str(e.get("error")), 200) for e in rep.log if e.get("kind") == "error"][:3],
                   "final": rep.final[:600]}
            summary["sessions"].append(one)
            detail["sessions"].append({"kind": kind, "instructions": instr, "material": material, "log": rep.log,
                                       "history": history + auto, "summary": one})
            stops.append(rep.stopped)
            for k in ("turns", "tool_calls", "ok_calls", "writes", "exhausted", "forced", "forced_with_calls"):
                tot[k] += int(one[k])
            tot["auto_retired"] += len(auto)
        summary.update(stopped=("error" if "error" in stops else "exhausted" if "exhausted" in stops
                                else "final" if stops else "nothing due"), attempts=1, **tot,
                       refused=[x for o in summary["sessions"] for x in o["refused"]][:6],
                       errors=[x for o in summary["sessions"] for x in o["errors"]][:3],
                       ops={}, final=" | ".join(f"[{o['kind']}] {o['final'][:300]}" for o in summary["sessions"])[:1500],
                       material_chars=sum(o["material_chars"] for o in summary["sessions"]))
    st["pending"] = []
    st["n_blocks"] = n
    rules = st["rules"]
    _log_history(root, recheck(st, cases, block=n))
    if st.get("kind_spec"):
        update_agenda(st, cases)
    summary.update(rules=len(rules), settled=sum(1 for r in rules.values() if r["status"] == "settled"),
                   tentative=sum(1 for r in rules.values() if r["status"] == "tentative"),
                   contradicted=sum(1 for r in rules.values() if r["status"] == "contradicted"),
                   explore=len(st.get("explore") or []),
                   free_notes=sum(len(v) for v in (st.get("free") or {}).values()),
                   combos={k: v.get("status") for k, v in (st.get("combos") or {}).items()},
                   kind_intent=bool((st.get("kind_spec") or {}).get("intent")),
                   briefing_tokens=approx_tokens(render(rules, None, st)), version=int(st["version"]))
    detail.update(summary=summary, rulebook_after=copy.deepcopy(rules), briefing=render(rules, budget_tokens, st, True),
                  explore=copy.deepcopy(st.get("explore") or []))
    d = Path(root) / "rules" / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(detail, ensure_ascii=False, default=str, indent=1))
    return summary


def add_episode(root: Path, state: dict[str, Any], rec: dict[str, Any], *, focus: bool = False) -> int:
    """Record a graded learning episode and queue it for the next block. -> number of pending episodes."""
    st = state_of(state, create=True)
    if focus:
        st["focus"] = True
        for x in rec["steps"]:   # code-like tokens (snake_case) of the documents read, per document, reading order
            if _is_doc(x):
                st.setdefault("doc_codes", {})[_doc_key(x)] = list(dict.fromkeys(
                    re.findall(r"(?<![A-Za-z0-9_])[a-z]+(?:_[a-z]+)+(?![A-Za-z0-9_(])", x["obs"])))
                if st.get("xp") is not None and _doc_key(x) not in st.setdefault("doc_seen", []):
                    from . import explore as ex_  # noqa: PLC0415
                    st["doc_seen"].append(_doc_key(x))
                    st["doc_lines"] = (st.get("doc_lines") or []) + [
                        [_doc_key(x), y] for y in ex_.doc_sentences(x["obs"])[:60]]
    save_record(root, rec)
    for key in ("episodes", "pending"):
        if rec["id"] not in st[key]:
            st[key].append(rec["id"])
    st.setdefault("cases", {})[rec["id"]] = rc.case_of(rec)
    # the machine check again, with this episode in the table: a rule it contradicts is demoted NOW (the next
    # request already sees it marked), one it supports may become settled
    cases = cases_of(root, st)
    if st.get("focus") and st.get("kind_spec"):   # types can still be redefined: every type that has parts, each time
        for k in {str(c["facts"].get(rc.KIND_FIELD) or "") for c in cases if c.get("parts")}:
            if k not in (st.get("part_kinds") or {}):
                parts_setup(st, k, cases)
    if st.get("xp") is not None and st.get("focus"):   # regions, exploration rules, part rows: all re-derived
        from . import explore_run as xr  # noqa: PLC0415
        xr.update(st, cases)
    changes = recheck(st, cases, block=int(st["n_blocks"]) + 1)
    for c in changes:
        c["episode"] = rec["id"]
    if st.get("xp") is not None:
        st["explore"] = []          # the text agenda is replaced by the experiment plans of the regions
    elif st.get("focus") and st.get("kind_spec"):
        new = st["cases"][rec["id"]]
        took = an_.decision_key(new, an_.generic_args(cases))
        st["last_explore"] = None
        for x in st.get("explore") or []:   # shown for this situation: taken or not, and what it scored
            if x.get("key") and rc.matches(x["when"], new["facts"]):
                taken = took == x["try"]
                st["last_explore"] = {"suggested": x["try"], "taken": taken, "took": took,
                                      "score": float(new["score"])}
                if not taken:
                    ig = st.setdefault("explore_ignored", {})
                    ig[x["key"]] = int(ig.get(x["key"], 0)) + 1
                break
        update_agenda(st, cases, only=str(new["facts"].get(rc.KIND_FIELD)))
    _log_history(root, changes)
    st["last_recheck"] = [{k: c[k] for k in ("id", "from", "to")} for c in changes]
    return len(st["pending"])


__all__ = ["live_rule", "render_kind", "part_sources", "parts_missing", "prune_when", "parts_setup", "parts_briefing", "make_parts_note", "guard_parts", "combo_rows",
           "combo_candidate", "parts_text", "extras_lines", "recheck_combos", "GuardPlugin", "FORMAT", "HEADER", "HEAD_COMMON", "INSTRUCTIONS", "INTRO", "REASONING", "STATE_KEY", "Rulebook", "RulebookPlugin", "add_episode",
           "build_material", "cases_of", "episode_record", "guard_decision", "make_guard", "episode_text", "load_record", "new_state", "recheck",
           "render", "rule_line", "rulebook_tokens", "run_block", "run_focus", "build_focus_material", "focus_kinds", "by_kind", "with_kinds", "update_agenda", "shown_when", "rule_kind", "state_of", "table_line"]
