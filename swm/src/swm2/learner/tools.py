"""Learner tools over the knowledge repository and the world model (ARCHITECTURE_V2 §4 L2, §7).

Every tool is a ``swm2.runtime.ToolSpec`` whose handler takes a ``LearnSession``; the engines (E1/E2) only decide how
the LLM uses them. Writes go through ``swm2.knowledge`` transactions, one transaction (= one git commit) per tool
call, authored ``learner/<level>``, with provenance:

* every write must cite evidence ids, and every id must resolve to something the system logged: a world-model
  transition id (``<env>:<episode>:<step>``), a feedback record (``<env>:<episode>:feedback``) or an episode record
  (``<env>:<episode>``). Unknown ids are refused with a legible error and nothing is written -- the learner cannot
  cite evidence that does not exist (criterion A: "evidence refs resolve to logged transitions or feedback");
* ``derived_from`` gets the cited ids; the commit's journal line gets ``{"provenance": {"episode", "level",
  "session", "tool"}}``;
* the Round-2 write policy (ARCHITECTURE_V2 §14; thresholds in repo.json, ``swm2.knowledge.hygiene``) applies to
  every write: no record or episode ids in briefs unless episode-scoped (R2.2), restatements merged into the
  existing entry or sent back to the learner (R2.2), support counted in distinct episodes, promotion and scope
  widening only with >= 2 of them and no unresolved contradiction, contradictions turned into one open question
  (R2.3), and outcome lessons (what is graded, worked procedures and examples) only from full-score episodes or a
  full-score / lower-score contrast (R2.4). The only outcome signal is the score logged on the episode entry.

World-model hypotheses proposed by the learner are *rules* (``when`` literals + ``then`` value). Program hypotheses
are refused here: the world model evaluates programs in-process, and learned code must only ever run under
``swm2.sandbox`` (P2 brief). Admission is the world model's mechanical gate (``WorldModel.add_hypotheses``).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable

from swm2.knowledge import (Candidate, Entry, Repository, Scope, SettleCase, ValidationError, close_question,
                            contradiction_question, learner_index, merge_duplicate, norm_path, open_question,
                            record_contradiction)
from swm2.knowledge.hygiene import (CLAIM_KINDS, DEDUP_CLASSES, DuplicateCandidate, EpisodeIndex, WritePolicy, claim_signature,
                                    episode_scope, identifier_reason, identifier_tokens, is_episode_scoped, jaccard,
                                    outcome_claim, outcome_gate, outcome_gate_for, outcome_reason, policy_of, promotion_check,
                                    support_episodes, widening_check, write_duplicates)
from swm2.knowledge.schema import BRIEF_MAX_CHARS, path_ok
from swm2.runtime.loop import ToolResult, ToolSpec
from swm2.wm import Hypothesis, Lit, ProgramError, WorldModel, program
from swm2.wm.hypothesis import LIT_OPS

WRITE_KINDS = ("fact", "rule", "mechanism", "example")  # procedures: learner/procedure_tools.py (R2.1)
PAYLOAD_TYPE = "wm.hypothesis/1"


@dataclasses.dataclass
class LearnContext:
    """What the learner tools act on. ``resolve(eid) -> bool`` says whether an evidence id was logged."""
    repo: Repository
    wm: WorldModel
    resolve: Callable[[str], bool]
    level: str = "L2"
    t: int | None = None
    episode: str = ""  # evidence id of the episode record
    scope: str = ""
    session_id: str = ""
    commits: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    max_writes: int | None = None  # hard cap on commits in this session (None: no cap)

    @property
    def author(self) -> str:
        return f"learner/{self.level}"


def obj_schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}


def one_line(s: Any, cap: int = BRIEF_MAX_CHARS) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= cap else s[: cap - 3].rstrip() + "..."


def ids_of(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        x = [x]
    if isinstance(x, (set, frozenset)):
        x = sorted(x, key=str)
    return [str(i).strip() for i in x if str(i).strip()] if isinstance(x, (list, tuple)) else []


def hypothesis_from_spec(spec: Any) -> Hypothesis:
    """``{"target": "status", "when": [[op, path, value], ...], "then": v}`` -> rule Hypothesis;
    ``{"target": ..., "program": "def applies(state, action, args): ...\ndef predict(state, action, args): ...",
    "actions": [...]}`` -> program Hypothesis (``swm2.wm.program``). Programs are validated against the WM dialect
    here (``ProgramError`` -> ValueError) and are only ever run in the ``swm2.sandbox`` worker; the admission gate
    (``wm.add_hypotheses``) rejects a program that errs on any recorded transition."""
    if not isinstance(spec, dict):
        raise ValueError("a hypothesis is an object {target, when, then} or {target, program, actions}")
    target = str(spec.get("target", "")).strip()
    if not target:
        raise ValueError("hypothesis needs a target (status, shape, reward, effect:<entity>.<attr>)")
    code = spec.get("program", spec.get("code"))
    if code is not None:
        actions = spec.get("actions") or []
        if isinstance(actions, str):
            actions = [actions]
        if not isinstance(actions, list):
            raise ValueError("actions must be a list of action keys")
        try:
            return program(target, str(code), actions=[str(a) for a in actions], proposer="learner",
                           rationale=_one_line(spec.get("why", ""), 300))
        except ProgramError as e:
            raise ValueError(f"program rejected by the dialect check: {e}") from e
    when = spec.get("when") or []
    if not isinstance(when, list):
        raise ValueError("when must be a list of [op, path, value] literals")
    if "then" not in spec:
        raise ValueError("hypothesis needs then")
    lits = tuple(_lit(w) for w in when)
    then = spec["then"]
    if isinstance(then, dict) and len(then) == 1 and next(iter(then)) in (target, "value", "then"):
        then = next(iter(then.values()))  # {"status": "err:..."} -> "err:..."
    return Hypothesis(target=target, lits=lits, pred={"const": then}, proposer="learner",
                      rationale=_one_line(spec.get("why", ""), 300))


def _lit(w: Any) -> Lit:
    """A literal from ``[op, feature, value]``; also accepts ``[feature, op, value]`` and
    ``{"op", "feature"|"path"|"left", "value"|"right"}`` (forms LLM learners write)."""
    if isinstance(w, dict):
        op = w.get("op")
        path = w.get("feature", w.get("path", w.get("left")))
        value = w.get("value", w.get("right"))
        if op is None or path is None:
            raise ValueError(f"literal {w!r}: give [op, feature, value]")
        return Lit.from_list([op, path, value])
    if isinstance(w, (list, tuple)):
        w = list(w)
        if len(w) >= 2 and w[0] not in LIT_OPS and w[1] in LIT_OPS:
            w = [w[1], w[0]] + w[2:]
        return Lit.from_list(w)
    raise ValueError(f"literal {w!r}: give [op, feature, value]")


class WritePolicyError(ValueError):
    """A learner write refused by the Round-2 write policy; the message names the rule and what to do instead."""


class Writer:
    """One transaction per write, with provenance checks and the Round-2 write policy.

    Every learner write tool (``kn_*`` here, ``kn_write_procedure`` in ``procedure_tools``) commits through
    ``Writer.commit``. After the tool has staged its change and before anything is written, ``write_refusal``
    checks every claim entry the transaction adds or changes (identifiers in briefs, outcome lessons, scope widening,
    restatements of active entries, promotions); a refusal rolls the transaction back and raises
    ``WritePolicyError`` (a ``ValueError``) with a reason the learner can act on. ``acknowledge(ids)`` records
    entries the learner has declared distinct from the new one (``distinct_from``)."""

    def __init__(self, lc: LearnContext, session: Any, tool: str, *, acknowledged: Any = ()):
        self.lc, self.session, self.tool = lc, session, tool
        self.acknowledged: set[str] = set(acknowledged or ())

    def acknowledge(self, ids: Any) -> None:
        self.acknowledged |= set(ids_of(ids))

    def check_evidence(self, ev: list[str], required: bool = True) -> str | None:
        if required and not ev:
            return "cite at least one evidence id from the material (transition, feedback or episode id)"
        bad = [e for e in ev if not self.lc.resolve(e)]
        if bad:
            return f"unknown evidence ids {bad[:5]} -- cite only ids that appear in the material"
        return None

    def commit(self, message: str, fn: Callable[[Any], Any]) -> tuple[Any, str | None]:
        lc = self.lc
        if lc.max_writes is not None and len(lc.commits) >= lc.max_writes:
            raise ValueError(f"write budget of {lc.max_writes} commits for this session is used up; "
                             "finish with a summary")
        try:
            with lc.repo.transaction(one_line(f"{lc.level} {self.tool}: {message}", 200), t=lc.t,
                                     author=lc.author) as tx:
                out = fn(tx)
                refusal = write_refusal(lc, tx, acknowledged=self.acknowledged)
                if refusal is not None:
                    raise WritePolicyError(refusal)
                tx.note(provenance={"episode": lc.episode, "level": lc.level, "session": lc.session_id,
                                    "tool": self.tool})
            sid = tx.result.snapshot_id if tx.result else None
            lc.commits.append({"sha": sid, "tool": self.tool, "message": message[:200], "level": lc.level,
                               "changed": tx.result.changed if tx.result else []})
            return out, sid
        except ValidationError as e:
            raise ValueError(f"rejected by the repository: {e}") from e


def _hyp_payload(wm: WorldModel, hid: str) -> dict[str, Any]:
    h = wm.hyps[hid]
    return {"hypothesis": h.to_dict(), "stats": wm.stats[hid].to_dict(wm.store), "text": h.text()}


def scope_of(lc: LearnContext, a: dict[str, Any]) -> Scope:
    paths = _ids(a.get("scope_paths")) or ([lc.scope] if lc.scope else [])
    paths = [norm_path(p) for p in paths]
    bad = [p for p in paths if not path_ok(p)]
    if bad:
        raise ValueError(f"bad scope paths {bad} (segments [a-z0-9][a-z0-9_.:-]*, '/'-separated)")
    return Scope(paths=paths, when=_one_line(a.get("when", ""), 400), not_when=_one_line(a.get("not_when", ""), 400))


# Old private names, kept as aliases: other learner tool modules (procedure_tools) import them.
_Writer = Writer
_scope = scope_of
_ids = ids_of
_obj = obj_schema
_one_line = one_line


# ================================================================================================ write policy
# Round 2 (ARCHITECTURE_V2 §14). Every learner write goes through these checks before its transaction commits;
# a refusal names the rule (tag in brackets) and what the learner can do instead. Thresholds come from the
# repository's repo.json (swm2.knowledge.hygiene.POLICY_DEFAULTS: 2 episodes, 0 unresolved contradictions, ...).
#   [ids]       R2.2  a brief with record or episode identifiers, unless the entry is episode-scoped
#   [duplicate] R2.2  a probable restatement of an active entry (merged automatically when near-identical)
#   [scope]     R2.3  a scope wider than where the evidence was observed, without >= 2 supporting episodes
#   [outcome]   R2.4  an outcome lesson (what is graded, a worked procedure or example) citing only part-scored
#                     or failed episodes; those support a question, not a lesson
# Promotion to 'confirmed' (kn_confirm promote=true) needs >= 2 distinct supporting episodes and no unresolved
# contradiction (R2.3); otherwise the evidence is recorded, the request stays pending and is applied by a later
# write that meets the policy. Contradicting evidence opens (or updates) one question linked to both sides.
def _policy(lc: LearnContext) -> tuple[WritePolicy, EpisodeIndex]:
    pol = policy_of(lc.repo)
    return pol, EpisodeIndex(lc.repo.view, pol)


def _refuse(tag: str, reason: str) -> ToolResult:
    return ToolResult(False, f"not written [{tag}]: {reason}")


def check_claim(lc: LearnContext, e: Entry, ev: list[str], ref: Scope | None) -> ToolResult | None:
    """R2.2 identifiers, R2.4 outcome gate, R2.3 widening -- the refusal of the first failing rule, else None.
    ``ref``: the scope the evidence was observed in (the session scope for a new entry, the old entry's scope for
    a new version). Public so other learner write tools (e.g. ``procedure_tools``) can apply the same policy."""
    pol, idx = _policy(lc)
    if not is_episode_scoped(e.scope, pol):
        toks = identifier_tokens(e.brief, idx.local_ids())
        if toks:
            return _refuse("ids", identifier_reason(toks))
    eps = idx.episodes(ev)
    why = outcome_claim(e)
    if why:
        ok, detail = outcome_gate_for(e, eps, idx)  # SWM3 policy: contrast / what-does-not-score claims
        if not ok:
            return _refuse("outcome", outcome_reason(why, detail, pol))
    if ref is not None:
        r = widening_check(e.scope, ref, eps, pol, what="the scope")
        if r:
            return _refuse("scope", r)
    return None


def _dedupable(e: Entry) -> bool:
    """Write-time duplicate check applies to claims without an opaque payload (a world-model hypothesis payload is
    compared by the world model's own gate) and to procedures (their payload is the trigger of the same rule)."""
    return DEDUP_CLASSES.get(e.kind) is not None and (e.payload is None or e.kind == "procedure")


def write_refusal(lc: LearnContext, tx: Any, *, acknowledged: Any = ()) -> str | None:
    """The Round-2 policy over one staged learner transaction (called by ``Writer.commit`` before it writes).

    For every claim entry (fact, rule, example, mechanism, procedure) that the transaction adds, re-briefs or
    re-scopes: identifiers in the brief (R2.2), the outcome gate on its new evidence (R2.4), scope widening against
    where the evidence was observed -- the session scope for a new entry, the replaced entry's scope for a new
    version, the old scope for an edit (R2.3) -- and, for a new entry that replaces nothing, restatements of active
    entries not in ``acknowledged`` (R2.2). For every claim entry that becomes ``confirmed``: the promotion policy
    (R2.3). Returns the refusal text, or None."""
    pol = policy_of(tx)
    ack = set(acknowledged or ())
    session = Scope(paths=[lc.scope]) if lc.scope else None
    for i in tx.staged_ids():
        e = tx.peek(i)
        if e is None or e.kind not in CLAIM_KINDS:
            continue
        base = tx.base.peek(i)
        if e.active and (base is None or base.brief != e.brief or base.scope != e.scope):
            new_ev = list(e.evidence_for) if base is None else [x for x in e.evidence_for if x not in base.evidence_for]
            if base is not None:
                ref, ev = base.scope, list(e.evidence_for)
            else:
                old = [tx.base.peek(x) for x in e.links.get("supersedes", [])]
                old = [x for x in old if x is not None]
                ref, ev = (old[0].scope if old else session), new_ev
            if base is not None and base.brief == e.brief:  # re-scoped only: widening is the question
                r = widening_check(e.scope, ref, EpisodeIndex(tx, pol).episodes(ev), pol, what="the new scope")
                refused = _refuse("scope", r) if r else None
            else:
                refused = check_claim(lc, e, ev, ref)
            if refused is not None:
                return refused.observation
            if base is None and not e.links.get("supersedes") and _dedupable(e):
                cands = write_duplicates(tx, e, pol, exclude=ack)
                if cands:
                    return _refuse("duplicate", _dup_reason(cands, pol)).observation
        if e.status == "confirmed" and (base is None or base.status != "confirmed"):
            reasons = _promotion_reasons(tx, e, pol)
            if reasons:
                return _refuse("promotion", f"[{i}] cannot be confirmed: " + " | ".join(reasons)).observation
    return None


def _promotion_reasons(tx: Any, e: Entry, pol: WritePolicy) -> list[str]:
    idx = EpisodeIndex(tx, pol)
    reasons = promotion_check(tx, e, pol, idx)
    why = outcome_claim(e)
    if why:
        ok, detail = outcome_gate_for(e, support_episodes(e, idx), idx)
        if not ok:
            reasons.append(outcome_reason(why, detail, pol))
    return reasons


def _request_promotion(tx: Any, eid: str, pol: WritePolicy) -> tuple[bool, list[str]]:
    """Promote if the policy allows, else keep the request pending (meta.promotion) with its reasons."""
    e = tx.get(eid)
    if e.status == "confirmed":
        return True, []
    reasons = _promotion_reasons(tx, e, pol)
    if not reasons:
        e.status = "confirmed"
        e.meta = {**e.meta, "promotion": {"state": "applied", "t": tx.t}}
        tx.put(e)
        tx.note(promotion={"id": eid, "state": "applied", "t": tx.t})
        return True, []
    e.meta = {**e.meta, "promotion": {"state": "pending", "requested_t": tx.t, "reasons": reasons[:3]}}
    tx.put(e)
    tx.note(promotion={"id": eid, "state": "pending", "t": tx.t, "reasons": reasons[:3]})
    return False, reasons


def _apply_pending(tx: Any, eid: str, pol: WritePolicy) -> bool:
    """A pending promotion request becomes effective once a later write makes the entry meet the policy."""
    e = tx.peek(eid)
    pr = (e.meta or {}).get("promotion") if e is not None else None
    if not pr or pr.get("state") != "pending" or e.status not in ("hypothesis", "contradicted"):
        return False
    if _promotion_reasons(tx, e, pol):
        return False
    e = tx.get(eid)
    e.status = "confirmed"
    e.meta = {**e.meta, "promotion": {"state": "applied", "requested_t": pr.get("requested_t"), "t": tx.t}}
    tx.put(e)
    tx.note(promotion={"id": eid, "state": "applied", "t": tx.t})
    return True


def _support_line(view_or_tx: Any, eid: str, pol: WritePolicy) -> str:
    e = view_or_tx.peek(eid)
    n = len(support_episodes(e, EpisodeIndex(view_or_tx, pol)))
    return f"{e.status}, support from {n} distinct episode{'s' if n != 1 else ''}"


def _dup_reason(cands: list[DuplicateCandidate], pol: WritePolicy) -> str:
    lines = []
    for c in cands[:3]:
        vals = "" if c.same_values else ", different numbers"
        lines.append(f"[{c.id}] ({c.kind}, {c.status}, similarity {c.similarity:.2f}{vals}) \"{c.brief[:160]}\"")
    ids = [c.id for c in cands[:3]]
    return ("it may restate existing entries: " + "; ".join(lines) + ". If it states the same lesson, record this "
            f"episode as support instead: kn_confirm id={ids[0]} with your evidence, or kn_add again with "
            f"same_as={ids[0]} (your wording is kept as a merged copy and its evidence joins the entry). If it is a "
            "different claim, say what differs in when / not_when, or retry with distinct_from="
            f"{json.dumps(ids)}; if the numbers changed over time, use kn_supersede")


# ================================================================================================ knowledge tools
def knowledge_tools(lc: LearnContext) -> list[ToolSpec]:
    repo = lc.repo

    def kn_search(s: Any, a: dict[str, Any]) -> ToolResult:
        q = str(a.get("query", "")).strip()
        if not q:
            return ToolResult(False, "give a query")
        kinds = _ids(a.get("kinds")) or None
        hits = repo.view.search(q, scope=a.get("scope", lc.scope) or None, kinds=kinds,
                                k=int(a.get("k", 8) or 8), scope_mode="boost")
        return ToolResult(True, "\n".join(f"[{h.id}] ({h.kind}, {h.status}) {h.brief}" for h in hits) or "no matches")

    def kn_read(s: Any, a: dict[str, Any]) -> ToolResult:
        eid = str(a.get("id", "")).strip()
        if eid not in repo.view:
            return ToolResult(False, f"no entry {eid!r}")
        return ToolResult(True, repo.view.read(eid, max_chars=4000))

    def kn_index(s: Any, a: dict[str, Any]) -> ToolResult:
        return ToolResult(True, learner_index(repo.view, now_t=lc.t, scope=a.get("scope", lc.scope) or "") or "(empty)")

    def kn_add(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_add")
        kind = str(a.get("kind", "")).strip()
        if kind not in WRITE_KINDS:
            return ToolResult(False, f"kind must be one of {WRITE_KINDS} (questions: kn_open_question)")
        brief = _one_line(a.get("brief", ""))
        if not brief:
            return ToolResult(False, "brief is required (one line)")
        ev = _ids(a.get("evidence"))
        err = w.check_evidence(ev)
        if err:
            return ToolResult(False, err)
        hid = str(a.get("hypothesis_id", "") or "").strip()
        if kind == "mechanism" and not hid:
            return ToolResult(False, "a mechanism entry references a world-model hypothesis: give hypothesis_id")
        if hid and hid not in lc.wm.hyps:
            return ToolResult(False, f"no world-model hypothesis {hid!r} (see wm_retrieve)")
        try:
            scope = _scope(lc, a)
        except ValueError as e:
            return ToolResult(False, str(e))
        pol, idx = _policy(lc)
        if a.get("episode_scoped") and lc.episode:
            scope = episode_scope(scope, idx.episode_of(lc.episode), pol)
        draft = Entry(id="new-entry", kind=kind, brief=brief, body=str(a.get("body", "") or "")[:4000], scope=scope,
                      status="hypothesis", derived_from=list(dict.fromkeys(ev + ([lc.episode] if lc.episode else []))),
                      evidence_for=ev, last_confirmed_t=lc.t, tags=_ids(a.get("tags"))[:8])
        refused = check_claim(lc, draft, ev, Scope(paths=[lc.scope]) if lc.scope else None)
        if refused is not None:
            return refused
        # R2.2 duplicates: merge a near-identical restatement, ask the learner about a probable one
        same_as = str(a.get("same_as", "") or "").strip()
        distinct = set(_ids(a.get("distinct_from")))
        target, sim = None, None
        if same_as:
            t_e = repo.view.peek(same_as)
            if t_e is None or not t_e.active:
                return ToolResult(False, f"same_as: no active entry {same_as!r}")
            if DEDUP_CLASSES.get(t_e.kind) is None or DEDUP_CLASSES.get(t_e.kind) != DEDUP_CLASSES.get(kind):
                return ToolResult(False, f"same_as: a {kind} cannot be merged into a {t_e.kind}")
            target, sim = same_as, jaccard(claim_signature(draft)[0], claim_signature(t_e)[0])
        elif _dedupable(draft) and not hid:
            cands = write_duplicates(repo.view, draft, pol)
            if cands and cands[0].similarity >= pol.dedup_merge_threshold and cands[0].same_values:
                target, sim = cands[0].id, cands[0].similarity
            else:
                open_ = [c for c in cands if c.id not in distinct]
                if open_:
                    return _refuse("duplicate", _dup_reason(open_, pol))
        w.acknowledge(distinct)

        def fn(tx: Any) -> tuple[str, bool]:
            eid = tx.new_id(kind, brief)
            e = Entry(id=eid, kind=kind, brief=brief, body=draft.body, scope=scope, status="hypothesis",
                      derived_from=list(draft.derived_from), evidence_for=ev, last_confirmed_t=lc.t,
                      tags=list(draft.tags))
            if hid:
                e.payload, e.payload_type = _hyp_payload(lc.wm, hid), PAYLOAD_TYPE
                e.meta = {"wm_hypothesis": hid}
            if target is not None:
                merge_duplicate(tx, e, target, similarity=sim, note="same_as" if same_as else "signature match")
                return eid, _apply_pending(tx, target, pol)
            tx.add(e)
            rel = [x for x in distinct if tx.exists(x)]
            if rel:
                tx.link(eid, "related", *rel)
                tx.note(dedup={"distinct_from": rel})
            return eid, False
        try:
            (eid, promoted), sid = w.commit(brief if target is None else f"merge into {target}: {brief}", fn)
        except ValueError as e:
            return ToolResult(False, str(e))
        if target is not None:
            return ToolResult(True, f"merged into [{target}] as a restatement (similarity {sim:.2f}): it is now "
                                    f"{_support_line(repo.view, target, pol)}"
                                    + ("; its pending promotion was applied" if promoted else "")
                                    + f"; your wording is kept as retired [{eid}] (commit {str(sid)[:10]})")
        return ToolResult(True, f"added [{eid}] ({_support_line(repo.view, eid, pol)}; commit {str(sid)[:10]})")

    def kn_confirm(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_confirm")
        eid = str(a.get("id", "")).strip()
        if eid not in repo.view:
            return ToolResult(False, f"no entry {eid!r}")
        ev = _ids(a.get("evidence"))
        err = w.check_evidence(ev)
        if err:
            return ToolResult(False, err)
        pol, idx = _policy(lc)
        cur = repo.view.peek(eid)
        why = outcome_claim(cur)
        if why:
            ok, detail = outcome_gate_for(cur, idx.episodes(list(cur.evidence_for) + ev), idx)
            if not ok:
                return _refuse("outcome", outcome_reason(why, detail, pol))
        want = bool(a.get("promote", False))
        out: dict[str, Any] = {}

        def fn(tx: Any) -> None:
            tx.confirm(eid, ev, promote=False)
            if want:
                out["promoted"], out["reasons"] = _request_promotion(tx, eid, pol)
            else:
                out["promoted"] = _apply_pending(tx, eid, pol)
        try:
            _, sid = w.commit(f"confirm {eid}", fn)
        except ValueError as e:
            return ToolResult(False, str(e))
        msg = f"confirmed [{eid}] with {len(ev)} evidence ids (now {_support_line(repo.view, eid, pol)}"
        if out.get("promoted"):
            msg += "; status confirmed"
        elif want:
            msg += "; NOT promoted: " + " | ".join(out.get("reasons", [])) + \
                   " -- the request is kept and applied when a later write meets the policy"
        return ToolResult(True, msg + f"; commit {str(sid)[:10]})")

    def kn_contradict(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_contradict")
        eid = str(a.get("id", "")).strip()
        if eid not in repo.view:
            return ToolResult(False, f"no entry {eid!r}")
        ev = _ids(a.get("evidence"))
        err = w.check_evidence(ev)
        if err:
            return ToolResult(False, err)
        out: dict[str, Any] = {}

        def fn(tx: Any) -> None:
            before = tx.get(eid)
            # R2.3: never keep a confirmed entry against unresolved contradicting evidence
            tx.contradict(eid, ev, demote=bool(a.get("demote", False)) or before.status == "confirmed")
            if before.active and before.kind in ("fact", "rule", "mechanism", "example", "procedure", "skill"):
                q = contradiction_question(tx, [eid], supporting={eid: list(before.evidence_for)}, contradicting=ev,
                                           note=_one_line(a.get("note", ""), 300), overflow="merge")
                out["question"] = q.id
        try:
            _, sid = w.commit(f"contradict {eid}", fn)
        except ValueError as e:
            return ToolResult(False, str(e))
        pol, idx = _policy(lc)
        e = repo.view.peek(eid)
        msg = f"contradicted [{eid}] with {len(ev)} evidence ids (now {e.status})"
        if out.get("question"):
            msg += (f"; open question [{out['question']}] links both sides (supported by "
                    f"{len(support_episodes(e, idx))} episode(s), contradicted by {len(idx.episodes(e.evidence_against))})"
                    "; settle it with an episode that tells them apart, then kn_close_question")
        return ToolResult(True, msg + f" (commit {str(sid)[:10]})")

    def kn_supersede(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_supersede")
        old = str(a.get("old_id", "")).strip()
        if old not in repo.view:
            return ToolResult(False, f"no entry {old!r}")
        oe = repo.view.peek(old)
        if oe.status == "retired":
            return ToolResult(False, f"[{old}] is already retired (superseded by {oe.superseded_by})")
        brief = _one_line(a.get("brief", ""))
        if not brief:
            return ToolResult(False, "brief of the new version is required")
        ev = _ids(a.get("evidence"))
        err = w.check_evidence(ev)
        if err:
            return ToolResult(False, err)
        hid = str(a.get("hypothesis_id", "") or "").strip()
        if hid and hid not in lc.wm.hyps:
            return ToolResult(False, f"no world-model hypothesis {hid!r}")
        if oe.kind == "mechanism" and not hid:
            return ToolResult(False, "the new version of a mechanism needs hypothesis_id")
        try:
            sc = _scope(lc, a) if a.get("scope_paths") else oe.scope
        except ValueError as e:
            return ToolResult(False, str(e))
        pol, idx = _policy(lc)
        if a.get("episode_scoped") and lc.episode:
            sc = episode_scope(sc, idx.episode_of(lc.episode), pol)
        draft = Entry(id="new-version", kind=oe.kind, brief=brief, body=str(a.get("body", "") or "")[:4000], scope=sc,
                      status="hypothesis", evidence_for=ev)
        refused = check_claim(lc, draft, ev, oe.scope)
        if refused is not None:
            return refused

        def fn(tx: Any) -> str:
            nid = tx.new_id(oe.kind, brief)
            ne = Entry(id=nid, kind=oe.kind, brief=brief, body=draft.body, scope=sc,
                       status="hypothesis", derived_from=list(dict.fromkeys(ev + ([lc.episode] if lc.episode else []))),
                       evidence_for=ev, last_confirmed_t=lc.t, tags=list(oe.tags))
            if hid:
                ne.payload, ne.payload_type, ne.meta = _hyp_payload(lc.wm, hid), PAYLOAD_TYPE, {"wm_hypothesis": hid}
            tx.supersede(old, ne, evidence=ev, note=_one_line(a.get("note", ""), 400))
            return nid
        try:
            nid, sid = w.commit(f"supersede {old}", fn)
        except ValueError as e:
            return ToolResult(False, str(e))
        return ToolResult(True, f"[{old}] superseded by [{nid}] (old version kept; commit {str(sid)[:10]})")

    def kn_open_question(s: Any, a: dict[str, Any]) -> ToolResult:
        # L2 never opens questions. L0 (write_docket) already opens questions for every genuine WM
        # surprise cluster. L2's job is to convert observations into facts, rules, mechanisms, and
        # procedures — not to park uncertainty. NeoCognition's SWM has no question kind at all.
        # kn_close_question (a separate tool) is still available to close L0-opened questions.
        return ToolResult(False,
                          "L2 does not open questions. L0 (write_docket) handles question-writing for "
                          "genuine WM surprises. Write a fact, rule, mechanism, or procedure instead. "
                          "If an existing question is answered by this episode, use kn_close_question.")
        w = _Writer(lc, s, "kn_open_question")
        q = _one_line(a.get("question", ""), 600)
        settle = _one_line(a.get("settle", ""), 600)
        if not q or not settle:
            return ToolResult(False, "give question and settle (the observation that would settle it)")
        ev = _ids(a.get("evidence"))
        err = w.check_evidence(ev, required=False)
        if err:
            return ToolResult(False, err)
        about = [x for x in _ids(a.get("about")) if x in repo.view]
        cands = [Candidate(label=f"c{i + 1}", statement=_one_line(c, 300)) for i, c in enumerate(_ids(a.get("candidates"))[:4])]
        try:
            raw = float(a["priority"]) if a.get("priority") is not None else 0.5
        except (TypeError, ValueError):
            raw = 0.5
        if raw > 1:  # a 0-10 or 0-100 scale (a priority above 1 was refused before): read it as a share
            raw = raw / (10.0 if raw <= 10 else 100.0)
        prio = min(1.0, max(0.0, raw))

        def fn(tx: Any) -> str:
            # a full docket merges the question into one about the same entries (or ranks / defers it) instead of
            # refusing the write: questions are where part-scored evidence goes (R2.4)
            e = open_question(tx, q, scope=lc.scope, settle=[SettleCase(description=settle,
                                                                       probe=_one_line(a.get("probe", ""), 400))],
                              candidates=cands, about=about, priority=prio,
                              derived_from=ev + ([lc.episode] if lc.episode else []), overflow="merge")
            return e.id
        try:
            qid, sid = w.commit(q, fn)
        except (ValueError, TypeError) as e:
            return ToolResult(False, str(e))
        if s is not None:
            s.scratch["_questions_opened"] = q_opened + 1
        remaining = _Q_CAP - (q_opened + 1)
        st = repo.view.peek(qid).question.state if qid in repo.view else "open"
        suffix = f"; {remaining} question slot(s) left this session — prefer facts/mechanisms for remaining writes"
        return ToolResult(True, f"opened [{qid}] ({st}; commit {str(sid)[:10]}){suffix}")

    def kn_close_question(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_close_question")
        qid = str(a.get("id", "")).strip()
        ev = _ids(a.get("evidence"))
        err = w.check_evidence(ev)
        if err:
            return ToolResult(False, err)
        try:
            _, sid = w.commit(f"close {qid}", lambda tx: close_question(
                tx, qid, resolution=_one_line(a.get("resolution", "settled"), 600), settled_by=ev))
        except (ValueError, KeyError) as e:
            return ToolResult(False, str(e))
        return ToolResult(True, f"closed [{qid}] (commit {str(sid)[:10]})")

    def kn_record_contradiction(s: Any, a: dict[str, Any]) -> ToolResult:
        w = _Writer(lc, s, "kn_record_contradiction")
        ids = [x for x in _ids(a.get("ids")) if x in repo.view]
        if len(ids) < 2:
            return ToolResult(False, "give at least two existing entry ids")
        evmap = a.get("evidence") or {}
        evmap = {k: _ids(v) for k, v in evmap.items()} if isinstance(evmap, dict) else {}
        err = w.check_evidence([e for v in evmap.values() for e in v], required=True)
        if err:
            return ToolResult(False, err)

        def fn(tx: Any) -> Any:
            c = record_contradiction(tx, ids, evidence=evmap, note=_one_line(a.get("note", ""), 600), settle=[
                SettleCase(description=_one_line(a.get("settle", "an observation where they disagree"), 600))],
                overflow="merge")
            for i in ids:  # R2.3: no two contradictory confirmed entries
                if tx.get(i).status == "confirmed":
                    tx.edit(i, status="contradicted")
            qid = c.contradiction.question if c.contradiction else ""
            if qid and tx.exists(qid):
                tx.edit(qid, lambda q: q.meta.update(contradiction={
                    "entries": ids, "supporting": {k: v for k, v in evmap.items() if k in ids}, "contradicting": []}))
            return c
        try:
            c, sid = w.commit("contradiction " + " vs ".join(ids), fn)
        except (ValueError, KeyError) as e:
            return ToolResult(False, str(e))
        q = c.contradiction.question if c.contradiction else ""
        return ToolResult(True, f"recorded [{c.id}]" + (f" with open question [{q}]" if q else "")
                          + f" (commit {str(sid)[:10]})")

    ev = {"type": "array", "items": {"type": "string"}, "description": "evidence ids from the material"}
    return [
        ToolSpec("kn_search", "Search the knowledge repository.", _obj({"query": _S, "kinds": _SL, "k": {"type": "integer"}}, ["query"]), kn_search),
        ToolSpec("kn_read", "Read one entry in full.", _obj({"id": _S}, ["id"]), kn_read),
        ToolSpec("kn_index", "Index of the repository in this scope (id, age, status, brief).", _obj({"scope": _S}), kn_index),
        ToolSpec("kn_add", "Add an entry: kind " + " | ".join(WRITE_KINDS) + "; mechanism needs hypothesis_id "
                 "(a fact or rule may also carry one, making it checkable). The brief states the transferable claim "
                 "without record or episode ids (episode_scoped=true for an entry that holds only in this episode). "
                 "Lessons about what is graded and worked procedures/examples must cite full-score episodes, or a "
                 "full-score and a lower-score episode (a contrast); otherwise open a question. A restatement of an "
                 "existing entry is merged into it (same_as=<id> to merge explicitly, distinct_from=[ids] when it "
                 "differs).",
                 _obj({"kind": _S, "brief": _S, "body": _S, "when": _S, "not_when": _S, "scope_paths": _SL,
                       "evidence": ev, "hypothesis_id": _S, "tags": _SL, "episode_scoped": {"type": "boolean"},
                       "same_as": _S, "distinct_from": _SL}, ["kind", "brief", "evidence"]), kn_add),
        ToolSpec("kn_confirm", "Record confirming evidence for an entry (promote=true asks for status confirmed: "
                 "granted once it has support from 2+ distinct episodes and no unresolved contradiction).",
                 _obj({"id": _S, "evidence": ev, "promote": {"type": "boolean"}}, ["id", "evidence"]), kn_confirm),
        ToolSpec("kn_contradict", "Record contradicting evidence; the entry gets one open question linking the "
                 "supporting and the contradicting evidence (a confirmed entry is demoted; demote=true marks any "
                 "entry contradicted).",
                 _obj({"id": _S, "evidence": ev, "demote": {"type": "boolean"}, "note": _S}, ["id", "evidence"]),
                 kn_contradict),
        ToolSpec("kn_supersede", "Replace an entry by a new version (old kept, linked, dated drift).",
                 _obj({"old_id": _S, "brief": _S, "body": _S, "evidence": ev, "note": _S, "hypothesis_id": _S,
                       "scope_paths": _SL, "episode_scoped": {"type": "boolean"}}, ["old_id", "brief", "evidence"]),
                 kn_supersede),
        ToolSpec("kn_open_question", "NOT available to L2 — always returns an error. "
                 "L0 (write_docket) opens questions for WM surprises; L2 writes facts, rules, mechanisms, procedures. "
                 "Use kn_close_question to close an L0-opened question once this episode answers it.",
                 _obj({"question": _S, "settle": _S, "probe": _S, "candidates": _SL, "about": _SL, "evidence": ev,
                       "priority": {"type": "number"}}, ["question", "settle"]), kn_open_question),
        ToolSpec("kn_close_question", "Close a docket question (write the settled fact first).",
                 _obj({"id": _S, "resolution": _S, "evidence": ev}, ["id", "resolution", "evidence"]), kn_close_question),
        ToolSpec("kn_record_contradiction", "Record that entries cannot all hold, with evidence per entry (one open "
                 "question links them; confirmed sides are demoted).",
                 _obj({"ids": _SL, "evidence": {"type": "object"}, "note": _S, "settle": _S}, ["ids", "evidence"]),
                 kn_record_contradiction),
    ]


# ================================================================================================ world-model tools
def world_model_tools(lc: LearnContext) -> list[ToolSpec]:
    wm = lc.wm

    def wm_retrieve(s: Any, a: dict[str, Any]) -> ToolResult:
        hs = wm.retrieve(target=a.get("target") or None, action=a.get("action") or None, k=int(a.get("k", 12) or 12))
        hs = [h for h in hs if wm.stats[h.id].n > 0] or hs
        return ToolResult(True, wm.render(hs, max_lines=int(a.get("k", 12) or 12)) or "no live hypotheses")

    def wm_test_hypothesis(s: Any, a: dict[str, Any]) -> ToolResult:
        try:
            h = hypothesis_from_spec(a)
        except (ValueError, TypeError) as e:
            return ToolResult(False, str(e))
        r = wm.test_hypothesis(h)
        return ToolResult(True, json.dumps(r, default=str)[:3000])

    def wm_add_hypotheses(s: Any, a: dict[str, Any]) -> ToolResult:
        specs = a.get("hypotheses")
        if not isinstance(specs, list) or not specs:
            return ToolResult(False, "give hypotheses: [{target, when, then}] or [{target, program, actions}]")
        hyps, errs = [], []
        for sp in specs[:8]:
            try:
                hyps.append(hypothesis_from_spec(sp))
            except (ValueError, TypeError) as e:
                errs.append(str(e))
        acc = wm.add_hypotheses(hyps, proposer=f"learner/{lc.level}") if hyps else []
        log = wm.proposal_log[-1] if hyps else {"rejected": [], "duplicate": 0}
        out = {"accepted": [{"id": h, "text": wm.hyps[h].text()} for h in acc],
               "rejected": [list(r) for r in log.get("rejected", [])], "duplicates": log.get("duplicate", 0),
               "parse_errors": errs}
        return ToolResult(bool(acc), json.dumps(out, default=str)[:3000])

    hyp = {"type": "object", "properties": {"target": _S, "when": {"type": "array"}, "then": {}, "why": _S,
                                            "program": _S, "actions": _SL}}
    prog_doc = ("A hypothesis that no when/then rule can say may instead be a program: {\"target\": ..., "
                "\"program\": \"def applies(state, action, args):\\n    return ...\\ndef predict(state, action, "
                "args):\\n    return ...\", \"actions\": [action keys it covers]} (plain expressions only: no "
                "imports, loops or mutation; it runs in a sandbox and is rejected if it errs on any recorded case).")
    return [
        ToolSpec("wm_retrieve", "World-model hypotheses (id, status, evidence, rule) for an action or target.",
                 _obj({"action": _S, "target": _S, "k": {"type": "integer"}}), wm_retrieve),
        ToolSpec("wm_test_hypothesis", "Score a when/then rule (or a program) on every recorded transition without "
                 'adding it. Example: {"target": "status", "when": [["eq", "action", "post_x/items"], '
                 '["gt", "args.body.n", 10]], "then": "err:..."}. ' + prog_doc,
                 _obj({"target": _S, "when": {"type": "array"}, "then": {}, "program": _S, "actions": _SL},
                      ["target"]), wm_test_hypothesis),
        ToolSpec("wm_add_hypotheses", "Propose when/then rules; the world model admits those consistent with the "
                 "record. when = list of [op, feature, value]; ops eq ne le gt (feature vs constant), eqp nep lep gtp "
                 "(feature vs feature), has hasnt (feature present); features: action, args.<field>, <entity>.<attr>; "
                 "then = the exact outcome value (status class such as ok or err:...). " + prog_doc,
                 _obj({"hypotheses": {"type": "array", "items": hyp}}, ["hypotheses"]), wm_add_hypotheses),
    ]


def learner_tools(lc: LearnContext, extra: list[ToolSpec] | None = None) -> list[ToolSpec]:
    return knowledge_tools(lc) + world_model_tools(lc) + list(extra or [])
