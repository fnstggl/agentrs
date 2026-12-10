"""The docket: open questions and hypotheses, each with the case that would settle it.

Consumed by the exploration / experiment selector (``docket``, ``settleable``) and written by the learner
(``open_question``, ``advance``, ``close_question``) inside a transaction.

Adapted from hermit (Apache-2.0, https://github.com/Infini-AI-Lab/hermit @ 95164814, see ../NOTICE): one
case per open investigation naming "the case shape that would settle it", rewritten in place as it moves and
closed when it settles (``hermit/adapter/templates/mwm/meta/cases/README.md``,
``agent/evolver/methods/mwm/materials/skills/keep-journal/SKILL.md:42-77``); the 3,000-character cap per case
(``maintenance/docket.py:35``). Redesigned: a case is a typed ``question`` entry with candidates, a working
default, machine-checkable settle cases (scope + situation constraints + probe), a priority, and a closure that
keeps the question (retired) instead of deleting the file, so it stays in the repository's history.

Capacity (``docket_max_open`` in repo.json, default 24 open questions). What happens when a new question would
exceed it is the ``overflow`` policy of ``open_question`` / ``consolidate.record_contradiction`` (argument, else
``docket_overflow`` in repo.json, else ``"error"``):

* ``"error"`` (default, the original behaviour): the commit fails validation with "docket full".
* ``"defer"``: rank the open questions and the new one by priority (higher first), then age (older first; an
  existing question wins a tie against the newcomer), then id. The top ``cap`` stay open; the rest -- the newcomer
  or the lowest-ranked open question -- become ``deferred``: kept with status ``hypothesis`` and ``meta.deferred``
  saying when and why, not counted against the cap, and not served (not in ``docket``/``settleable``/the push
  package; still readable by id, in the learner index and in ``docket(..., include_deferred=True)``).
  ``promote_deferred(tx)`` reopens the best-ranked deferred questions while there is room.
* ``"merge"``: first look for a question (open, else deferred) about the same entries -- its ``about`` ids
  overlap the newcomer's -- or with the same question text; merge the newcomer into it (candidates, ``about``,
  settle cases, provenance and scope paths unioned; priority = max; the merged question text is appended to the
  body and listed in ``meta.merged_questions``) and return it. A deferred target that now outranks the
  lowest-ranked open question swaps with it. With no target (or if the merged question would exceed 3,000
  characters) the newcomer is ranked as under ``"defer"``.

Nothing is dropped silently: every merge, deferral and promotion is a journal op (``docket_overflow`` note).
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any, Mapping, Sequence

from .schema import (QUESTION_MAX_CHARS, Candidate, Entry, Question, Scope, SettleCase, ValidationError, is_within,
                     norm_path, scope_closeness, scope_relation, situation_match, union)

OVERFLOW_POLICIES = ("error", "defer", "merge")
LIVE_STATES = ("open", "deferred")  # questions that are not closed


@dataclasses.dataclass
class DocketItem:
    id: str
    kind: str  # 'question' | 'contradiction' | 'open_line'
    question: str
    scope: str
    priority: float
    working_default: str = ""
    settle: list[SettleCase] = dataclasses.field(default_factory=list)
    candidates: list[Candidate] = dataclasses.field(default_factory=list)
    about: list[str] = dataclasses.field(default_factory=list)
    opened_t: int | None = None
    closeness: float = 0.0
    state: str = "open"  # question state ('deferred' only with include_deferred=True)

    def line(self, full: bool = False) -> str:
        s = f"- [{self.id}] {self.question}"
        if self.working_default:
            s += f" -- working default: {self.working_default}"
        if self.settle:
            s += " -- settled by: " + (self.settle[0].description if not full else
                                      " | ".join(c.description + (f" (do: {c.probe})" if c.probe else "")
                                                 for c in self.settle))
        if full and self.candidates:
            s += " -- candidates: " + "; ".join(f"{c.label} [{c.status}]" for c in self.candidates)
        return s


@dataclasses.dataclass
class SettleMatch:
    question_id: str
    case_index: int
    case: SettleCase
    score: float
    scope_fit: str  # 'here' (the current situation is inside the case's scope) | 'below' (navigate further down)
    satisfied: list[str]
    unknown: list[str]


def docket(view: Any, scope: str = "", context: Mapping[str, Any] | None = None, k: int | None = None, *,
           include_contradictions: bool = True, include_open_lines: bool = False,
           include_deferred: bool = False) -> list[DocketItem]:
    """Open items relevant at ``scope`` (and the situation ``context``), highest priority first. Deferred
    questions (docket over capacity) are not served unless ``include_deferred``."""
    q = norm_path(scope)
    items: list[DocketItem] = []
    linked_q: set[str] = set()
    states = LIVE_STATES if include_deferred else ("open",)
    for i in view.ids(kinds=("question",)):
        e = view.peek(i)
        if e.question is None or e.question.state not in states:
            continue
        rel = scope_relation(e.scope, q)
        if rel in (None, "excluded") or not situation_match(e.scope, context):
            continue
        c = scope_closeness(e.scope, q)
        items.append(DocketItem(i, "question", e.question.question, e.scope.label(), float(e.question.priority),
                                e.question.working_default, list(e.question.settle), list(e.question.candidates),
                                list(e.question.about), e.question.opened_t, c, e.question.state))
        linked_q.update(e.question.about)
    if include_contradictions:
        for i in view.ids(kinds=("contradiction",)):
            e = view.peek(i)
            ci = e.contradiction
            # a contradiction whose question is open (or deferred: kept, not served) is represented by it
            if ci is None or ci.state != "open" or (ci.question and ci.question in view
                                                     and view.peek(ci.question).question is not None
                                                     and view.peek(ci.question).question.state in LIVE_STATES):
                continue
            rel = scope_relation(e.scope, q)
            if rel in (None, "excluded"):
                continue
            settle = [SettleCase(description="an episode in this scope where the conflicting entries prescribe "
                                             "different decisions; record which one the outcome supports",
                                 scope=e.scope.paths[0] if e.scope.paths else "")]
            items.append(DocketItem(i, "contradiction", e.brief, e.scope.label(),
                                    float(e.meta.get("priority", 0.6)), "", settle, [], list(ci.entries),
                                    e.first_seen_t, scope_closeness(e.scope, q)))
    if include_open_lines:
        for i in view.ids(statuses=("hypothesis", "confirmed", "contradicted")):
            e = view.peek(i)
            if not e.open or e.kind in ("question", "contradiction"):
                continue
            rel = scope_relation(e.scope, q)
            if rel in (None, "excluded") or not situation_match(e.scope, context):
                continue
            items.append(DocketItem(i, "open_line", e.open, e.scope.label(), 0.3, "", [], [], [i],
                                    e.first_seen_t, scope_closeness(e.scope, q)))
    items.sort(key=lambda it: (-it.priority, -it.closeness, it.opened_t if it.opened_t is not None else 10 ** 12,
                               it.id))
    return items[:k] if k is not None else items


def settleable(view: Any, scope: str = "", context: Mapping[str, Any] | None = None, k: int | None = None,
               ) -> list[SettleMatch]:
    """Which open questions the agent's current situation could settle, best first.

    A settle case matches when the current scope lies inside the case's scope ('here') or the case's scope lies
    below the current one ('below': reachable by going further down), and no stated situation constraint is
    violated by ``context``. Score = priority x scope fit x share of constraints known to hold (unknown = half).
    """
    q = norm_path(scope)
    ctx = {str(a).strip().lower(): str(b).strip().lower() for a, b in (context or {}).items() if b is not None}
    out: list[SettleMatch] = []
    for it in docket(view, scope=q, context=context, include_contradictions=True):
        for n, case in enumerate(it.settle):
            cs = case.scope
            if cs == "" or q == "" or is_within(q, cs):
                fit, f = "here", 1.0
            elif is_within(cs, q):
                fit, f = "below", 0.6
            else:
                continue
            sat, unk, bad = [], [], False
            for field, allowed in case.where.items():
                if field not in ctx:
                    unk.append(field)
                elif ctx[field] in allowed:
                    sat.append(field)
                else:
                    bad = True
                    break
            if bad:
                continue
            n_c = len(case.where)
            frac = 1.0 if n_c == 0 else (len(sat) + 0.5 * len(unk)) / n_c
            out.append(SettleMatch(it.id, n, case, round(it.priority * f * frac, 6), fit, sat, unk))
    out.sort(key=lambda m: (-m.score, m.question_id, m.case_index))
    return out[:k] if k is not None else out


# ================================================================================================ writes
def open_question(tx: Any, question: str, *, scope: str | Sequence[str] = "", settle: Sequence[SettleCase],
                  id: str | None = None, brief: str | None = None, candidates: Sequence[Candidate] = (),
                  about: Sequence[str] = (), working_default: str = "", priority: float = 0.5, body: str = "",
                  derived_from: Sequence[str] = (), where: Mapping[str, Any] | None = None,
                  t: int | None = None, overflow: str | None = None) -> Entry:
    """Open a docket item. ``settle`` must name at least one case that would settle it.

    ``overflow`` says what happens when the docket is at capacity (see the module docstring): ``"error"``
    (default unless repo.json sets ``docket_overflow``), ``"defer"`` or ``"merge"``. Returns the question that now
    carries it: the new entry (``state`` 'open' or 'deferred') or, after a merge, the existing question."""
    t = tx.t if t is None else t
    policy = _policy(tx, overflow)
    qid = id or tx.new_id("question", question)
    paths = [scope] if isinstance(scope, str) else list(scope)
    b = brief or (question if len(question) <= 300 else question[:297].rsplit(" ", 1)[0] + "...")
    e = Entry(id=qid, kind="question", brief=b, body=body, scope=Scope(paths=paths, where=dict(where or {})),
              status="hypothesis", first_seen_t=t, derived_from=list(derived_from),
              question=Question(question=question, settle=list(settle), candidates=list(candidates),
                                working_default=working_default, about=list(about), priority=float(priority),
                                opened_t=t))
    cap = _cap(tx)
    if cap and policy != "error":
        open_now = _questions(tx, ("open",))
        if len(open_now) >= cap:
            if policy == "merge":
                merged = _merge_into_existing(tx, e, open_now, cap, t)
                if merged is not None:
                    return merged
            return _add_ranked(tx, e, open_now, cap, t, policy)
    for a in about:
        if tx.exists(a):
            tx.link(a, "questions", qid)
    return tx.add(e)


def promote_deferred(tx: Any, *, k: int | None = None, t: int | None = None) -> list[str]:
    """Reopen deferred questions, best-ranked first (priority, then age, then id), while the docket has room
    (all of them if there is no cap), at most ``k``. Returns the reopened ids. Call it after closing questions."""
    t = tx.t if t is None else t
    cap = _cap(tx)
    room = (cap - len(_questions(tx, ("open",)))) if cap else 10 ** 9
    if k is not None:
        room = min(room, k)
    out: list[str] = []
    for e in sorted(_questions(tx, ("deferred",)), key=_rank_key):
        if len(out) >= room:
            break
        _set_state(tx, e.id, "open", t, reason="room on the docket")
        out.append(e.id)
    if out:
        tx.note(docket_overflow={"action": "promote", "ids": out, "t": t})
    return out


# ------------------------------------------------------------------------------------------ overflow internals
def _cap(tx: Any) -> int:
    cfg = getattr(getattr(tx, "repo", None), "config", None) or {}
    return int(cfg.get("docket_max_open", 0) or 0)


def _policy(tx: Any, overflow: str | None) -> str:
    if overflow is None:
        cfg = getattr(getattr(tx, "repo", None), "config", None) or {}
        overflow = str(cfg.get("docket_overflow", "error") or "error")
    if overflow not in OVERFLOW_POLICIES:
        raise ValidationError([f"docket overflow policy must be one of {OVERFLOW_POLICIES}, not {overflow!r}"])
    return overflow


def _questions(tx: Any, states: Sequence[str]) -> list[Entry]:
    return [e for e in tx.entries(kinds=("question",)) if e.question is not None and e.question.state in states]


def _rank_key(e: Entry, new_id: str = "") -> tuple:
    """Keep order: higher priority, then older, then existing before the newcomer, then id."""
    q = e.question
    return (-float(q.priority), q.opened_t if q.opened_t is not None else 10 ** 12, e.id == new_id, e.id)


def _set_state(tx: Any, qid: str, state: str, t: int | None, *, reason: str) -> Entry:
    e = tx.get(qid)
    hist = dict(e.meta.get("deferred") or {})
    if state == "deferred":
        hist.update(t=t, reason=reason, times=int(hist.get("times", 0)) + 1)
        hist.pop("promoted_t", None)
    else:
        hist.update(promoted_t=t)
    e.question.state = state
    e.meta = {**e.meta, "deferred": hist}
    return tx.put(e)


def _add_ranked(tx: Any, e: Entry, open_now: list[Entry], cap: int, t: int | None, policy: str) -> Entry:
    """Rank the newcomer against the open questions; the top ``cap`` stay open, the rest are deferred."""
    ranked = sorted(open_now + [e], key=lambda x: _rank_key(x, e.id))
    overflow = ranked[cap:]
    reason = f"docket at capacity ({cap} open); ranked below the open questions by priority"
    deferred = []
    for x in overflow:
        if x.id == e.id:
            e.question.state = "deferred"
            e.meta = {**e.meta, "deferred": {"t": t, "reason": reason, "times": 1}}
        else:
            _set_state(tx, x.id, "deferred", t, reason=reason)
        deferred.append(x.id)
    for a in e.question.about:
        if tx.exists(a):
            tx.link(a, "questions", e.id)
    out = tx.add(e)
    tx.note(docket_overflow={"policy": policy, "action": "defer", "new": e.id, "deferred": deferred, "cap": cap,
                             "t": t})
    return out


def _merge_into_existing(tx: Any, e: Entry, open_now: list[Entry], cap: int, t: int | None) -> Entry | None:
    nq = e.question
    about = set(nq.about)
    text = " ".join(nq.question.lower().split())
    best = None
    for x in _questions(tx, LIVE_STATES):
        overlap = len(about & set(x.question.about))
        same_text = " ".join(x.question.question.lower().split()) == text
        if not overlap and not same_text:
            continue
        key = (-overlap, -int(same_text), x.question.state != "open", _rank_key(x))
        if best is None or key < best[0]:
            best = (key, x)
    if best is None:
        return None
    target = tx.get(best[1].id)
    q = target.question
    for c in nq.candidates:
        if (c.entry_id and any(x.entry_id == c.entry_id for x in q.candidates)) or any(
                (x.label, x.statement, x.entry_id) == (c.label, c.statement, c.entry_id) for x in q.candidates):
            continue
        c2, n, labels = copy.deepcopy(c), 2, {x.label for x in q.candidates}
        while c2.label in labels:
            c2.label, n = f"{c.label}-{n}", n + 1
        q.candidates.append(c2)
    q.about = union(q.about, nq.about)
    for s in nq.settle:
        if s not in q.settle:
            q.settle.append(copy.deepcopy(s))
    q.priority = max(float(q.priority), float(nq.priority))
    if not q.working_default and nq.working_default:
        q.working_default = nq.working_default
    target.derived_from = union(target.derived_from, e.derived_from)
    if target.scope.paths and e.scope.paths:
        target.scope.paths = union(target.scope.paths, e.scope.paths)
    elif not e.scope.paths and not e.scope.excludes:  # the newcomer applies everywhere
        target.scope.paths = []
        target.scope.excludes = []
    target.body = (target.body + "\n" if target.body else "") + f"Merged question (t={t}): {nq.question}"
    target.meta = {**target.meta, "merged_questions": list(target.meta.get("merged_questions", []))
                   + [{"question": nq.question, "t": t, "about": list(nq.about)}]}
    size = len(q.question) + len(target.body) + sum(len(s.description) + len(s.probe) for s in q.settle)
    if size > QUESTION_MAX_CHARS:
        return None  # too big to merge: rank it instead
    tx.put(target)
    for a in nq.about:
        if tx.exists(a) and a != target.id:
            tx.link(a, "questions", target.id)
    info: dict[str, Any] = {"policy": "merge", "action": "merge", "into": target.id, "question": nq.question[:300],
                            "about": list(nq.about), "t": t}
    if q.state == "deferred" and open_now:  # (only reached at capacity) a deferred target that now outranks the
        low = max(open_now, key=_rank_key)  # lowest-ranked open question swaps with it
        if _rank_key(tx.peek(target.id)) < _rank_key(low):
            _set_state(tx, low.id, "deferred", t, reason=f"docket at capacity ({cap} open); outranked by "
                                                          f"{target.id} after a merge")
            _set_state(tx, target.id, "open", t, reason="outranks the lowest open question after a merge")
            info.update(deferred=[low.id], promoted=[target.id])
    tx.note(docket_overflow=info)
    return tx.get(target.id)


def advance(tx: Any, qid: str, *, candidates: Mapping[str, str] | None = None, evidence: Sequence[str] = (),
            working_default: str | None = None, priority: float | None = None,
            settle: Sequence[SettleCase] | None = None, note: str = "") -> Entry:
    """Move an open question: update candidate statuses (label -> open/excluded/confirmed) with evidence, the
    working default, priority or settle cases. ``note`` is appended to the body."""
    e = tx.get(qid)
    if e.question is None or e.question.state not in LIVE_STATES:
        raise ValidationError([f"[{qid}] is not an open question"])
    qq = e.question
    for label, status in (candidates or {}).items():
        for c in qq.candidates:
            if c.label == label:
                c.status = status
                c.evidence = union(c.evidence, evidence)
                break
        else:
            raise ValidationError([f"[{qid}] no candidate {label!r}"])
    if working_default is not None:
        qq.working_default = working_default
    if priority is not None:
        qq.priority = float(priority)
    if settle is not None:
        qq.settle = list(settle)
    e.derived_from = union(e.derived_from, evidence)
    if note:
        e.body = (e.body + "\n" if e.body else "") + note
    return tx.put(e)


def close_question(tx: Any, qid: str, *, resolution: str, settled_by: Sequence[str] = (), state: str = "settled",
                   t: int | None = None) -> Entry:
    """Close a question ('settled' or 'dropped'), open or deferred. Write the settled fact as its own entry first;
    the question is kept (retired) with its resolution so the docket's history stays in the repository. Closing
    frees a slot; ``promote_deferred(tx)`` refills it from the deferred questions."""
    t = tx.t if t is None else t
    if state not in ("settled", "dropped"):
        raise ValidationError([f"[{qid}] close state must be 'settled' or 'dropped'"])
    e = tx.get(qid)
    if e.question is None or e.question.state not in LIVE_STATES:
        raise ValidationError([f"[{qid}] is not an open question"])
    e.question.state = state
    e.question.closed_t = t
    e.question.resolution = resolution
    e.question.resolved_by = union(e.question.resolved_by, settled_by)
    e.status = "retired"
    if t is not None:
        e.valid_to_t = t
    e.derived_from = union(e.derived_from, settled_by)
    return tx.put(e)


def contradiction_question(tx: Any, entry_ids: Sequence[str], *, supporting: Mapping[str, Sequence[str]],
                           contradicting: Sequence[str] = (), note: str = "", priority: float = 0.6,
                           overflow: str | None = "merge", t: int | None = None) -> Entry:
    """R2.3: contradicting evidence becomes ONE open question linked to both sides.

    ``entry_ids``: the entries in conflict (one entry against bare evidence, or two or more entries);
    ``supporting``: entry id -> the evidence that supports it; ``contradicting``: evidence against them (for a
    single entry). If a live contradiction question about exactly these entries exists (``links.questions`` of the
    first entry, ``meta.contradiction``), it is updated -- evidence lists, provenance and body unioned -- instead
    of opening another; otherwise a question is opened with one candidate per entry (plus "does not hold" for a
    single entry), ``about`` = the entries, settle case = an episode where the readings predict different
    outcomes. The question carries ``meta.contradiction = {"entries", "supporting", "contradicting"}``, which
    ``hygiene.unresolved_contradictions`` reads. ``overflow`` as in ``open_question`` (default ``"merge"``: a full
    docket merges or defers instead of refusing the write)."""
    t = tx.t if t is None else t
    ids = list(dict.fromkeys(entry_ids))
    if not ids:
        raise ValidationError(["contradiction_question needs at least one entry"])
    ents = [tx.get(i) for i in ids]
    sup = {i: list(dict.fromkeys(supporting.get(i, []))) for i in ids}
    con = list(dict.fromkeys(contradicting))
    evidence = union(*sup.values(), con)
    line = f"t={t}: " + "; ".join(f"[{i}] supported by {', '.join(v[:4]) or 'nothing cited'}"
                                  + (f" (+{len(v) - 4})" if len(v) > 4 else "") for i, v in sup.items())
    if con:
        line += f"; contradicted by {', '.join(con[:6])}" + (f" (+{len(con) - 6})" if len(con) > 6 else "")
    if note:
        line += f" -- {note}"
    for qid in ents[0].links.get("questions", []):
        q = tx.peek(qid)
        info = (q.meta or {}).get("contradiction") if q is not None else None
        if not info or q.question is None or q.question.state not in LIVE_STATES or \
                sorted(info.get("entries", [])) != sorted(ids):
            continue
        e = tx.get(qid)
        cur = dict(e.meta["contradiction"])
        cur["supporting"] = {i: union(cur.get("supporting", {}).get(i, []), sup[i]) for i in ids}
        cur["contradicting"] = union(cur.get("contradicting", []), con)
        e.meta = {**e.meta, "contradiction": cur}
        e.derived_from = union(e.derived_from, evidence)
        e.body = (e.body + "\n" if e.body else "") + line
        if len(e.question.question) + len(e.body) + sum(len(s.description) + len(s.probe)
                                                         for s in e.question.settle) > QUESTION_MAX_CHARS:
            e.body = e.body[-(QUESTION_MAX_CHARS // 2):]
        tx.put(e)
        tx.note(contradiction_question={"action": "update", "id": qid, "entries": ids, "t": t})
        return tx.get(qid)
    if len(ids) == 1:
        e0 = ents[0]
        question = f"Does [{e0.id}] hold? \"{e0.brief[:200]}\" -- supporting and contradicting evidence disagree"
        cands = [Candidate(label="holds", statement=e0.brief[:300], entry_id=e0.id),
                 Candidate(label="fails", statement="it does not hold as stated in this scope (or only in a "
                                                    "narrower situation)")]
    else:
        question = "Which holds: " + " or ".join(f"[{e.id}]" for e in ents) + "?"
        cands = [Candidate(label=e.id, statement=e.brief[:300], entry_id=e.id) for e in ents]
    paths = [] if any(e.scope.is_global for e in ents) else union(*[e.scope.paths for e in ents])
    settle = [SettleCase(description="an episode in this scope where the readings predict different outcomes; "
                                     "record which one the outcome supports (then close this question)",
                         scope=paths[0] if len(paths) == 1 else "")]
    q = open_question(tx, question, scope=paths, settle=settle, candidates=cands, about=ids, priority=priority,
                      body=line, derived_from=evidence, t=t, overflow=overflow)
    e = tx.get(q.id)
    info = {"entries": ids, "supporting": sup, "contradicting": con}
    if (e.meta or {}).get("contradiction") and sorted(e.meta["contradiction"].get("entries", [])) != sorted(ids):
        info = {"entries": union(e.meta["contradiction"]["entries"], ids), "supporting": {
            **e.meta["contradiction"].get("supporting", {}), **sup},
            "contradicting": union(e.meta["contradiction"].get("contradicting", []), con)}
    e.meta = {**e.meta, "contradiction": info}
    tx.put(e)
    for i in ids:
        if q.id not in tx.peek(i).links.get("questions", []):
            tx.link(i, "questions", q.id)
    tx.note(contradiction_question={"action": "open", "id": q.id, "entries": ids, "t": t})
    return tx.get(q.id)


def as_dicts(items: Sequence[Any]) -> list[dict[str, Any]]:
    """JSON-ready form of docket items or settle matches (for a selector in another process)."""
    return [dataclasses.asdict(x) for x in items]
