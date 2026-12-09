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
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Sequence

from .schema import (Candidate, Entry, Question, Scope, SettleCase, ValidationError, is_within, norm_path,
                     scope_closeness, scope_relation, situation_match, union)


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
           include_contradictions: bool = True, include_open_lines: bool = False) -> list[DocketItem]:
    """Open items relevant at ``scope`` (and the situation ``context``), highest priority first."""
    q = norm_path(scope)
    items: list[DocketItem] = []
    linked_q: set[str] = set()
    for i in view.ids(kinds=("question",)):
        e = view.peek(i)
        if e.question is None or e.question.state != "open":
            continue
        rel = scope_relation(e.scope, q)
        if rel in (None, "excluded") or not situation_match(e.scope, context):
            continue
        c = scope_closeness(e.scope, q)
        items.append(DocketItem(i, "question", e.question.question, e.scope.label(), float(e.question.priority),
                                e.question.working_default, list(e.question.settle), list(e.question.candidates),
                                list(e.question.about), e.question.opened_t, c))
        linked_q.update(e.question.about)
    if include_contradictions:
        for i in view.ids(kinds=("contradiction",)):
            e = view.peek(i)
            ci = e.contradiction
            if ci is None or ci.state != "open" or (ci.question and ci.question in view
                                                     and view.peek(ci.question).question is not None
                                                     and view.peek(ci.question).question.state == "open"):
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
                  t: int | None = None) -> Entry:
    """Open a docket item. ``settle`` must name at least one case that would settle it."""
    t = tx.t if t is None else t
    qid = id or tx.new_id("question", question)
    paths = [scope] if isinstance(scope, str) else list(scope)
    b = brief or (question if len(question) <= 300 else question[:297].rsplit(" ", 1)[0] + "...")
    e = Entry(id=qid, kind="question", brief=b, body=body, scope=Scope(paths=paths, where=dict(where or {})),
              status="hypothesis", first_seen_t=t, derived_from=list(derived_from),
              question=Question(question=question, settle=list(settle), candidates=list(candidates),
                                working_default=working_default, about=list(about), priority=float(priority),
                                opened_t=t))
    for a in about:
        if tx.exists(a):
            tx.link(a, "questions", qid)
    return tx.add(e)


def advance(tx: Any, qid: str, *, candidates: Mapping[str, str] | None = None, evidence: Sequence[str] = (),
            working_default: str | None = None, priority: float | None = None,
            settle: Sequence[SettleCase] | None = None, note: str = "") -> Entry:
    """Move an open question: update candidate statuses (label -> open/excluded/confirmed) with evidence, the
    working default, priority or settle cases. ``note`` is appended to the body."""
    e = tx.get(qid)
    if e.question is None or e.question.state != "open":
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
    """Close a question ('settled' or 'dropped'). Write the settled fact as its own entry first; the question is
    kept (retired) with its resolution so the docket's history stays in the repository."""
    t = tx.t if t is None else t
    if state not in ("settled", "dropped"):
        raise ValidationError([f"[{qid}] close state must be 'settled' or 'dropped'"])
    e = tx.get(qid)
    if e.question is None or e.question.state != "open":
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


def as_dicts(items: Sequence[Any]) -> list[dict[str, Any]]:
    """JSON-ready form of docket items or settle matches (for a selector in another process)."""
    return [dataclasses.asdict(x) for x in items]
