"""Learner tools over the knowledge repository and the world model (ARCHITECTURE_V2 §4 L2, §7).

Every tool is a ``swm2.runtime.ToolSpec`` whose handler takes a ``LearnSession``; the engines (E1/E2) only decide how
the LLM uses them. Writes go through ``swm2.knowledge`` transactions, one transaction (= one git commit) per tool
call, authored ``learner/<level>``, with provenance:

* every write must cite evidence ids, and every id must resolve to something the system logged: a world-model
  transition id (``<env>:<episode>:<step>``), a feedback record (``<env>:<episode>:feedback``) or an episode record
  (``<env>:<episode>``). Unknown ids are refused with a legible error and nothing is written -- the learner cannot
  cite evidence that does not exist (criterion A: "evidence refs resolve to logged transitions or feedback");
* ``derived_from`` gets the cited ids; the commit's journal line gets ``{"provenance": {"episode", "level",
  "session", "tool"}}``.

World-model hypotheses proposed by the learner are *rules* (``when`` literals + ``then`` value). Program hypotheses
are refused here: the world model evaluates programs in-process, and learned code must only ever run under
``swm2.sandbox`` (P2 brief). Admission is the world model's mechanical gate (``WorldModel.add_hypotheses``).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable

from swm2.knowledge import (Candidate, Entry, Repository, Scope, SettleCase, ValidationError, close_question,
                            learner_index, norm_path, open_question, record_contradiction)
from swm2.knowledge.schema import BRIEF_MAX_CHARS, path_ok
from swm2.runtime.loop import ToolResult, ToolSpec
from swm2.wm import Hypothesis, Lit, ProgramError, WorldModel, program
from swm2.wm.hypothesis import LIT_OPS

WRITE_KINDS = ("fact", "rule", "mechanism", "example")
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


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


_S = {"type": "string"}
_SL = {"type": "array", "items": {"type": "string"}}


def _one_line(s: Any, cap: int = BRIEF_MAX_CHARS) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= cap else s[: cap - 3].rstrip() + "..."


def _ids(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        x = [x]
    return [str(i).strip() for i in x if str(i).strip()] if isinstance(x, list) else []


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


class _Writer:
    """One transaction per write, with provenance checks."""

    def __init__(self, lc: LearnContext, session: Any, tool: str):
        self.lc, self.session, self.tool = lc, session, tool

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
            with lc.repo.transaction(_one_line(f"{lc.level} {self.tool}: {message}", 200), t=lc.t,
                                     author=lc.author) as tx:
                out = fn(tx)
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


def _scope(lc: LearnContext, a: dict[str, Any]) -> Scope:
    paths = _ids(a.get("scope_paths")) or ([lc.scope] if lc.scope else [])
    paths = [norm_path(p) for p in paths]
    bad = [p for p in paths if not path_ok(p)]
    if bad:
        raise ValueError(f"bad scope paths {bad} (segments [a-z0-9][a-z0-9_.:-]*, '/'-separated)")
    return Scope(paths=paths, when=_one_line(a.get("when", ""), 400), not_when=_one_line(a.get("not_when", ""), 400))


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
        scope = _scope(lc, a)

        def fn(tx: Any) -> str:
            eid = tx.new_id(kind, brief)
            e = Entry(id=eid, kind=kind, brief=brief, body=str(a.get("body", "") or "")[:4000], scope=scope,
                      status="hypothesis", derived_from=list(dict.fromkeys(ev + ([lc.episode] if lc.episode else []))),
                      evidence_for=ev, last_confirmed_t=lc.t, tags=_ids(a.get("tags"))[:8])
            if hid:
                e.payload, e.payload_type = _hyp_payload(lc.wm, hid), PAYLOAD_TYPE
                e.meta = {"wm_hypothesis": hid}
            tx.add(e)
            return eid
        try:
            eid, sid = w.commit(brief, fn)
        except ValueError as e:
            return ToolResult(False, str(e))
        return ToolResult(True, f"added [{eid}] (commit {str(sid)[:10]})")

    def _evidence_op(name: str, op: str) -> Callable[[Any, dict[str, Any]], ToolResult]:
        def h(s: Any, a: dict[str, Any]) -> ToolResult:
            w = _Writer(lc, s, name)
            eid = str(a.get("id", "")).strip()
            if eid not in repo.view:
                return ToolResult(False, f"no entry {eid!r}")
            ev = _ids(a.get("evidence"))
            err = w.check_evidence(ev)
            if err:
                return ToolResult(False, err)

            def fn(tx: Any) -> None:
                if op == "confirm":
                    tx.confirm(eid, ev, promote=bool(a.get("promote", False)))
                else:
                    tx.contradict(eid, ev, demote=bool(a.get("demote", False)))
            try:
                _, sid = w.commit(f"{op} {eid}", fn)
            except ValueError as e:
                return ToolResult(False, str(e))
            return ToolResult(True, f"{op}ed [{eid}] with {len(ev)} evidence ids (commit {str(sid)[:10]})")
        return h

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

        def fn(tx: Any) -> str:
            nid = tx.new_id(oe.kind, brief)
            sc = _scope(lc, a) if a.get("scope_paths") else oe.scope
            ne = Entry(id=nid, kind=oe.kind, brief=brief, body=str(a.get("body", "") or "")[:4000], scope=sc,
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

        def fn(tx: Any) -> str:
            e = open_question(tx, q, scope=lc.scope, settle=[SettleCase(description=settle,
                                                                       probe=_one_line(a.get("probe", ""), 400))],
                              candidates=cands, about=about, priority=float(a.get("priority", 0.5) or 0.5),
                              derived_from=ev + ([lc.episode] if lc.episode else []))
            return e.id
        try:
            qid, sid = w.commit(q, fn)
        except (ValueError, TypeError) as e:
            return ToolResult(False, str(e))
        return ToolResult(True, f"opened [{qid}] (commit {str(sid)[:10]})")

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
        try:
            c, sid = w.commit("contradiction " + " vs ".join(ids), lambda tx: record_contradiction(
                tx, ids, evidence=evmap, note=_one_line(a.get("note", ""), 600),
                settle=[SettleCase(description=_one_line(a.get("settle", "an observation where they disagree"), 600))]))
        except (ValueError, KeyError) as e:
            return ToolResult(False, str(e))
        return ToolResult(True, f"recorded [{c.id}] (commit {str(sid)[:10]})")

    ev = {"type": "array", "items": {"type": "string"}, "description": "evidence ids from the material"}
    return [
        ToolSpec("kn_search", "Search the knowledge repository.", _obj({"query": _S, "kinds": _SL, "k": {"type": "integer"}}, ["query"]), kn_search),
        ToolSpec("kn_read", "Read one entry in full.", _obj({"id": _S}, ["id"]), kn_read),
        ToolSpec("kn_index", "Index of the repository in this scope (id, age, status, brief).", _obj({"scope": _S}), kn_index),
        ToolSpec("kn_add", "Add an entry: kind fact | rule | mechanism | example; mechanism needs hypothesis_id "
                 "(a fact or rule may also carry one, making it checkable).",
                 _obj({"kind": _S, "brief": _S, "body": _S, "when": _S, "not_when": _S, "scope_paths": _SL,
                       "evidence": ev, "hypothesis_id": _S, "tags": _SL}, ["kind", "brief", "evidence"]), kn_add),
        ToolSpec("kn_confirm", "Record confirming evidence for an entry (promote=true marks it confirmed).",
                 _obj({"id": _S, "evidence": ev, "promote": {"type": "boolean"}}, ["id", "evidence"]),
                 _evidence_op("kn_confirm", "confirm")),
        ToolSpec("kn_contradict", "Record contradicting evidence (demote=true marks it contradicted).",
                 _obj({"id": _S, "evidence": ev, "demote": {"type": "boolean"}}, ["id", "evidence"]),
                 _evidence_op("kn_contradict", "contradict")),
        ToolSpec("kn_supersede", "Replace an entry by a new version (old kept, linked, dated drift).",
                 _obj({"old_id": _S, "brief": _S, "body": _S, "evidence": ev, "note": _S, "hypothesis_id": _S,
                       "scope_paths": _SL}, ["old_id", "brief", "evidence"]), kn_supersede),
        ToolSpec("kn_open_question", "Open a docket question with the observation that would settle it.",
                 _obj({"question": _S, "settle": _S, "probe": _S, "candidates": _SL, "about": _SL, "evidence": ev,
                       "priority": {"type": "number"}}, ["question", "settle"]), kn_open_question),
        ToolSpec("kn_close_question", "Close a docket question (write the settled fact first).",
                 _obj({"id": _S, "resolution": _S, "evidence": ev}, ["id", "resolution", "evidence"]), kn_close_question),
        ToolSpec("kn_record_contradiction", "Record that entries cannot all hold, with evidence per entry.",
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
