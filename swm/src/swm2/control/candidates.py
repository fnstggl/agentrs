"""Typed candidates from every store, their applicability predicates and their kind-specific compilation.

A ``Candidate`` is the common record the controller reasons about:

    id, kind (constraint | procedure | pitfall | map_route | fact | prediction | source_hint | skill | trajectory),
    source (knowledge | experience | smap | overlay | sources | wm | skills | raw), scope, ``render(max_tokens)``,
    ``applies`` (predicates), status (confirmed | hypothesis | observed | provisional), support / against,
    confidence, services and ordered operations it talks about, an optional ``claim`` (key, value) used to detect
    conflicts, ``expect`` (what the executor's ACTIONS must look like for the item to count as followed), and
    ``never`` -- the reason it may never be shown (retired, contradicted, expired, superseded, quarantined;
    ``needs_2_episodes`` / ``workspace_state`` for a promoted overlay fact that one episode only observed or that
    another episode contradicted; ``instance_data`` when its rendering names records of a source episode;
    ``same_task_source`` when it was extracted from the very task being run and that is excluded).
    ``meta["source_episodes"]``: the episodes the item came from (logged; the leak guard scans against them).

Predicates return TRUE / FALSE / UNKNOWN against the observable ``TaskState`` (``evaluate``):

    service_available(S)   FALSE once the workspace said S is not connected; TRUE after a successful call to S;
                           UNKNOWN before the task touched S
    failing(O[, error])    TRUE when the last action was O and failed (with that error class / code when given) or O
                           is the next step of a plan being followed; UNKNOWN otherwise
    not_done(O)            FALSE once O was executed successfully in this task
    open(ops)              FALSE once every operation in ``ops`` was executed successfully
    no_write_yet()         FALSE after the first successful write
    entity_in_hand(E)      TRUE when records of E came back; UNKNOWN otherwise (absence cannot be observed)
    violated(overlay id)   TRUE when the executor acted against an overlay fact after it was learned
    last_error(regex)      TRUE / FALSE on the last action's error; UNKNOWN before any action
    tool_available(T)      TRUE / FALSE against the environment's tool list; UNKNOWN when it is not known
    outcome(K, values)     an entry that consolidation marked CONDITIONAL on an action's own observed outcome
                           (``meta.swm3.conditional`` / ``scope.where["outcome:<key>"]``; K an action key, a template
                           with {x} segments, or ``fam:<service>``): TRUE once this task observed K with one of the
                           values, FALSE once it observed K with other outcomes only, UNKNOWN before K was tried.
                           Always gating: a conditional entry is shown only after the task-local evidence says it
                           holds here

    decision(X)            the condition of a decision-aware experience X (``swm2.experience.decision``:
                           ``applies_when`` / ``not_when`` over value classes of what a lookup returned) against the
                           reads of THIS task: UNKNOWN before the lookup happened or when it shows a value no earlier
                           run saw, TRUE / FALSE after. Always gating: a conditional plan is shown as a plan only
                           after the lookup matched its branch; before that only its "check first" form is shown

A predicate with ``gate=True`` gates an action: its candidate is shown only when the predicate is TRUE (UNKNOWN is
not TRUE). A soft predicate that is UNKNOWN does not hide the item; it adds risk to its score. FALSE always hides.

Compilation is per kind (no prose dump, no hedging words): a procedure becomes a numbered plan with slots and value
flow, a rule one "Must / Never / Rule" line, a pitfall "If O fails with E: F", a map route "To X, in order: A -> B
(p from ...)", a source hint "check A, then B". A decision item (an experience whose write depends on what a lookup
shows, or a group of such experiences with the same lookups) becomes ONE "Check first" item: the lookups, one line
per alternative ("if <condition> -> <write> (n/n full score)"), "otherwise decide from ...", and the call mechanics
-- never a numbered plan; the matching branch is shown as "When <condition> ...: Plan" once ``decision`` is TRUE."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections import Counter
from typing import Any, Callable, Iterable

from swm2.experience import decision as _decision
from swm2.experience.extract import key_parts, service_of
from swm2.experience.serving import is_experience
from swm2.knowledge.hygiene import identifier_tokens
from swm2.knowledge.retrieval import tokenize
from swm2.knowledge.schema import approx_tokens, norm_path, scope_relation, situation_match

from .overlay import MIN_PROMOTION_EPISODES, OverlayEntry, TaskState, violated
from .sources import SourceHint

TRUE, FALSE, UNKNOWN = "TRUE", "FALSE", "UNKNOWN"
STATUS_PRIOR = {"confirmed": 1.0, "observed": 1.0, "hypothesis": 0.5, "provisional": 0.3}
K_PROCEDURE = "procedure"  # the candidate kind (not a repository entry: nothing here writes a procedure entry)
ENTRY_KIND = {"rule": "constraint", "fact": "fact", "mechanism": "fact", "procedure": K_PROCEDURE}

_HEDGE = re.compile(
    r"\s*[\(\[](?:unconfirmed|hypothesis|unverified|tentative|provisional|not yet confirmed|to be confirmed|"
    r"needs confirmation|uncertain)[^)\]]*[\)\]]|"
    r"\b(?:it (?:seems|appears) that|possibly|presumably|apparently|probably|perhaps|maybe|i think|we think)\b,?\s*",
    re.I)
_MODAL = re.compile(r"^(?:must|never|always|do not|don't|only|before|after)\b", re.I)
_KEY_IN_TEXT = re.compile(r"\b(?:get|post|put|patch|delete)_[A-Za-z][\w./{}:-]+")


def laplace(n_for: float, n_against: float) -> float:
    return (n_for + 1.0) / (n_for + n_against + 2.0)


@dataclasses.dataclass(frozen=True)
class Pred:
    name: str
    arg: Any = None
    gate: bool = False
    arg2: Any = None

    def label(self) -> str:
        a = self.arg if not isinstance(self.arg, (tuple, list)) else f"{len(self.arg)} ops"
        return f"{self.name}({a if a is not None else ''})"


def evaluate(pred: Pred, state: TaskState, imminent: Iterable[str] = ()) -> tuple[str, list[str]]:
    """-> (TRUE | FALSE | UNKNOWN, ids of the overlay entries the answer rests on)."""
    n, a = pred.name, pred.arg
    if n == "service_available":
        un = state.unavailable()
        if a in un:
            return FALSE, [un[a]]
        return (TRUE, []) if a in state.services_ok else (UNKNOWN, [])
    if n == "failing":
        last = state.last
        if last is not None and not last.ok and last.is_op(str(a)):
            if pred.arg2 and str(pred.arg2).lower() not in last.error.lower():
                return UNKNOWN, []
            return TRUE, []
        return (TRUE, []) if a in set(imminent) else (UNKNOWN, [])
    if n == "not_done":
        return (FALSE, []) if state.done(str(a)) else (TRUE, [])
    if n == "open":
        ops = list(a or ())
        return (FALSE, []) if ops and all(state.done(o) for o in ops) else (TRUE, [])
    if n == "no_write_yet":
        return (FALSE, []) if state.wrote() else (TRUE, [])
    if n == "entity_in_hand":
        want = str(a).lower()
        for e in state.overlay.of_kind("entity_in_hand"):
            ent = str(e.subject.get("entity", "")).lower()
            if ent == want or ent.split(":")[-1].rstrip("s") == want.split(":")[-1].rstrip("s"):
                return TRUE, [e.id]
        return UNKNOWN, []
    if n == "violated":
        e = state.overlay.entries.get(str(a))
        return (TRUE, [e.id]) if e is not None and violated(state, e) else (UNKNOWN, [])
    if n == "last_error":
        last = state.last
        if last is None:
            return UNKNOWN, []
        return (TRUE, []) if (not last.ok and re.search(str(a), last.error, re.I)) else (FALSE, [])
    if n == "outcome":
        return _outcome(str(a), [str(v).lower() for v in (pred.arg2 or [])], state), []
    if n == "decision":
        return _decision.evaluate(pred.arg2 or {}, getattr(state, "obs", None))[0], []
    if n == "tool_available":
        if not state.tools:
            return UNKNOWN, []
        return (TRUE, []) if a in state.tools else (FALSE, [])
    return UNKNOWN, []


def _key_matches(pattern: str, key: str) -> bool:
    pattern, key = pattern.lower(), key.lower()
    if pattern.startswith("fam:"):
        head = key.split("/", 1)[0]
        return (head.split("_", 1)[1] if "_" in head and "/" in key else head) == pattern[4:]
    if pattern == key:
        return True
    ps, ks = pattern.split("/"), key.split("/")
    return len(ps) == len(ks) and all(a == b or (a.startswith("{") and a.endswith("}")) for a, b in zip(ps, ks))


def _outcome(key: str, values: list[str], state: TaskState) -> str:
    """Observed outcomes of ``key`` in THIS task against the outcomes a conditional entry needs."""
    seen = {s.status for s in state.steps if _key_matches(key, s.key) or _key_matches(key, s.op)}
    if not seen:
        return UNKNOWN

    def same(want: str, got: str) -> bool:
        return want == got or (want == "err" and got.startswith("err")) or (got == "err" and want.startswith("err"))
    if key.lower().startswith("fam:"):  # a state of the whole service: every call to it ended the same way
        return TRUE if len(seen) == 1 and any(same(v, next(iter(seen))) for v in values) else FALSE
    return TRUE if any(same(v, g) for v in values for g in seen) else FALSE


def conditional_preds(e: Any) -> list[Pred]:
    """Gating predicates for the marks of ``swm2.consolidation`` on an entry (see ``outcome`` above)."""
    need: dict[str, list[str]] = {}
    sw = (e.meta or {}).get("swm3")
    for c in (sw.get("conditional") if isinstance(sw, dict) else None) or []:
        if isinstance(c, dict) and c.get("key") and c.get("value") is not None:
            need.setdefault(str(c["key"]).lower(), []).append(str(c["value"]).lower())
    for feature, values in (e.scope.where or {}).items():
        f = str(feature).lower()
        if f.startswith("outcome:"):
            need.setdefault(f[8:], []).extend(str(v).lower() for v in values)
        elif f.startswith("state:"):
            need.setdefault("fam:" + f[6:], []).extend(str(v).lower() for v in values)
    return [Pred("outcome", k, True, tuple(dict.fromkeys(v))) for k, v in sorted(need.items())]


@dataclasses.dataclass
class Candidate:
    id: str
    kind: str
    source: str
    scope: str
    render: Callable[[int], str]
    search_text: str
    applies: list[Pred] = dataclasses.field(default_factory=list)
    status: str = "hypothesis"
    support: int = 0
    against: int = 0
    confidence: float = 0.5
    services: tuple[str, ...] = ()
    ops: tuple[str, ...] = ()
    claim: tuple[str, str] | None = None
    conflicts: tuple[str, ...] = ()
    expect: dict[str, Any] = dataclasses.field(default_factory=dict)
    never: str = ""
    relevance_hint: float | None = None
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    guard: Callable[["Candidate", str, int], str] | None = None  # leak guard (``swm2.control.leakguard``)

    def text(self, max_tokens: int) -> str:
        """The compiled item. With a ``guard`` (stored items): the rendering is scanned against the item's source
        episodes; it comes back unchanged, re-rendered from the item's generalized fields, or "" -- then ``never``
        is set and the item is not shown."""
        mt = max(8, int(max_tokens))
        if self.source in ("raw",):
            return self.render(mt)
        t = scrub(self.render(mt))
        return self.guard(self, t, mt) if self.guard is not None else t

    def record(self) -> dict[str, Any]:
        """The common record (without the rendered text)."""
        out = {"id": self.id, "kind": self.kind, "source": self.source, "scope": self.scope, "status": self.status,
               "support": self.support, "against": self.against, "confidence": round(self.confidence, 4),
               "services": list(self.services), "ops": list(self.ops)[:12],
               "applies": [p.label() + ("!" if p.gate else "") for p in self.applies],
               "claim": list(self.claim) if self.claim else None}
        if self.meta.get("source_episodes") is not None:  # train / test hygiene: where the item came from
            eps = list(self.meta["source_episodes"])
            out["source_episodes"] = eps[:12]
            out["same_task_source"] = list(self.meta.get("same_task_source") or [])[:12]
        if self.meta.get("leak"):
            out["leak"] = self.meta["leak"]
        return out


def scrub(text: str) -> str:
    """Stored items never carry a record identifier into the prompt (same rule as the knowledge write policy)."""
    for tok, _ in identifier_tokens(text):
        if "{" in tok or "<" in tok:
            continue
        text = text.replace(tok, "?")
    return text


def cut(text: str, max_tokens: int) -> str:
    return text if approx_tokens(text) <= max_tokens else text[: max(0, max_tokens * 4 - 1)].rstrip() + "…"


# ================================================================================================ compilation
def show_key(key: str) -> str:
    method, service, segs = key_parts(key)
    return f"{method.upper()} {service}/{'/'.join(segs)}" if service else str(key)


def _leaves(x: Any, path: str = "") -> list[tuple[str, Any]]:
    if isinstance(x, dict):
        out = []
        for k in sorted(x):
            out += _leaves(x[k], f"{path}.{k}" if path else str(k))
        return out
    if isinstance(x, list):
        out = []
        for v in x[:3]:
            out += _leaves(v, path + "[]")
        return out
    return [(path, x)]


def _arg_name(path: str) -> str:
    if path.startswith("path."):
        return "{id}"
    if path.startswith("params."):
        return "?" + path[7:]
    if path.startswith("body."):
        return path[5:]
    return path


def _slot_src(d: dict[str, Any], index_of: dict[int, int] | None = None) -> str:
    src = d.get("from")
    if isinstance(src, dict):
        return f"←step{int(src['step']) + 1}" + (f".{src['field']}" if src.get("field") else "")
    if src == "instruction":
        return "←task"
    return ""


def plan_step(s: dict[str, Any], slots: dict[str, Any], *, values: bool, sources: bool, seen: set[str]) -> str:
    line = show_key(s["key"]) + (f" x{s['repeat']} (once per item)" if int(s.get("repeat") or 1) > 1 else "")
    parts = []
    for path, v in _leaves(s.get("args") or {}):
        name = _arg_name(path)
        if not values:
            parts.append(name)
            continue
        if isinstance(v, str) and v.startswith("<") and v.endswith(">"):
            sl = v[1:-1]
            src = _slot_src(slots.get(sl) or {}) if sources and sl not in seen else ""
            seen.add(sl)
            parts.append(f"{name}=<{sl}{src}>")
        else:
            parts.append(f"{name}={json.dumps(v, ensure_ascii=False)[:28]}")
    parts = list(dict.fromkeys(parts))
    return line + (": " + ", ".join(parts[:12]) if parts else "")


def compile_plan(p: dict[str, Any], max_tokens: int, *, detail: str = "slots",
                 annotate: Callable[[str], str] | None = None) -> str:
    """Numbered plan of a positive experience. ``detail='abstract'``: operations and argument names only. A
    conditioned experience is headed by its condition (the caller shows it only once the condition holds)."""
    when = ""
    if _decision.state_of(p) == "conditioned" and p.get("applies_when"):
        when = f"When {_decision.cond_text(p['applies_when'])} (it holds here): "
    pat = p.get("pattern") or []
    slots = p.get("slots") or {}
    n = int(p.get("support") or 1)
    tiers = [dict(values=True, sources=True, steps=len(pat)), dict(values=True, sources=False, steps=len(pat)),
             dict(values=False, sources=False, steps=len(pat)), dict(values=False, sources=False, steps=6),
             dict(values=False, sources=False, steps=3)]
    if detail == "abstract":
        tiers = tiers[2:]
    text = ""
    for t in tiers:
        head = when + f"Plan (worked in {n} full-score run{'s' if n != 1 else ''}"
        head += "; <x> = fill in, <x←stepK.field> = take it from step K's result):" if t["sources"] else \
            ("; <x> = fill in):" if t["values"] else "):")
        seen: set[str] = set()
        lines = [head]
        for i, s in enumerate(pat[: t["steps"]]):
            ln = f"{i + 1}. " + plan_step(s, slots, values=t["values"], sources=t["sources"], seen=seen)
            if annotate is not None:
                ln += annotate(s["key"])
            lines.append(ln)
        more = len(pat) - t["steps"] + int(p.get("pattern_truncated") or 0)
        if more > 0:
            lines.append(f"(+{more} more steps)")
        text = "\n".join(lines)
        if approx_tokens(text) <= max_tokens:
            return text
    return cut(text, max_tokens)


def compile_check(members: list[dict[str, Any]], max_tokens: int, *, detail: str = "slots") -> str:
    """The "check first" form of a decision item (one experience, or the experiences of one decision group): the
    lookups, the alternatives with their conditions and outcome counts, and the call mechanics. Never a plan."""
    head = f"Check first ({_decision.CHECK_LINE}); look up: {_decision.lookups_text(members[0], show_key)}."
    body = ["- " + ln for ln in _decision.branch_lines(members, show_key)]
    body.append("- " + _decision.otherwise_text(members, show_key))
    text = ""
    for values in ([True, False] if detail != "abstract" else [False]) + [None]:
        lines = [head] + body
        if values is not None:
            mech = []
            for p in members:
                seen: set[str] = set()
                mech += [plan_step(s, p.get("slots") or {}, values=values, sources=False, seen=seen)
                         for s in p.get("pattern") or [] if s.get("role") == "write"]
            mech = list(dict.fromkeys(mech))[:6]
            if mech:
                lines.append("Call mechanics (how the calls are made, not which one to make): " + "; ".join(mech))
        text = "\n".join(lines)
        if approx_tokens(text) <= max_tokens:
            return text
    return cut(text, max_tokens)


def fix_text(pf: dict[str, Any]) -> str:
    fix = pf.get("fix") or {}
    if fix.get("kind") == "args_changed" or fix.get("key") == pf.get("key"):
        diff = []
        if fix.get("added"):
            diff.append("add " + ", ".join(_arg_name(x) for x in fix["added"][:4]))
        if fix.get("removed"):
            diff.append("drop " + ", ".join(_arg_name(x) for x in fix["removed"][:4]))
        if fix.get("changed"):
            diff.append("change " + ", ".join(_arg_name(x) for x in fix["changed"][:4]))
        if diff:
            return "retry it and " + "; ".join(diff)
        names = [_arg_name(pth) for pth, _ in _leaves(fix.get("args") or {})][:4]
        return "retry it with corrected " + (", ".join(names) if names else "arguments")
    return f"use {show_key(fix.get('key', ''))} instead"


def error_text(err: dict[str, Any]) -> str:
    code = " ".join(str(x) for x in (err.get("code"), err.get("class")) if x not in (None, ""))
    msg = " ".join(str(err.get("message") or "").split())[:70]
    return (code + (f" ({msg})" if msg else "")) if code else (msg or "an error")


def compile_pitfall(pf: dict[str, Any], max_tokens: int = 80) -> str:
    return cut(f"If {show_key(pf.get('key', ''))} fails with {error_text(pf.get('error') or {})}: {fix_text(pf)}.",
               max_tokens)


def clean(text: str) -> str:
    t = _HEDGE.sub(" ", " ".join(str(text or "").split()))
    return " ".join(t.split()).strip(" ,;")


def compile_rule(brief: str, modal: str = "", max_tokens: int = 60) -> str:
    t = clean(brief)
    if _MODAL.match(t):
        return cut(t, max_tokens)
    if modal in ("must", "never"):
        return cut(f"{modal.capitalize()}: {t}", max_tokens)
    return cut(f"Rule: {t}", max_tokens)


def compile_fact(brief: str, max_tokens: int = 60) -> str:
    return cut(clean(brief), max_tokens)


def _how(text: str) -> str:
    return " ".join(str(text).split(";")[0].replace("have:", "").split())[:70]


def _param(k: str, how: Any) -> str:
    """One parameter of a map operation: its name and, when the map knows it, where the value comes from. Observed
    body / query VALUES are never shown (they may be instance data); a constant path segment is route structure."""
    name = "{id}" if k.startswith("path.") else k.split(".", 1)[-1]
    parts = str(how).split(";")
    h = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    if h.startswith("constant "):
        return f"{name}={h[9:].replace(chr(39), '').replace(' | ', '|')[:40]}" if k.startswith("path.") else name
    if h.startswith("one of "):
        return f"{name} ({h[:60]})"
    if h.startswith(("given", "composed")) or not h:
        return name
    return f"{name}←{h.replace('(from ', '(via ')[:70]}"


def op_label(purpose: str, fallback: str) -> str:
    t = " ".join(str(purpose or "").split()).split(". ")[0].rstrip(".")
    if not t:
        return fallback
    if len(t) > 60:
        t = t[:60].rsplit(" ", 1)[0]
    return t[:1].lower() + t[1:]


def compile_op(card: dict[str, Any], label: str, max_tokens: int = 80) -> str:
    """One observed operation of the structural map: "To <label>: <op> (param←source; ...)"."""
    ps = [_param(k, how) for k, how in list((card.get("params") or {}).items()) if not k.startswith("doc.")]
    ps = sorted(dict.fromkeys(ps), key=lambda x: ("←" not in x and "=" not in x, x))  # sourced parameters first
    tail = f" ({'; '.join(ps[:6])})" if ps else ""
    av = card.get("availability") or []
    cond = f" [{str(av[0])[:70]}]" if av else ""
    return cut(f"To {label}: {show_key(card['op'])}{tail}{cond}", max_tokens)


def compile_route(route: dict[str, Any], label: str, max_tokens: int = 120) -> str:
    """A multi-step route of the structural map: "To <label>, in order: A -> B (B.p from A.field)"."""
    steps = route.get("steps") or []
    chain = " -> ".join(show_key(s["op"]) for s in steps)
    binds = []
    for s in steps:
        for k, how in list((s.get("params") or {}).items())[:4]:
            if "from" in str(how) and not str(how).startswith(("given", "constant")):
                binds.append(f"{show_key(s['op']).split('/')[-1]}.{'{id}' if k.startswith('path.') else k.split('.', 1)[-1]}"
                             f" {_how(how)}")
    text = f"To {label}, in order: {chain}" + (f" ({'; '.join(binds[:4])})" if binds else "")
    return cut(text, max_tokens)


def compile_trajectory(raw: dict[str, Any], max_tokens: int = 260) -> str:
    """Raw excerpt of an earlier full-score run (diagnostic arm: concrete calls and result heads, as recorded)."""
    lines = ["Trace of an earlier full-score run of a similar task:"]
    for tr in raw.get("transitions") or []:
        a = json.dumps(tr.get("args") or {}, sort_keys=True, ensure_ascii=False)[:160]
        o = " ".join(str(tr.get("observation") or "").split())[:80]
        lines.append(f"{int(tr.get('step', 0)) + 1}. {tr.get('action')} {a} -> {'ok' if tr.get('ok') else 'ERR'} {o}")
        if approx_tokens("\n".join(lines)) > max_tokens:
            break
    return cut("\n".join(lines), max_tokens)


def overlay_text(e: OverlayEntry) -> str:
    at = e.created_at + 1
    if e.kind == "service_not_connected":
        return (f"{e.subject['service']} is not connected in this workspace (seen at action {at}): stop calling "
                "it; use another source.")
    if e.kind == "requires_field":
        return f"{show_key(e.subject['op'])} needs field {e.subject['field']} (the error at action {at} named it)."
    if e.kind == "endpoint_missing":
        return f"{show_key(e.subject['op'])} does not exist here (action {at}); do not retry it."
    return e.text


# ================================================================================================ builders
def _stable(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _search_text(p: dict[str, Any]) -> str:
    enr = p.get("enrichment") or {}
    keys = [s["key"] for s in p.get("pattern") or []]
    return " ".join([str(p.get("goal") or ""), str(enr.get("goal") or ""), " ".join(p.get("services") or []) * 2,
                     " ".join(p.get("entities") or []) * 2, " ".join(k.replace("{id}", " ") for k in keys)]
                    + [c.get("claim", "") for c in enr.get("applies_when", [])])


def _payload_episodes(ps: Iterable[dict[str, Any]]) -> list[str]:
    """Episode ids of the sources (origin, support, contrast) of experience payloads."""
    return list(dict.fromkeys(str(s.get("episode")) for p in ps for s in p.get("sources") or [] if s.get("episode")))


def check_candidate(cid: str, members: list[tuple[Any, dict[str, Any]]], cfg: Any) -> Candidate:
    """The "check first" item of one decision-aware experience or of a decision group (``members``: (entry,
    payload), best supported first)."""
    ps = [p for _, p in members]
    services = tuple(dict.fromkeys(s for p in ps for s in p.get("services") or []))
    reads = [r["key"] for r in (ps[0].get("decision") or {}).get("reads") or []]
    support = sum(int(p.get("support") or 1) for p in ps)
    against = sum(1 for p in ps for r in p.get("decision_evidence") or []
                  if r.get("label") == "contrast_same_write")
    status = "confirmed" if any(e.status == "confirmed" for e, _ in members) else "hypothesis"
    return Candidate(
        id=cid, kind=K_PROCEDURE, source="experience", scope=norm_path(ps[0].get("scope") or ""),
        render=lambda mt, ps=ps: compile_check(ps, mt, detail=cfg.plan_detail),
        search_text=" ".join(_search_text(p) for p in ps),
        applies=[Pred("service_available", s) for s in services] + [Pred("no_write_yet")],
        status=status, support=support, against=against, confidence=laplace(support, against),
        services=services, ops=tuple(reads) + tuple(k for p in ps for k in (p.get("decision") or {}).get("writes") or []),
        expect={"type": "check", "keys": reads,
                "branches": [{"id": e.id, "keys": [s["key"] for s in p.get("pattern") or []
                                                   if s.get("role") == "write"]} for e, p in members]},
        meta={"payload": ps[0], "payloads": ps, "members": [e.id for e, _ in members], "decision_item": True,
              "source_episodes": _payload_episodes(ps),
              **({"utility_id": members[0][0].id} if len(members) == 1 else {})})


def experience_candidates(entry: Any, cfg: Any, annotate: Callable[[str], str] | None = None,
                          grouped: bool = False) -> list[Candidate]:
    """Candidates of one experience entry. A positive experience gives a plan (id = the entry's) unless its decision
    state forbids one (``decision_ambiguous`` / ``conditional_unknown``); a ``conditioned`` plan is gated by
    ``decision``. Unless ``grouped`` (the caller builds one item for the whole decision group) a conditioned,
    ambiguous or conditional-unknown experience also gives its "check first" item ``<id>#check``."""
    p = entry.payload
    scope = norm_path(p.get("scope") or "")
    services = tuple(p.get("services") or ())
    support = int(p.get("support") or 1)
    srcs = p.get("sources") or []
    out: list[Candidate] = []
    enr = p.get("enrichment") or {}
    state = _decision.state_of(p) if p.get("polarity") == "positive" else "n/a"
    if p.get("polarity") == "positive" and p.get("pattern") and state in ("conditioned",) + _decision.CHECK_FIRST \
            and not grouped:
        out.append(check_candidate(f"{entry.id}#check", [(entry, p)], cfg))
    if p.get("polarity") == "positive" and p.get("pattern") and _decision.plan_allowed(p):
        keys = tuple(s["key"] for s in p["pattern"])
        writes = tuple(s["key"] for s in p["pattern"] if s.get("role") == "write") or keys
        against = sum(1 for s in srcs if s.get("role") == "contrast" and float(s.get("score") or 0.0) < 1.0)
        text = _search_text(p)
        gate = [Pred("decision", entry.id, True, p)] if state == "conditioned" else []
        out.append(Candidate(
            id=entry.id, kind=K_PROCEDURE, source="experience", scope=scope,
            render=lambda mt, p=p: compile_plan(p, mt, detail=cfg.plan_detail, annotate=annotate),
            search_text=text,
            applies=[Pred("service_available", s) for s in services] + [Pred("open", writes)] + gate,
            status=entry.status, support=support, against=against, confidence=laplace(support, against),
            services=services, ops=keys, expect={"type": "plan", "keys": list(keys)},
            meta={"payload": p, "signature": str(p.get("signature", ""))[:16],
                  "source_episodes": _payload_episodes([p])}))
    for n, pf in enumerate(p.get("pitfalls") or []):
        fix = pf.get("fix")
        if not fix:
            continue
        err = pf.get("error") or {}
        cls = str(err.get("class") or err.get("code") or "")
        key = str(pf.get("key"))
        out.append(Candidate(
            id=entry.id if (p.get("polarity") == "negative" and n == 0) else f"{entry.id}#pf{n}",
            kind="pitfall", source="experience", scope=scope,
            render=lambda mt, pf=pf: compile_pitfall(pf, min(mt, 90)),
            search_text=" ".join([key.replace("{id}", " "), cls, str(err.get("message") or ""), " ".join(services)]),
            applies=[Pred("failing", key, gate=True, arg2=cls or None)],
            status=entry.status, support=support, against=0, confidence=laplace(support, 0),
            services=(service_of(key),) if service_of(key) else services[:1], ops=(str(fix.get("key") or key),),
            claim=(f"pitfall|{key}|{cls}", _stable(fix.get("kind"), fix.get("key"), fix.get("added"),
                                                   fix.get("removed"), fix.get("changed"))),
            expect={"type": "fix", "failed_key": key, "key": str(fix.get("key") or key),
                    "added": [_arg_name(x) for x in fix.get("added") or []]},
            meta={"source_episodes": _payload_episodes([p]), "pitfall": pf}))
    return out


def add_source_instructions(cands: Iterable[Candidate], instruction_of: dict[str, str], limit: int = 3,
                            skip: Iterable[str] = ()) -> int:
    """Task similarity for experiences. An experience's stored goal is structural (it holds no task wording), so
    the instructions of the full-score episodes it came from -- read from the raw episode records -- join its
    SEARCH text. They are used for matching only: never rendered, never logged. ``skip``: episodes whose
    instruction is never used -- the running episode and every episode of the SAME TASK REF as the running task
    (a re-run of a source task must not find its experience through its own earlier wording).
    -> number of candidates enriched."""
    skip = set(skip)
    instruction_of = {k: v for k, v in instruction_of.items() if k not in skip}
    n = 0
    for c in cands:
        p = c.meta.get("payload")
        if not isinstance(p, dict) or c.kind != K_PROCEDURE:
            continue
        texts = []
        for s in [x for q in (c.meta.get("payloads") or [p]) for x in q.get("sources") or []]:
            if s.get("role") in (None, "origin", "support") and float(s.get("score") or 0.0) >= 1.0:
                t = instruction_of.get(str(s.get("episode")))
                if t:
                    texts.append(" ".join(str(t).split())[:600])
            if len(texts) >= limit:
                break
        if texts:
            c.search_text = c.search_text + " " + " ".join(texts)
            n += 1
    return n


def overlay_fact_reason(e: Any, episodes: list[str]) -> str:
    """Why a fact promoted from a task-local overlay (``Controller.promote``) may not be served yet / at all:
    it needs observations in >= ``MIN_PROMOTION_EPISODES`` distinct episodes (one episode says what ONE workspace
    does), and a fact that another episode contradicted is workspace state, which is never served as general."""
    ctl = (e.meta or {}).get("control") or {}
    if not isinstance(ctl, dict) or ctl.get("origin") != "overlay":
        return ""
    if e.evidence_against or ctl.get("workspace_state"):
        return "workspace_state"
    return "" if len(episodes) >= MIN_PROMOTION_EPISODES else f"needs_{MIN_PROMOTION_EPISODES}_episodes"


def entry_candidate(e: Any, known_services: set[str], episode_of: Callable[[str], str] | None = None,
                    known_episodes: Any = None) -> Candidate:
    ctl = (e.meta or {}).get("control") or {}
    text = f"{e.brief} {e.scope.when} {' '.join(e.tags)}"
    toks = set(tokenize(f"{e.brief} {e.body[:600]}")) | {t.lower() for t in re.findall(r"[A-Za-z]+", e.brief)}
    services = tuple(ctl.get("services") or sorted(s for s in known_services if s.lower() in toks))
    ops = tuple(ctl.get("ops") or dict.fromkeys(_KEY_IN_TEXT.findall(f"{e.brief} {e.body[:600]}")))
    applies = [Pred("service_available", s) for s in services]
    for a in ctl.get("applies") or []:
        arg2 = a.get("arg2")
        if arg2 is None and ctl.get("origin") == "overlay" and ctl.get("overlay_kind") == "requires_field" \
                and a.get("pred") == "failing":
            arg2 = (ctl.get("expect") or {}).get("field")  # only when the error names THAT field
        applies.append(Pred(str(a.get("pred")), a.get("arg"), bool(a.get("gate", True)), arg2))
    applies += conditional_preds(e)
    ev_ids = list(e.derived_from or []) + list(e.evidence_for or [])
    eps = list(dict.fromkeys(episode_of(x) for x in ev_ids)) if episode_of is not None else []
    if known_episodes is not None:
        eps = [x for x in eps if x in known_episodes]
    kind = ENTRY_KIND.get(e.kind, "fact")
    has_src = 1 if e.derived_from else 0
    conf = float(e.confidence) if e.confidence is not None else laplace(e.n_for + has_src, e.n_against)
    if e.status == "confirmed":
        conf = max(conf, 0.7)
    claim = tuple(ctl["claim"][:2]) if isinstance(ctl.get("claim"), (list, tuple)) and len(ctl["claim"]) >= 2 else None
    brief, modal = str(ctl.get("text") or e.brief), str(ctl.get("modal") or "")
    render = (lambda mt: compile_rule(brief, modal, min(mt, 60))) if kind == "constraint" else \
        (lambda mt: compile_fact(brief, min(mt, 60)))
    return Candidate(id=e.id, kind=kind, source="knowledge", scope=e.scope.label(), render=render, search_text=text,
                     applies=applies, status=e.status, support=e.n_for + has_src, against=e.n_against,
                     confidence=conf, services=services, ops=ops,
                     claim=(str(claim[0]), str(claim[1])) if claim else None,
                     expect=dict(ctl.get("expect") or {}),
                     never=overlay_fact_reason(e, eps), meta={"source_episodes": eps})


def never_reason(e: Any, now_t: int | None, quarantined: set[str]) -> str:
    sw = (e.meta or {}).get("swm3")
    if isinstance(sw, dict) and sw.get("quarantine"):
        return "quarantined"  # swm2.consolidation: layer Q (the entry is kept, never served)
    if e.status == "retired":
        return "retired"
    if e.status == "contradicted":
        return "contradicted"
    if e.superseded_by:
        return "superseded"
    if e.valid_to_t is not None and now_t is not None and now_t > e.valid_to_t:
        return "expired"
    if e.id in quarantined or "quarantined" in (e.tags or []) or (e.meta or {}).get("quarantined"):
        return "quarantined"
    return ""


def repo_candidates(view: Any, scope: str, *, context: dict[str, Any] | None, now_t: int | None,
                    quarantined: set[str], cfg: Any, annotate: Callable[[str], str] | None = None,
                    keep_out_of_scope: int = 0) -> tuple[list[Candidate], list[Candidate], dict[str, int]]:
    """-> (candidates in scope -- including never-shown ones, marked --, out-of-scope candidates, skip counts)."""
    q = norm_path(scope)
    entries = list(view.entries(kinds=("rule", "fact", "mechanism", "procedure", "example")))
    known: set[str] = set()
    for e in entries:
        if is_experience(e):
            known.update(str(s) for s in e.payload.get("services") or [])
    conflicts: dict[str, set[str]] = {}
    for c in view.entries(kinds=("contradiction",)):
        ci = c.contradiction
        if ci is not None and ci.state == "open":
            for a in ci.entries:
                conflicts.setdefault(a, set()).update(x for x in ci.entries if x != a)
    inside: list[Candidate] = []
    outside: list[Candidate] = []
    skipped: Counter[str] = Counter()
    episode_of, known_eps = None, None
    try:  # evidence id -> episode (the repository's own mapping), for source episodes and the promotion rule
        from swm2.knowledge.hygiene import EpisodeIndex  # noqa: PLC0415
        _ix = EpisodeIndex(view)
        episode_of, known_eps = _ix.episode_of, set(_ix.by_key)
    except Exception:  # noqa: BLE001 -- no index: items carry no source episodes
        pass
    # decision groups: the servable in-scope experiences that looked at the same things before different writes
    groups: dict[str, list[Any]] = {}
    for e in sorted(entries, key=lambda x: x.id):
        if not is_experience(e) or e.payload.get("polarity") != "positive" or not e.payload.get("pattern"):
            continue
        g = str((e.payload.get("decision") or {}).get("group") or "")
        own = norm_path(e.payload.get("scope") or "")
        from swm2.knowledge.schema import Scope as _Scope  # noqa: PLC0415
        rel = scope_relation(_Scope(paths=[own]) if own else _Scope(), q) if q else "any"
        if g and rel not in (None, "excluded") and _decision.state_of(e.payload) in ("conditioned",) + \
                _decision.CHECK_FIRST and not never_reason(e, now_t, quarantined):
            groups.setdefault(g, []).append(e)
    groups = {g: sorted(es, key=lambda e: (-int(e.payload.get("support") or 1), e.id))
              for g, es in groups.items() if len(es) >= 2}
    grouped = {e.id for es in groups.values() for e in es}
    for g, es in sorted(groups.items()):
        inside.append(check_candidate(f"dg:{g}", [(e, e.payload) for e in es], cfg))
    for e in sorted(entries, key=lambda x: x.id):
        xp = is_experience(e)
        if e.kind == "example" and not xp:
            skipped["example_without_experience_payload"] += 1
            continue
        own = norm_path(e.payload.get("scope") or "") if xp else None
        if xp:
            from swm2.knowledge.schema import Scope  # noqa: PLC0415
            rel = scope_relation(Scope(paths=[own]) if own else Scope(), q) if q else "any"
        else:
            rel = scope_relation(e.scope, q) if q else "any"
        in_scope = rel not in (None, "excluded") and (xp or situation_match(e.scope, context))
        if not in_scope and len(outside) >= keep_out_of_scope:
            skipped["out_of_scope" if rel in (None, "excluded") else "situation"] += 1
            continue
        why = never_reason(e, now_t, quarantined)
        cands = experience_candidates(e, cfg, annotate, grouped=e.id in grouped) if xp else \
            [entry_candidate(e, known, episode_of, known_eps)]
        if xp:
            for c in cands:
                c.applies = c.applies + conditional_preds(e)
        if xp and not cands:
            skipped["experience_without_plan_or_fix"] += 1
        for c in cands:
            c.never = why or ("quarantined" if c.id in quarantined else "") or c.never
            c.conflicts = tuple(sorted(conflicts.get(e.id, ())))
            if in_scope:
                inside.append(c)
            elif not c.never:
                outside.append(c)
                skipped["out_of_scope"] += 1
    return inside, outside, dict(skipped)


def smap_candidates(smap: Any, cfg: Any, adapter: Any = None) -> list[Candidate]:
    from swm2.smap.model import confidence  # noqa: PLC0415
    from swm2.smap.query import MapQuery  # noqa: PLC0415
    mq = MapQuery(smap, adapter)
    out: list[Candidate] = []
    for op, o in sorted(smap["operations"].items()):
        ev = o["ev"]
        if ev["n_for"] <= 0 or o["app"] in ("_docs", "_tools"):
            continue
        res = smap["resources"].get(o["resource"]) or {}
        ent = str(res.get("entity") or "").split(":")[-1]
        verb = {"get": "read", "post": "create", "put": "update", "patch": "update", "delete": "delete"}.get(
            o["kind"], o["kind"])
        label = op_label(o["purpose"], f"{verb} {ent or o['label']}")

        def render(mt: int, op: str = op, label: str = label) -> str:
            if cfg.map_planning:
                r = mq.how_to_reach(op)
                if len(r.get("steps") or []) > 1:
                    return compile_route(r, label, min(mt, 140))
            return compile_op(mq.op_card(op), label, min(mt, 90))

        app = str(o["app"])
        out.append(Candidate(
            id=f"smap:{op}", kind="map_route", source="smap", scope="", render=render,
            search_text=" ".join([op.replace("{id}", " "), o["label"], o["purpose"], ent, ent]),
            applies=[Pred("service_available", app), Pred("not_done", op)],
            status="confirmed" if ev["n_for"] >= 2 else "hypothesis", support=int(ev["n_for"]),
            against=int(ev["n_against"]), confidence=float(confidence(o)), services=(app,), ops=(op,),
            expect={"type": "ops", "keys": [op]}))
        for err, f in sorted(o["failures"].items()):
            if not f.get("fixes"):
                continue
            fix, n = sorted(f["fixes"].items(), key=lambda kv: (-kv[1], kv[0]))[0]
            op2 = fix[9:].split(",")[0].strip() if fix.startswith("first do ") else op
            add = [x.strip() for x in fix.split(";")[0][4:].split(",")] if fix.startswith("add ") else []
            out.append(Candidate(
                id=f"smapfix:{op}:{_stable(err)[:8]}", kind="pitfall", source="smap", scope="",
                render=lambda mt, op=op, err=err, fix=fix: cut(
                    f"If {show_key(op)} fails with \"{' '.join(err.split())[:70]}\": {fix[:90]}.", min(mt, 90)),
                search_text=f"{op.replace('{id}', ' ')} {err}",
                applies=[Pred("failing", op, gate=True, arg2=None)],
                status="confirmed" if n >= 2 else "hypothesis", support=int(n), against=0,
                confidence=laplace(n, max(0, int(f.get("n", n)) - n)), services=(app,), ops=(op2,),
                claim=(f"pitfall|{op}|{err[:60]}", fix), expect={"type": "fix", "failed_key": op, "key": op2,
                                                                  "added": [a.split(".")[-1] for a in add]}))
    return out


def hint_candidate(h: SourceHint, scope: str) -> Candidate:
    top = max(o["n"] for o in h.order)
    services = tuple(dict.fromkeys(s for o in h.order for s in o.get("services", [])))
    return Candidate(id=h.id, kind="source_hint", source="sources", scope=scope, render=lambda mt: cut(h.text(), mt),
                     search_text=" ".join(o["kind"] + " " + o["route"] for o in h.order),
                     applies=[Pred("no_write_yet")] + [Pred("service_available", s) for s in services],
                     services=services, status="confirmed" if h.n_runs >= 2 else "hypothesis",
                     support=top, against=h.n_runs - top, confidence=laplace(top, h.n_runs - top),
                     expect={"type": "sources", "kinds": [o["kind"] for o in h.order]}, relevance_hint=h.similarity,
                     meta={"episodes": h.episodes, "basis": h.basis})


def trajectory_candidates(raws: Iterable[dict[str, Any]], instruction: str, scope: str, k: int = 3) -> list[Candidate]:
    q = Counter(tokenize(instruction))
    rows = []
    for raw in raws:
        if float((raw.get("feedback") or {}).get("score") or 0.0) < 1.0:
            continue
        own = norm_path(raw.get("scope") or "")
        qs = norm_path(scope)
        if qs and own and not (own == qs or own.startswith(qs + "/") or qs.startswith(own + "/")):
            continue
        d = Counter(tokenize(str(raw.get("instruction") or "")))
        dot = sum(q[t] * d[t] for t in q if t in d)
        sim = dot / (math.sqrt(sum(x * x for x in q.values())) * math.sqrt(sum(x * x for x in d.values()))) \
            if dot else 0.0
        rows.append((sim, str(raw.get("episode_id")), raw))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return [Candidate(id=f"traj:{ep}", kind="trajectory", source="raw", scope=norm_path(raw.get("scope") or ""),
                      render=lambda mt, raw=raw: compile_trajectory(raw, mt),
                      search_text=str(raw.get("instruction") or ""), status="confirmed", support=1, confidence=0.67,
                      ops=tuple(str(t.get("key") or t.get("action")) for t in raw.get("transitions") or []
                                if t.get("ok") and not t.get("read")),
                      expect={"type": "plan", "keys": [str(t.get("key") or t.get("action"))
                                                       for t in raw.get("transitions") or []
                                                       if t.get("ok") and not t.get("read")]},
                      relevance_hint=sim)
            for sim, ep, raw in rows[:k] if sim > 0]


def skill_candidates(tools: Iterable[Any]) -> list[Candidate]:
    out = []
    for ts in tools or []:
        name, desc = str(getattr(ts, "name", "")), " ".join(str(getattr(ts, "description", "")).split())
        if not name:
            continue
        out.append(Candidate(id=f"skill:{name}", kind="skill", source="skills", scope="",
                             render=lambda mt, name=name, desc=desc: cut(
                                 f"A verified skill covers this: call the tool {name} ({desc[:140]}).", min(mt, 70)),
                             search_text=f"{name.replace('_', ' ')} {desc}", status="confirmed", support=1,
                             confidence=0.75, expect={"type": "skill", "name": name},
                             applies=[Pred("tool_available", name)]))
    return out


def overlay_candidates(state: TaskState) -> list[Candidate]:
    out = []
    for e in state.overlay.entries.values():
        if e.kind == "entity_in_hand":
            continue
        observed = e.status == "observed"
        expect = {"service_not_connected": {"type": "avoid_service", "service": e.subject.get("service")},
                  "requires_field": {"type": "field", "key": e.subject.get("op"), "field": e.subject.get("field")},
                  "endpoint_missing": {"type": "avoid_op", "key": e.subject.get("op")}}.get(e.kind, {})
        out.append(Candidate(id=e.id, kind="fact", source="overlay", scope=state.scope,
                             render=lambda mt, e=e: cut(overlay_text(e), min(mt, 50)), search_text=e.text,
                             applies=[Pred("violated", e.id, gate=True)],
                             status="observed" if observed else "provisional", support=len(e.evidence),
                             confidence=0.95 if observed else 0.4, expect=expect,
                             services=(e.subject["service"],) if e.subject.get("service") and e.kind != "service_not_connected" else ()))
    return out


# ================================================================================================ lexical index
class LexIndex:
    """tf-idf cosine between a query and candidate texts (idf over the pool, so pool-wide words carry no weight)."""

    def __init__(self, cands: list[Candidate]) -> None:
        self.tf = {c.id: Counter(tokenize(c.search_text)) for c in cands}
        df: Counter[str] = Counter()
        for tf in self.tf.values():
            df.update(tf.keys())
        n = max(1, len(self.tf))
        self.idf = {t: math.log(1.0 + n / d) for t, d in df.items()}
        self.default_idf = math.log(1.0 + n)
        self.norm = {i: math.sqrt(sum((v * self.idf[t]) ** 2 for t, v in tf.items())) for i, tf in self.tf.items()}
        self._cache: dict[str, dict[str, float]] = {}

    def scores(self, query: str) -> dict[str, float]:
        if query in self._cache:
            return self._cache[query]
        q = Counter(tokenize(query))
        qw = {t: v * self.idf.get(t, self.default_idf) for t, v in q.items()}
        qn = math.sqrt(sum(x * x for x in qw.values()))
        out: dict[str, float] = {}
        if qn:
            for i, tf in self.tf.items():
                dot = sum(qw[t] * tf[t] * self.idf[t] for t in qw if t in tf)
                if dot and self.norm[i]:
                    out[i] = dot / (qn * self.norm[i])
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[query] = out
        return out


__all__ = ["Candidate", "FALSE", "check_candidate", "compile_check", "LexIndex", "add_source_instructions", "conditional_preds", "Pred", "STATUS_PRIOR", "TRUE", "UNKNOWN", "clean", "compile_fact",
           "compile_op", "compile_pitfall", "compile_plan", "compile_route", "compile_rule", "compile_trajectory",
           "cut", "entry_candidate", "evaluate", "experience_candidates", "hint_candidate", "laplace",
           "never_reason", "overlay_candidates", "overlay_fact_reason", "overlay_text", "repo_candidates", "scrub", "show_key",
           "skill_candidates", "smap_candidates", "trajectory_candidates"]
