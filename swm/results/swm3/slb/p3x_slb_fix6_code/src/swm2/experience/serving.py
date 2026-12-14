"""Serving API of the experience store (for a retrieval controller).

    hits = experiences_for(repo_or_view, instruction, scope, k)   # [ScoredExperience], best first
    text = render(hit.experience, max_tokens)                     # compact parameterized procedure

``experiences_for`` reads ``example`` entries with payload type ``swm3.experience/1`` from the knowledge repository
(status ``hypothesis`` or ``confirmed`` only; a contradicted or retired experience is not served; experiences whose
scope is disjoint from the query scope are not returned).

Relevance (``components["lexical"]``, in [0, 1]) = 0.5 structure + 0.5 keywords, both idf-weighted cosines over
the served experiences:
* *structure*: stems of the task text against what the experience is about by its structure -- goal, services (and
  the words a task uses for them), entity types, the operations of its writes, route words, argument names and
  constants, returned fields, the consulted sources (operation, kind of content, fields, query template);
* *keywords*: the masked keyword set of the task text (``extract.task_keys``: hashes of the stems of its lower-case
  content words -- names, identifiers, numbers, dates, quoted strings masked first) against the hashes the
  experience carries (``task_keys``) and those of the task texts of its source episodes held by the repository's
  ``episode`` entries. Hashes are compared, never rendered.
An experience whose relevance is below ``RELEVANCE_FLOOR`` is NOT returned, whatever its scope and support: a task
that nothing stored is about gets no procedure. Score in [0, 1] = 0.55 relevance + 0.25 scope closeness + 0.20
support (1 - 1/(1 + support)). Deterministic; ties break on id.

``render`` never emits a concrete identifier: it prints only what the payload's reusable part holds (action keys,
slots, constants). It always fits ``max_tokens`` (``approx_tokens``): detail is dropped in a fixed order (returns,
slot table, argument values, later steps) and the text is cut as a last resort.

Decisions (extraction version 3, ``decision.py``). A ``conditioned`` experience is rendered with its condition
("When <condition>:" before the steps). A ``decision_ambiguous`` or ``conditional_unknown`` experience is never
rendered as a procedure to follow: it is rendered as what to check before deciding (the lookups and their fields),
the alternatives seen, and the mechanics of the calls. Experiences of one decision group (same lookups, different
writes) that are both hits are returned as ONE hit that lists the alternatives (``experience["group_members"]``).

``ExperiencePlugin`` puts the top-k rendered experiences into the executor briefing (``SWMConfig
.experience_serving``, default off).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from collections import Counter
from typing import Any

from swm2.knowledge.retrieval import STOPWORDS, stem
from swm2.knowledge.schema import ACTIVE_STATUSES, approx_tokens, norm_path, scope_closeness, scope_relation
from swm2.runtime.loop import BasePlugin

from . import decision as _decision
from .extract import PAYLOAD_TYPE, is_slot, keyword_stems, op_phrase, route_tail, task_key, task_keys, words_of

SERVED_STATUSES = ("hypothesis", "confirmed")  # what experiences_for returns; dedup joins only these
STRUCTURE_WEIGHT = 0.5   # relevance = 0.5 structure + 0.5 keywords
# Below this relevance an experience is not returned. Calibrated on the two backfilled stores (26 positive
# experiences, 61 episodes that are a source of none; payloads as shipped, i.e. keywords from the episode entries):
# the lowest relevance of an experience for the full instruction of its own source task is 0.29 (median 0.50), the
# highest relevance of any experience for a task it has no source in is 0.24 (median 0.11). 0.15 keeps every
# own-task hit and leaves 7 of those 61 tasks with a hit (8 hits; before: 61 tasks, 183 hits). A query of the
# first sentence only falls below the floor for 3 of the 26.
RELEVANCE_FLOOR = 0.15
SECTION_TITLE = "=== Worked procedures from earlier runs (parameterized; <slots> are placeholders) ==="


@dataclasses.dataclass
class ScoredExperience:
    id: str
    score: float
    components: dict[str, float]
    experience: dict[str, Any]  # the payload (swm3.experience/1), plus "id" and "status"
    polarity: str
    support: int


def is_experience(entry: Any) -> bool:
    return entry is not None and entry.kind == "example" and entry.payload_type == PAYLOAD_TYPE \
        and isinstance(entry.payload, dict)


def _view(source: Any) -> Any:
    return getattr(source, "view", source)


def all_experiences(source: Any, statuses: tuple[str, ...] | None = ACTIVE_STATUSES) -> list[Any]:
    v = _view(source)
    return [e for e in (v.peek(i) for i in v.ids(kinds=("example",), statuses=statuses)) if is_experience(e)]


# what a task text calls a service / a kind of consulted source (matching vocabulary, never rendered)
_SERVICE_WORDS = {
    "gmail": "email mail inbox message thread draft reply label",
    "outlook": "email mail inbox message thread draft reply",
    "sheets": "sheet spreadsheet tab row column cell range",
    "airtable": "table base record row",
    "slack": "channel message post thread",
    "teams": "channel message post chat",
    "salesforce": "crm record lead opportunity account contact",
    "hubspot": "crm record deal contact company",
    "zoom": "meeting webinar registrant",
    "docusign": "envelope signature sign signer template",
    "linkedin": "connection invitation profile post",
    "googleapis": "drive calendar file document doc event",
    "calendly": "schedule booking invitee",
    "notion": "page document doc database",
    "jira": "issue ticket project",
    "zendesk": "ticket support request",
}
_KIND_WORDS = {"sheet values": "sheet spreadsheet tab row", "mail": "email mail inbox thread",
               "messages": "message channel thread", "document": "document doc file page note",
               "record text": "record crm"}
_MARKER = re.compile(r"<[a-z_0-9]+>|\{id\}")


def _words(text: Any) -> list[str]:
    return [stem(w) for w in words_of(_MARKER.sub(" ", str(text or ""))) if len(w) > 2 and w not in STOPWORDS]


def _strings(x: Any) -> Any:
    if isinstance(x, dict):
        for k, v in x.items():
            if not is_slot(k):
                yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, str):
        yield x


def _doc_tokens(p: dict[str, Any]) -> Counter[str]:
    """Weighted stems of what an experience is ABOUT, from its structure: goal (and enrichment), services and what
    a task calls them, entity types, operations (verb + object of the writes), route words, argument names and
    constants, what the calls return, and the consulted sources (operation, kind of content, fields, query)."""
    c: Counter[str] = Counter()

    def add(text: Any, w: float) -> None:
        for t in _words(text):
            c[t] += w
    enr = p.get("enrichment") or {}
    add(p.get("goal", ""), 2)
    add(enr.get("goal", ""), 2)
    for cl in enr.get("applies_when") or []:
        add(cl.get("claim", ""), 1)
    for sv in p.get("services") or []:
        add(sv, 2)
        add(_SERVICE_WORDS.get(str(sv).lower(), ""), 1)
    for en in p.get("entities") or []:
        add(en, 2)
    for st in p.get("pattern") or []:
        add(st.get("key", ""), 1)
        if st.get("role") in ("write", "works", "fails"):
            add(op_phrase(str(st.get("key", ""))), 1)
        for x in _strings(st.get("args")):
            add(x, 1)
        for r in st.get("returns") or []:
            add(r, 0.5)
    for cs in p.get("consulted") or []:
        add(cs.get("key", ""), 1)
        add(_KIND_WORDS.get(str(cs.get("content")), ""), 1)
        for f in cs.get("fields") or []:
            add(f, 1)
        add(cs.get("query", ""), 1)
    return c


_BRIEF = re.compile(r"^Episode [^:]*: (.*) -> success=", re.S)


def _task_keys(p: dict[str, Any], view: Any) -> frozenset[str]:
    """The masked keyword set of an experience: the hashes its payload carries (``task_keys``, extraction >= 3)
    plus those of the task texts of its source episodes as the repository's ``episode`` entries hold them (the
    first characters of the instruction; payloads of older versions carry no keys, supporting episodes never do).
    Only hashes leave this function."""
    out = set(x for x in p.get("task_keys") or [] if isinstance(x, str))
    for s in p.get("sources") or []:
        ev = str(s.get("episode") or "")
        e = view.peek("e-" + ev.split(":")[-1]) if ev else None
        if e is None or e.kind != "episode" or (e.payload or {}).get("evidence_id") != ev:
            continue
        m = _BRIEF.match(str(e.brief or ""))
        if m:
            out.update(task_keys(m.group(1)))
    return frozenset(out)


def _idf(docs: list[Any]) -> tuple[dict[str, float], float]:
    n = len(docs)
    df: Counter[str] = Counter(t for d in docs for t in d)
    return {t: math.log(1.0 + n / df[t]) for t in df}, math.log(1.0 + n / 0.5)


def relevance(source: Any, instruction: str, statuses: tuple[str, ...] = SERVED_STATUSES) -> dict[str, dict[str, float]]:
    """experience id -> {"lexical", "structure", "keywords"} for a task text (module docstring)."""
    v = _view(source)
    exps = all_experiences(source, statuses)
    docs = {e.id: _doc_tokens(e.payload) for e in exps}
    keys = {e.id: _task_keys(e.payload, v) for e in exps}
    idf, unseen = _idf(list(docs.values()))
    idf_k, unseen_k = _idf(list(keys.values()))
    q = Counter(_words(instruction or ""))
    qk = {task_key(t) for t in keyword_stems(instruction or "")}
    nq = math.sqrt(sum((min(n, 2) * idf.get(t, unseen)) ** 2 for t, n in q.items()))
    nqk = math.sqrt(sum(idf_k.get(t, unseen_k) ** 2 for t in qk))
    out = {}
    for e in exps:
        d, dk = docs[e.id], keys[e.id]
        nd = math.sqrt(sum((w * idf[t]) ** 2 for t, w in d.items()))
        st = sum(min(n, 2) * d[t] * idf[t] ** 2 for t, n in q.items() if t in d) / (nq * nd) if nq and nd else 0.0
        ndk = math.sqrt(sum(idf_k[t] ** 2 for t in dk))
        kw = sum(idf_k[t] ** 2 for t in qk & dk) / (nqk * ndk) if nqk and ndk else 0.0
        out[e.id] = {"lexical": round(STRUCTURE_WEIGHT * st + (1.0 - STRUCTURE_WEIGHT) * kw, 4),
                     "structure": round(st, 4), "keywords": round(kw, 4)}
    return out


def experiences_for(source: Any, instruction: str, scope: str = "", k: int = 3, *,
                    polarity: str | None = None, floor: float | None = None) -> list[ScoredExperience]:
    rel = relevance(source, instruction)
    floor = RELEVANCE_FLOOR if floor is None else float(floor)
    qs = norm_path(scope)
    out = []
    for e in all_experiences(source, SERVED_STATUSES):
        p = e.payload
        if polarity and p.get("polarity") != polarity:
            continue
        own = norm_path(p.get("scope") or "")
        if qs and own:
            from swm2.knowledge.schema import Scope  # noqa: PLC0415
            sc = Scope(paths=[own])
            if scope_relation(sc, qs) in (None, "excluded"):
                continue
            close = scope_closeness(sc, qs)
        else:
            close = 0.5
        r = rel[e.id]
        if r["lexical"] < floor:
            continue  # not about this task: scope and support alone never make a hit
        support = int(p.get("support") or 1)
        sup = 1.0 - 1.0 / (1.0 + support)
        comp = {**r, "scope": round(close, 4), "support": round(sup, 4)}
        score = round(0.55 * r["lexical"] + 0.25 * close + 0.20 * sup, 6)
        out.append(ScoredExperience(e.id, score, comp, {**p, "id": e.id, "status": e.status},
                                    str(p.get("polarity")), support))
    out.sort(key=lambda h: (-h.score, h.id))
    return _merge_groups(out)[: max(0, int(k))]


def _merge_groups(hits: list[ScoredExperience]) -> list[ScoredExperience]:
    """Hits of one decision group become one hit (the best-scoring member) that carries all of them."""
    first: dict[str, ScoredExperience] = {}
    out = []
    for h in hits:
        g = str((h.experience.get("decision") or {}).get("group") or "")
        if not g or h.polarity != "positive":
            out.append(h)
        elif g in first:
            first[g].experience.setdefault("group_members", [first[g].experience]).append(h.experience)
        else:
            first[g] = h
            out.append(h)
    return out


# ================================================================================================ rendering
def _args(a: Any, values: bool = True) -> str:
    if not a:
        return ""
    if not values:
        return "{" + ", ".join(sorted(a)) + "}" if isinstance(a, dict) else ""
    return json.dumps(a, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))


def _slot_line(name: str, d: dict[str, Any]) -> str:
    src = d.get("from")
    if isinstance(src, dict):
        where = f"from step {src['step'] + 1}" + (f" ({src['field']})" if src.get("field") else "")
    elif src == "instruction":
        where = "given in the task"
    elif src == "earlier":
        where = "from an earlier lookup"
    elif src == "documentation":
        where = "from the API documentation"
    elif src == "composed":
        where = "composed"
    else:
        where = "composed by you"
    if isinstance(src, dict) and src.get("part"):
        where += ", part of that value"
    if d.get("encoding"):
        where += f" ({d['encoding']}-encoded)"
    ment = (f"{' from' if src == 'composed' else ', contains'} {', '.join('<' + m + '>' for m in d['mentions'])}"
            if d.get("mentions") else "")
    return f"<{name}>: {d.get('type')} {where}{ment}"


def _consulted_line(n: int, c: dict[str, Any]) -> str:
    rep = f" (x{c['repeat']})" if int(c.get("repeat") or 1) > 1 else ""
    args = "{" + ", ".join(c.get("args") or []) + "}" if c.get("args") else ""
    q = f" query: {c['query']}" if c.get("query") else ""
    fields = f" in {', '.join(c['fields'])}" if c.get("fields") else ""
    return f"{n}. {c.get('key')}{rep} {args}{q} -> {c.get('content', 'text')}{fields}".replace("  ", " ")


def _pitfall_line(pf: dict[str, Any]) -> str:
    err = pf.get("error") or {}
    code = " ".join(str(x) for x in (err.get("code"), err.get("class")) if x not in (None, ""))
    line = f"{pf['key']} failed ({code or 'error'}: {str(err.get('message', ''))[:90]})"
    fix = pf.get("fix")
    if fix:
        how = "same call with changed arguments" if fix["kind"] == "args_changed" else f"use {fix['key']}"
        diff = []
        if fix.get("added"):
            diff.append("add " + ", ".join(fix["added"][:4]))
        if fix.get("removed"):
            diff.append("drop " + ", ".join(fix["removed"][:4]))
        if fix.get("changed"):
            diff.append("change " + ", ".join(fix["changed"][:4]))
        line += f"; fix that worked: {how}" + (f" ({'; '.join(diff)})" if diff else "")
    else:
        line += "; no fix was found in that run"
    return line


def _compose(p: dict[str, Any], *, returns: bool, slots: bool, values: bool, max_steps: int, pitfalls: int,
             consulted: int = 0) -> str:
    enr = p.get("enrichment") or {}
    neg = p.get("polarity") == "negative"
    lines = [("Pitfall seen while: " if neg else "Goal: ") + str(enr.get("goal") or p.get("goal") or "")]
    if p.get("services"):
        lines.append("Services: " + ", ".join(p["services"]))
    for c in (enr.get("applies_when") or [])[:3]:
        lines.append("Applies when: " + c["claim"])
    pat = p.get("pattern") or []
    state = "n/a" if neg else _decision.state_of(p)
    members = [m for m in p.get("group_members") or [] if m.get("polarity") == "positive"]
    check_first = state in _decision.CHECK_FIRST or len(members) > 1
    if check_first:
        lines.append(f"What to check before deciding ({_decision.CHECK_LINE}):")
        look = _decision.lookups_text(p)
        if look:
            lines.append("Look up: " + look)
        lines += ["- " + ln for ln in _decision.branch_lines(members or [p])]
        lines.append("- " + _decision.otherwise_text(members or [p]))
    elif state == "conditioned":
        lines.append(f"When {_decision.cond_text(p['applies_when'])} "
                     f"(look up first: {_decision.lookups_text(p)}; {_decision.tally(p)}):")
        if p.get("not_when"):
            lines.append(f"Not when {_decision.cond_text(p['not_when'], neg=True)}.")
    cons = (p.get("consulted") or [])[:consulted]
    if cons:
        lines.append("Consulted before the first write (read these sources first):")
        lines += [_consulted_line(n + 1, c) for n, c in enumerate(cons)]
        more_c = len(p.get("consulted") or []) - len(cons) + int(p.get("consulted_truncated") or 0)
        if more_c > 0:
            lines.append(f"(+{more_c} more consulted sources)")
    lines.append("What failed and what worked:" if neg else
                 ("How the calls were made (mechanics only, not a procedure to follow). Steps:" if check_first
                  else "Steps:"))
    for n, s in enumerate(pat[:max_steps]):
        rep = f" (x{s['repeat']}, once per item)" if s.get("repeat", 1) > 1 else ""
        role = {"fails": "FAILS ", "works": "WORKS "}.get(s.get("role"), "")
        line = f"{n + 1}. {role}{s['key']}{rep}"
        a = _args(s.get("args"), values)
        if a:
            line += f" {a}"
        if s.get("yields"):
            line += " -> gives " + ", ".join(f"<{y}>" for y in s["yields"][:6])
        elif returns and s.get("returns"):
            line += " -> returns " + ", ".join(s["returns"][:5])
        lines.append(line)
    more = len(pat) - max_steps + int(p.get("pattern_truncated") or 0)
    if more > 0:
        lines.append(f"(+{more} more steps)")
    if slots and p.get("slots"):
        lines.append("Slots: " + "; ".join(_slot_line(n, d) for n, d in p["slots"].items()))
    for pf in (p.get("pitfalls") or [])[:pitfalls]:
        lines.append("Known pitfall: " + _pitfall_line(pf))
    for c in (enr.get("exceptions") or [])[:2]:
        lines.append("Exception: " + c["claim"])
    if not neg:
        ex = p.get("exploration") or {}
        lines.append(f"Seen in {int(p.get('support') or 1)} full-score run(s); the run it came from also made "
                     f"{int(ex.get('steps') or 0)} exploratory calls that the writes did not need.")
    else:
        lines.append(f"Seen in {int(p.get('support') or 1)} run(s).")
    return "\n".join(lines)


def render(exp: Any, max_tokens: int = 400) -> str:
    """Compact parameterized procedure of an experience payload (or a ``ScoredExperience`` / entry)."""
    p = exp.experience if isinstance(exp, ScoredExperience) else (exp.payload if hasattr(exp, "payload") else exp)
    n = len(p.get("pattern") or [])
    tiers = [dict(returns=True, slots=True, values=True, max_steps=n, pitfalls=2, consulted=12),
             dict(returns=False, slots=True, values=True, max_steps=n, pitfalls=1, consulted=6),
             dict(returns=False, slots=False, values=True, max_steps=n, pitfalls=1, consulted=4),
             dict(returns=False, slots=False, values=False, max_steps=n, pitfalls=1),
             dict(returns=False, slots=False, values=False, max_steps=min(n, 8), pitfalls=1),
             dict(returns=False, slots=False, values=False, max_steps=min(n, 3), pitfalls=0)]
    text = ""
    for t in tiers:
        text = _compose(p, **t)
        if approx_tokens(text) <= max_tokens:
            return text
    return text[: max(0, max_tokens * 4)]


def brief_of(p: dict[str, Any]) -> str:
    """The one-line catalog brief: structure only (services and route tails), never a concrete value."""
    from swm2.knowledge.hygiene import identifier_tokens  # noqa: PLC0415
    pat = p.get("pattern") or []
    sv = ", ".join(p.get("services") or []) or p.get("env") or "env"
    if p.get("polarity") == "negative":
        pf = (p.get("pitfalls") or [{}])[0]
        err = pf.get("error") or {}
        code = " ".join(str(x) for x in (err.get("code"), err.get("class")) if x not in (None, ""))
        fix = pf.get("fix")
        tail = (f"worked after {'changing the arguments' if fix['kind'] == 'args_changed' else 'switching to ' + route_tail(fix['key'])}"
                if fix else "no fix seen")
        b = f"Pitfall ({sv}): {route_tail(pf.get('key', ''))} fails{' with ' + code if code else ''}; {tail}"
    else:
        steps = [s for s in pat if s.get("role") == "write"] or pat
        tails = list(dict.fromkeys(route_tail(s["key"]) for s in steps))
        shown, b = [], ""
        for t in tails:
            cand = f"Worked run ({sv}): " + "; ".join(shown + [t])
            if len(cand) > 250:
                break
            shown.append(t)
        rest = len(tails) - len(shown)
        b = f"Worked run ({sv}): " + "; ".join(shown) + (f"; +{rest} more" if rest else "")
        b += f" [{len(pat)} needed steps]"
    b = " ".join(b.split())[:300].strip()
    for tok, _ in identifier_tokens(b):
        b = b.replace(tok, "?")
    return b


def body_of(p: dict[str, Any]) -> str:
    src = "; ".join(f"{s['episode']} (score {s.get('score')}, {s.get('role', 'origin')})"
                    for s in list(p.get("sources", [])) + list(p.get("contrast") or []))
    return render(p, 1200) + f"\n\nSources: {src}\nSignature: {p.get('signature', '')[:16]}"


# ================================================================================================ runtime plugin
class ExperiencePlugin(BasePlugin):
    """Executor briefing section with the top-k experiences for the task (off unless ``experience_serving``)."""

    name = "experience"

    def __init__(self, repo: Any, scope: str, *, k: int = 2, budget_tokens: int = 400,
                 trace: dict[str, Any] | None = None) -> None:
        self.repo = repo
        self.scope = scope
        self.k = k
        self.budget = budget_tokens
        self.trace = trace if trace is not None else {}

    def brief(self, task: Any) -> str:
        hits = experiences_for(self.repo, str(getattr(task, "instruction", "")), self.scope, self.k)
        parts, used, served = [], approx_tokens(SECTION_TITLE + "\n"), []
        for h in hits:
            room = self.budget - used
            if room < 40:
                break
            text = render(h, room - 2)
            parts.append(text)
            used += approx_tokens(text + "\n\n")
            served.append({"id": h.id, "score": h.score, "polarity": h.polarity, "support": h.support})
        self.trace["served"] = served
        self.trace["tokens"] = used if parts else 0
        return SECTION_TITLE + "\n" + "\n\n".join(parts) if parts else ""
