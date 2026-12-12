"""Serving API of the experience store (for a retrieval controller).

    hits = experiences_for(repo_or_view, instruction, scope, k)   # [ScoredExperience], best first
    text = render(hit.experience, max_tokens)                     # compact parameterized procedure

``experiences_for`` reads ``example`` entries with payload type ``swm3.experience/1`` from the knowledge repository
(status ``hypothesis`` or ``confirmed`` only; a contradicted or retired experience is not served). Score in [0, 1] = 0.55 lexical (cosine of stemmed instruction tokens against the goal, the
enrichment, services, entities and route words) + 0.25 scope closeness + 0.20 support (1 - 1/(1 + support));
experiences whose scope is disjoint from the query scope are not returned. Deterministic; ties break on id.

``render`` never emits a concrete identifier: it prints only what the payload's reusable part holds (action keys,
slots, constants). It always fits ``max_tokens`` (``approx_tokens``): detail is dropped in a fixed order (returns,
slot table, argument values, later steps) and the text is cut as a last resort.

``ExperiencePlugin`` puts the top-k rendered experiences into the executor briefing (``SWMConfig
.experience_serving``, default off).
"""
from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter
from typing import Any

from swm2.knowledge.retrieval import tokenize
from swm2.knowledge.schema import ACTIVE_STATUSES, approx_tokens, norm_path, scope_closeness, scope_relation
from swm2.runtime.loop import BasePlugin

from .extract import PAYLOAD_TYPE, route_tail

SERVED_STATUSES = ("hypothesis", "confirmed")  # what experiences_for returns; dedup joins only these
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


def _doc_tokens(p: dict[str, Any]) -> Counter[str]:
    enr = p.get("enrichment") or {}
    parts = [p.get("goal", ""), enr.get("goal", ""), " ".join(p.get("services", [])) * 2,
             " ".join(p.get("entities", [])) * 2, " ".join(s["key"].replace("{id}", " ") for s in p.get("pattern", []))]
    parts += [c.get("claim", "") for c in enr.get("applies_when", [])]
    return Counter(tokenize(" ".join(parts)))


def experiences_for(source: Any, instruction: str, scope: str = "", k: int = 3, *,
                    polarity: str | None = None) -> list[ScoredExperience]:
    q = Counter(tokenize(instruction or ""))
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
        d = _doc_tokens(p)
        dot = sum(q[t] * d[t] for t in q)
        lex = dot / (math.sqrt(sum(x * x for x in q.values())) * math.sqrt(sum(x * x for x in d.values()))) \
            if q and d else 0.0
        support = int(p.get("support") or 1)
        sup = 1.0 - 1.0 / (1.0 + support)
        comp = {"lexical": round(lex, 4), "scope": round(close, 4), "support": round(sup, 4)}
        score = round(0.55 * lex + 0.25 * close + 0.20 * sup, 6)
        out.append(ScoredExperience(e.id, score, comp, {**p, "id": e.id, "status": e.status},
                                    str(p.get("polarity")), support))
    out.sort(key=lambda h: (-h.score, h.id))
    return out[: max(0, int(k))]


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
    cons = (p.get("consulted") or [])[:consulted]
    if cons:
        lines.append("Consulted before the first write (read these sources first):")
        lines += [_consulted_line(n + 1, c) for n, c in enumerate(cons)]
        more_c = len(p.get("consulted") or []) - len(cons) + int(p.get("consulted_truncated") or 0)
        if more_c > 0:
            lines.append(f"(+{more_c} more consulted sources)")
    lines.append("What failed and what worked:" if neg else "Steps:")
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
