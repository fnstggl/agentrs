"""Serving the repository to an acting agent: a bounded PUSH package and the PULL tool ``wm(name, args)``.

Adapted from hermit (Apache-2.0, https://github.com/Infini-AI-Lab/hermit @ 95164814, see ../NOTICE):
  * the five-part package order (framing, briefing, open questions, catalog, how to reach the model) is
    ``hermit/adapter/templates/mwm/mwm_core/wm_iface.py:391-412`` (``package``);
  * the catalog of ``[id] brief`` lines and its overflow line "(+N ... still readable by id, findable via
    search)" are ``mwm_core/wm_tools.py:233-260`` (``catalog``);
  * the framing text is adapted from ``mwm_core/host_framing.py:17-26`` (``TEXT``);
  * the briefing seam is ``mwm_core/brief.py:12-21`` (``CAP``/``MARK``/``served``);
  * ``TOOL_SPEC`` follows ``mwm_core/wm_iface.py:42-60``; the per-episode cap of 100 calls is
    ``wm_iface.py:35-37``; ``parse_tool_call`` ports ``wm_iface.py:584``;
  * the staleness marker uses ``mwm_core/staleness.py:19`` (OLD_TICKS_FRAC = 0.4).
Redesigned: hermit's catalog lists the newest edits first up to 100 entries for the whole repository; here
the catalog is selected by relevance to the task and scope under an explicit token budget, so the package
stays bounded however large the repository grows (H criterion).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable, Mapping, Sequence

from .docket import docket as _docket
from .schema import CATALOG_KINDS, KINDS, approx_tokens, norm_path
from .view import Hit, KnowledgeView

# hermit mwm_core/host_framing.py:17-26, adapted (the venue is "a job", the source is a repository)
FRAMING = (
    "You are doing a job you will encounter repeatedly. Earlier episodes are not in your context; instead you "
    "receive a briefing and a catalog drawn from a knowledge repository curated from them: what they settled "
    "and what they left open. It adds to what you can observe; it does not replace looking at the case in front "
    "of you. Confirm a claim before you act on it, read an entry's scope (including where it does NOT apply), "
    "and if an observation contradicts the repository, trust the observation."
)
TITLES = {
    "brief": "=== Briefing ===",
    "open": "=== Open questions ===",
    "catalog": "=== Knowledge catalog ([id] brief) ===",
    "reach": "=== Reaching the knowledge repository ===",
}
CALLS_PER_EPISODE = 100  # hermit wm_iface.py:35
CAP_NOTICE = f"wm call limit reached for this episode ({CALLS_PER_EPISODE}); act on the environment."
BRIEF_SEAM = "\n[briefing cut to fit the budget -- wm recall/read for more]"  # cf. hermit brief.py MARK
OLD_TICKS_FRAC = 0.4  # hermit staleness.py:19
AGENT_KINDS = tuple(k for k in KINDS if k != "episode")

REACH = """One tool, wm(name, args). It reads the knowledge repository only, never the environment.
  search  {"query": str, "scope"?: str, "kinds"?: [str], "k"?: int} -> ranked "[id] brief" lines
  read    {"id": str} -> the full entry: scope (incl. where it does NOT apply), evidence, validity, body
  recall  {"scope"?: str, "kinds"?: [str], "k"?: int} -> what applies at a scope, most specific first
  docket  {"scope"?: str} -> open questions and the case that would settle each
  history {"id": str} -> what an entry replaced, its drift events, what replaced it
  example {"address": str} -> worked examples and evidence behind a record address
  list    {} -> this text plus the repository's size and scopes
Scopes are paths domain/job/entity; yours: {scope}. At most {cap} calls per episode."""

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "wm",
        "description": (
            "The knowledge repository -- knowledge maintained between episodes from earlier graded episodes. "
            "name: one of search, read, recall, docket, history, example, list; args: an object per that name "
            "(see 'Reaching the knowledge repository'). wm reaches the repository only, never the environment."),
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "args": {"type": "object"}},
            "required": ["name"],
        },
    },
}


@dataclasses.dataclass
class Package:
    text: str
    tokens: int
    budget: int
    sections: dict[str, str]
    catalog_ids: list[str]
    question_ids: list[str]
    briefing_scopes: list[str]
    omitted: dict[str, int]


def _marker(h: Hit, now_t: int | None) -> str:
    m = ""
    if h.status == "hypothesis":
        m = " (unconfirmed)"
    elif h.status == "contradicted":
        m = " (contested)"
    if now_t and h.last_confirmed_t is not None:
        age = now_t - h.last_confirmed_t
        if age > OLD_TICKS_FRAC * max(now_t, 1):
            m += f" (unverified for {age} ticks)"
    return m


def _fit_lines(lines: Sequence[str], budget: int, count: Callable[[str], int]) -> tuple[list[str], int]:
    out: list[str] = []
    used = 0
    for ln in lines:
        c = count(ln + "\n")
        if used + c > budget:
            break
        out.append(ln)
        used += c
    return out, used


def build_package(view: KnowledgeView, *, task: str = "", scope: str = "", context: Mapping[str, Any] | None = None,
                  budget_tokens: int = 1500, catalog_max: int = 60, kinds: Sequence[str] = CATALOG_KINDS,
                  open_max: int = 12, now_t: int | None = None, include_framing: bool = True,
                  include_reach: bool = True, mark_status: bool = True,
                  token_counter: Callable[[str], int] = approx_tokens,
                  shares: tuple[float, float] = (0.45, 0.15)) -> Package:
    """The push package for one episode, never larger than ``budget_tokens`` (as counted by
    ``token_counter``). Catalog lines are selected by relevance to ``task`` within ``scope``; whatever does
    not fit stays reachable through ``wm search/recall/read``."""
    q = norm_path(scope)
    count = token_counter
    reach = REACH.replace("{scope}", q or "(none given)").replace("{cap}", str(CALLS_PER_EPISODE))
    fixed_parts = []
    if include_framing:
        fixed_parts.append(FRAMING)
    if include_reach:
        fixed_parts.append(TITLES["reach"] + "\n" + reach)
    fixed = sum(count(p + "\n\n") for p in fixed_parts)
    if fixed > budget_tokens * 0.6:  # tiny budgets: keep only the essentials
        fixed_parts = [TITLES["reach"] + "\n" + 'wm(name, args): search/read/recall/docket/history/example/list.'] \
            if include_reach else []
        fixed = sum(count(p + "\n\n") for p in fixed_parts)
    head_cost = sum(count(TITLES[k] + "\n\n") for k in ("brief", "open", "catalog"))
    room = max(0, budget_tokens - fixed - head_cost)
    omitted: dict[str, int] = {}

    # --- briefing: curated texts along the scope chain, most specific first under its share
    b_share = int(room * shares[0])
    chain = [p for p in _chain(q) if view.briefing(p)]
    picked: list[str] = []
    b_used = 0
    for p in reversed(chain):  # specific -> general
        txt = view.briefing(p).strip()
        label = f"[{p or 'global'}] "
        c = count(label + txt + "\n\n")
        if b_used + c <= b_share:
            picked.append(p)
            b_used += c
        elif not picked:  # the most specific one alone is too big: cut it with a visible seam
            keep = max(0, (b_share - count(label + BRIEF_SEAM)) * 4)
            if keep > 40:
                picked.append(p)
                b_used = b_share
        else:
            omitted["briefings"] = omitted.get("briefings", 0) + 1
    picked = [p for p in chain if p in picked]  # render general -> specific
    brief_parts = []
    for p in picked:
        txt = view.briefing(p).strip()
        label = f"[{p or 'global'}] "
        if count(label + txt) > b_share:
            txt = txt[: max(0, (b_share - count(label + BRIEF_SEAM)) * 4)] + BRIEF_SEAM
        brief_parts.append(label + txt)
    brief_text = "\n\n".join(brief_parts)
    b_used = count(brief_text + "\n") if brief_text else 0

    # --- open questions
    o_share = int(room * shares[1])
    items = _docket(view, scope=q, context=context, include_open_lines=True)
    o_lines_all = [it.line() for it in items[:open_max]]
    o_lines, o_used = _fit_lines(o_lines_all, o_share, count)
    if len(items) > len(o_lines):
        omitted["open_questions"] = len(items) - len(o_lines)
    qids = [it.id for it in items[: len(o_lines)]]

    # --- catalog: relevance to the task within the scope, then the rest of the scope
    c_room = max(0, room - b_used - o_used)
    hits: list[Hit] = []
    seen: set[str] = set()
    if task.strip():
        for h in view.search(task, scope=q, kinds=kinds, k=catalog_max, context=context):
            hits.append(h)
            seen.add(h.id)
    if len(hits) < catalog_max:
        for h in view.recall(q, kinds=kinds, k=catalog_max * 4, context=context):
            if h.id not in seen:
                hits.append(h)
                seen.add(h.id)
            if len(hits) >= catalog_max:
                break
    total_in_scope = len(view.recall(q, kinds=kinds, k=10 ** 9, context=context)) if q else \
        len(view.ids(kinds=kinds, statuses=("hypothesis", "confirmed", "contradicted")))
    lines = [f"[{h.id}] {h.brief}" + (_marker(h, now_t) if mark_status else "") for h in hits]
    overflow_reserve = count("(+99999 more entries in this scope -- still readable by id, findable via wm search)\n")
    c_lines, c_used = _fit_lines(lines, max(0, c_room - overflow_reserve), count)
    cat_ids = [h.id for h in hits[: len(c_lines)]]

    sections = {
        "framing": FRAMING if include_framing and any(p == FRAMING for p in fixed_parts) else "",
        "brief": brief_text,
        "open": "\n".join(o_lines),
        "catalog": "",
        "reach": next((p for p in fixed_parts if p.startswith(TITLES["reach"])), ""),
    }

    def render() -> str:
        more = max(0, total_in_scope - len(c_lines))
        cat = list(c_lines)
        if more:
            cat.append(f"(+{more} more entries in this scope -- still readable by id, findable via wm search)")
        sections["catalog"] = "\n".join(cat)
        parts = []
        if sections["framing"]:
            parts.append(sections["framing"])
        parts.append(TITLES["brief"] + "\n" + (sections["brief"] or "(no curated briefing for this scope)"))
        parts.append(TITLES["open"] + "\n" + (sections["open"] or "(none)"))
        parts.append(TITLES["catalog"] + "\n" + (sections["catalog"] or "(empty)"))
        if sections["reach"]:
            parts.append(sections["reach"])
        return "\n\n".join(parts)

    text = render()
    # hard guarantee: drop catalog lines (then open lines, the briefing, framing, reach) until the budget holds
    while count(text) > budget_tokens:
        ol = sections["open"].split("\n") if sections["open"] else []
        if c_lines:
            c_lines.pop()
            cat_ids = cat_ids[: len(c_lines)]
        elif ol:
            ol.pop()
            qids = qids[: len(ol)]
            sections["open"] = "\n".join(ol)
        elif sections["brief"]:
            sections["brief"] = ""
            picked = []
        elif sections["framing"]:
            sections["framing"] = ""
        elif sections["reach"]:
            sections["reach"] = ""
        else:
            break
        text = render()
    more = max(0, total_in_scope - len(c_lines))
    if more:
        omitted["catalog"] = more
    return Package(text=text, tokens=count(text), budget=budget_tokens, sections=sections, catalog_ids=cat_ids,
                   question_ids=qids, briefing_scopes=picked, omitted=omitted)


def learner_index(view: KnowledgeView, *, now_t: int | None = None, scope: str = "",
                  kinds: Sequence[str] = CATALOG_KINDS + ("question",), cap: int = 100,
                  statuses: Sequence[str] = ("hypothesis", "confirmed", "contradicted")) -> str:
    """The learner's view of the repository (port of hermit ``wm_tools.index``, wm_tools.py:200-230): one line per
    entry, ``[id] t=<last_confirmed_t> (unverified for N ticks) status · brief``, entries in ``scope`` only, the
    longest-unconfirmed first, so a learner prompt can decide what to open without reading files."""
    q = norm_path(scope)
    ids = [h.id for h in view.recall(q, kinds=kinds, k=10 ** 9, statuses=statuses)] if q else \
        view.ids(kinds=kinds, statuses=statuses)
    ents = [view.peek(i) for i in ids]
    ents.sort(key=lambda e: (e.last_confirmed_t if e.last_confirmed_t is not None else -1, e.id))
    lines = []
    for e in ents[:cap]:
        stamp = e.last_confirmed_t
        old = ""
        if now_t and stamp is not None and now_t - stamp > OLD_TICKS_FRAC * max(now_t, 1):
            old = f" (unverified for {now_t - stamp} ticks)"
        lines.append(f"[{e.id}] t={stamp if stamp is not None else '?'}{old} {e.status} · {e.brief}")
    if len(ents) > cap:
        lines.append(f"(+{len(ents) - cap} more entries -- readable by id, findable via search)")
    return "\n".join(lines)


def _chain(scope: str) -> list[str]:
    from .schema import ancestors
    return ancestors(norm_path(scope))


# ================================================================================================ pull tool
class WMSession:
    """The pull channel for one episode: ``call(name, args) -> str``. Every failure is a legible string (to the
    agent this is a tool result). ``source`` is a KnowledgeView or anything with a ``.view`` (a Repository)."""

    def __init__(self, source: Any, *, scope: str = "", context: Mapping[str, Any] | None = None,
                 max_calls: int = CALLS_PER_EPISODE, kinds: Sequence[str] = AGENT_KINDS, k_default: int = 10):
        self.source = source
        self.scope = norm_path(scope)
        self.context = dict(context or {})
        self.max_calls = max_calls
        self.kinds = tuple(kinds)
        self.k_default = k_default
        self.calls = 0
        self.log: list[dict[str, Any]] = []

    @property
    def view(self) -> KnowledgeView:
        return self.source.view if hasattr(self.source, "view") else self.source

    def tool_result(self, arguments: Any) -> str:
        name, args = parse_tool_call(arguments)
        return self.call(name, args)

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> str:
        name = (name or "").strip().lower()
        args = dict(args) if isinstance(args, Mapping) else {}
        if self.calls >= self.max_calls:
            return CAP_NOTICE
        self.calls += 1
        self.log.append({"name": name, "args": args})
        try:
            if name == "search":
                return self._search(args)
            if name in ("read", "memory"):
                eid = str(args.get("id", "")).strip()
                if "/" in eid or "\\" in eid or eid.startswith("."):
                    return "invalid entry id"
                return self.view.read(eid)
            if name == "recall":
                hits = self.view.recall(str(args.get("scope", self.scope)), kinds=self._kinds(args),
                                        k=self._k(args, 30), context=self.context)
                return _hit_lines(hits) or "nothing recorded for that scope"
            if name == "docket":
                items = _docket(self.view, scope=str(args.get("scope", self.scope)), context=self.context)
                return "\n".join(it.line(full=True) for it in items[: self._k(args, 12)]) or "no open questions"
            if name == "history":
                h = self.view.history(str(args.get("id", "")).strip())
                return "\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in h) or "no history"
            if name in ("example", "recall_address"):
                return self._example(str(args.get("address", "")).strip())
            if name == "list":
                return self._list()
            if not name:
                return "usage: wm(name, args) -- name is one of search, read, recall, docket, history, example, list"
            return (f"wm: no name {name!r} (use search, read, recall, docket, history, example, list); it reaches "
                    "the knowledge repository only, never the environment.")
        except Exception as exc:  # noqa: BLE001 -- a tool result, not a crash
            return f"wm error: {exc}"

    # ------------------------------------------------------------------------------------------ helpers
    def _kinds(self, args: Mapping[str, Any]) -> tuple[str, ...]:
        ks = args.get("kinds")
        if isinstance(ks, str):
            ks = [ks]
        if isinstance(ks, list) and ks:
            return tuple(k for k in ks if k in KINDS)
        return self.kinds

    def _k(self, args: Mapping[str, Any], default: int) -> int:
        try:
            return max(1, min(100, int(args.get("k", default))))
        except (TypeError, ValueError):
            return default

    def _search(self, args: Mapping[str, Any]) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            return "empty search -- give a query"
        scope = str(args.get("scope", self.scope))
        hits = self.view.search(query, scope=scope, kinds=self._kinds(args), k=self._k(args, self.k_default),
                                context=self.context)
        if not hits and scope:
            hits = self.view.search(query, scope=scope, kinds=self._kinds(args), k=self._k(args, self.k_default),
                                    context=self.context, scope_mode="boost")
            if hits:
                return "(nothing in scope; nearest matches elsewhere -- check their scope)\n" + _hit_lines(hits)
        return _hit_lines(hits) or "no matches"

    def _example(self, address: str) -> str:
        if not address:
            return "give an address (a record id named in derived_from or evidence lines)"
        v = self.view
        out = []
        if address in v and v.peek(address).kind in ("example", "episode"):
            out.append(v.read(address))
        for i in v.ids(kinds=("example",)):
            e = v.peek(i)
            if i != address and (address in e.derived_from or address in e.evidence_for):
                out.append(v.read(i))
        if not out:
            return f"no example or record for address {address!r}"
        return "\n\n---\n\n".join(out[:5])

    def _list(self) -> str:
        v = self.view
        st = v.stats()
        lines = [REACH.replace("{scope}", self.scope or "(none given)").replace("{cap}", str(self.max_calls)), "",
                 "Repository now:"]
        for kind, by in st["by_kind"].items():
            lines.append(f"  {kind:<13} " + ", ".join(f"{n} {s}" for s, n in sorted(by.items())))
        tops: dict[str, int] = {}
        for i in v.ids(statuses=("hypothesis", "confirmed", "contradicted")):
            for p in v.peek(i).scope.paths or ["(global)"]:
                top = "/".join(p.split("/")[:2])
                tops[top] = tops.get(top, 0) + 1
        lines.append("  scopes (domain/job: active entries): "
                     + ", ".join(f"{k}: {n}" for k, n in sorted(tops.items())[:40])
                     + (" ..." if len(tops) > 40 else ""))
        return "\n".join(lines)


def _hit_lines(hits: Sequence[Hit]) -> str:
    return "\n".join(f"[{h.id}] ({h.kind}, {h.status}, {h.scope}) {h.brief}" for h in hits)


def parse_tool_call(arguments: Any) -> tuple[str, dict]:
    """(name, args) from a native tool call's JSON arguments string or dict; tolerant of a model that puts the
    arguments next to ``name`` instead of inside ``args`` (port of hermit mwm_core/wm_iface.py:584 parse_tool_call)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            return "", {}
    if not isinstance(arguments, dict):
        return "", {}
    name = str(arguments.get("name") or "")
    args = arguments.get("args")
    if not isinstance(args, dict):
        args = {k: v for k, v in arguments.items() if k not in ("name", "args")}
    return name, args
