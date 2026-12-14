"""Typed entries of the knowledge repository and their plain-file format.

One entry = one Markdown file ``entries/<kind>/<id>.md``: a header of ``key: value`` lines, a blank line, then
the body in plain language. Opaque payloads (world-model mechanisms, skill programs, raw evidence) live in a
sidecar ``<id>.payload.json`` whose SHA-256 is recorded in the header.

Adapted from hermit (Apache-2.0, https://github.com/Infini-AI-Lab/hermit @ 95164814, see ../NOTICE):
  * the header fields ``last_confirmed_t``, ``scope`` ("exactly when this applies -- and when NOT"),
    ``derived_from``, ``brief`` and the optional ``open:`` line come from
    ``hermit/adapter/templates/mwm/memory/_template.md:1-4`` and ``mwm_core/wm_tools.py:163-187``;
  * ``BRIEF_MAX_CHARS = 300`` is ``mwm_core/wm_tools.py:48``;
  * the docket cap of 3,000 characters per case is ``evolver/methods/mwm/maintenance/docket.py:35`` (CASE_CAP);
  * ``drift`` events generalise the ``drift: <earlier address> -> <later address>`` line of
    ``materials/skills/failure-discipline/SKILL.md:61-64``.
Redesigned here: values are typed (JSON for structured fields), scopes are hierarchical paths plus
machine-checkable situation constraints, and status / evidence lists / supersession are explicit fields
instead of prose.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from typing import Any, Iterable, Mapping

KINDS = ("fact", "rule", "mechanism", "skill", "example", "question", "episode", "contradiction", "procedure")
# procedure (R2.1, 2026-12-10): a learned rule with a machine-checkable trigger over the action trace; payload
# {"trigger": <DSL>, "expect": <DSL> | absent, "k": int}, checked by swm2.runtime.procedures. Not in the push catalog:
# the runtime retrieves procedures by scope and shows one only when its trigger fires.
KNOWLEDGE_KINDS = ("fact", "rule")
REFERENCE_KINDS = ("mechanism", "skill")  # opaque payloads owned by other teams
CATALOG_KINDS = ("fact", "rule", "mechanism", "skill", "example")  # what the push catalog lists by default
STATUSES = ("hypothesis", "confirmed", "contradicted", "retired")
ACTIVE_STATUSES = ("hypothesis", "confirmed", "contradicted")
QUESTION_STATES = ("open", "deferred", "settled", "dropped")  # deferred: over the docket cap, kept, not served
CANDIDATE_STATES = ("open", "excluded", "confirmed")
CONTRADICTION_STATES = ("open", "resolved")

BRIEF_MAX_CHARS = 300  # hermit mwm_core/wm_tools.py:48
QUESTION_MAX_CHARS = 3000  # hermit maintenance/docket.py:35 CASE_CAP
ID_MAX_CHARS = 96
KIND_PREFIX = {
    "fact": "f", "rule": "r", "mechanism": "m", "skill": "s", "example": "x",
    "question": "q", "episode": "e", "contradiction": "c", "procedure": "p",
}
DEFAULT_OWNER = {"mechanism": "wm", "skill": "skills"}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SEG_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]*$")
_REL_RE = re.compile(r"^[a-z][a-z_]*$")


class FormatError(ValueError):
    """An entry file does not parse."""


class ValidationError(ValueError):
    """A staged change violates the schema or the repository's integrity rules."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors[:20]) + (f" (+{len(self.errors) - 20} more)" if len(self.errors) > 20 else ""))


# ----------------------------------------------------------------------------------------------- scopes
def norm_path(path: str | None) -> str:
    """Canonical scope path: lower case, '/'-separated, no empty segments. '' (or '*') is the global scope."""
    if path is None:
        return ""
    p = str(path).strip().lower().replace(" > ", "/").replace(">", "/")
    if p in ("", "*", "/", "global"):
        return ""
    return "/".join(s.strip() for s in p.split("/") if s.strip())


def path_ok(path: str) -> bool:
    return path == "" or all(_SEG_RE.match(s) for s in path.split("/"))


def is_within(path: str, ancestor: str) -> bool:
    """True if ``path`` equals ``ancestor`` or lies below it ('' is everyone's ancestor)."""
    return ancestor == "" or path == ancestor or path.startswith(ancestor + "/")


def path_depth(path: str) -> int:
    return 0 if path == "" else path.count("/") + 1


def ancestors(path: str) -> list[str]:
    """['', 'a', 'a/b', 'a/b/c'] for 'a/b/c' (general to specific, self included)."""
    out = [""]
    if path:
        segs = path.split("/")
        out += ["/".join(segs[: i + 1]) for i in range(len(segs))]
    return out


def common_ancestor(paths: Iterable[str]) -> str:
    paths = [norm_path(p) for p in paths]
    if not paths:
        return ""
    segs = [p.split("/") if p else [] for p in paths]
    out: list[str] = []
    for parts in zip(*segs):
        if all(x == parts[0] for x in parts):
            out.append(parts[0])
        else:
            break
    return "/".join(out)


def _norm_constraints(d: Mapping[str, Any] | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for k, v in (d or {}).items():
        vals = v if isinstance(v, (list, tuple, set, frozenset)) else [v]
        norm = sorted({str(x).strip().lower() for x in vals})
        out[str(k).strip().lower()] = norm
    return dict(sorted(out.items()))


@dataclasses.dataclass
class Scope:
    """Where an entry applies AND where it does not.

    ``paths``: hierarchical scope paths (domain/job/entity-or-action) where it applies; [] = everywhere.
    ``excludes``: sub-scopes of ``paths`` where it does NOT apply.
    ``when`` / ``not_when``: the same boundary in plain language (hermit's prose ``scope:`` line).
    ``where`` / ``where_not``: machine-checkable situation constraints (field -> allowed values) matched
    against the acting agent's situation, e.g. ``{"category": ["jewelry"], "region": ["overseas"]}``.
    """

    paths: list[str] = dataclasses.field(default_factory=list)
    excludes: list[str] = dataclasses.field(default_factory=list)
    when: str = ""
    not_when: str = ""
    where: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    where_not: dict[str, list[str]] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.paths, str):
            self.paths = [self.paths]
        if isinstance(self.excludes, str):
            self.excludes = [self.excludes]
        # '' (global) inside the list is dropped: no paths at all means "applies everywhere"
        self.paths = [p for p in _ordered_unique(norm_path(p) for p in self.paths) if p]
        self.excludes = [p for p in _ordered_unique(norm_path(p) for p in self.excludes) if p]
        self.where = _norm_constraints(self.where)
        self.where_not = _norm_constraints(self.where_not)

    @property
    def is_global(self) -> bool:
        return not self.paths

    def label(self) -> str:
        s = ", ".join(self.paths) if self.paths else "(global)"
        if self.excludes:
            s += " (not: " + ", ".join(self.excludes) + ")"
        return s


SCOPE_REL_SCORE = {"exact": 1.0, "general": 0.8, "specific": 0.7, "global": 0.5, "any": 0.5}


def scope_relation(scope: Scope, query: str) -> str | None:
    """How an entry's scope relates to a query scope.

    'excluded' -- the query lies inside one of the entry's ``excludes``;
    'exact'    -- one of the entry's paths equals the query scope;
    'general'  -- the entry applies to an ancestor of the query scope (it is more general, so it applies);
    'specific' -- the entry lies below the query scope (relevant when the agent is at a coarser level);
    'global'   -- the entry has no paths (applies everywhere);
    'any'      -- no query scope was given;
    None       -- disjoint.
    """
    q = norm_path(query)
    if q == "":
        return "any"
    for e in scope.excludes:
        if is_within(q, e):
            return "excluded"
    if not scope.paths:
        return "global"
    best = None
    for p in scope.paths:
        if p == q:
            return "exact"
        if is_within(q, p):
            best = "general"
        elif is_within(p, q) and best is None:
            best = "specific"
    return best


def scope_closeness(scope: Scope, query: str) -> float:
    """A 0..1 score for ranking: exact 1, nearer ancestors/descendants higher than far ones."""
    rel = scope_relation(scope, query)
    if rel in (None, "excluded"):
        return 0.0
    if rel in ("exact", "global", "any"):
        return SCOPE_REL_SCORE[rel]
    q = norm_path(query)
    best = 0.0
    for p in scope.paths:
        if is_within(q, p) or is_within(p, q):
            dist = abs(path_depth(q) - path_depth(p))
            base = SCOPE_REL_SCORE["general"] if is_within(q, p) else SCOPE_REL_SCORE["specific"]
            best = max(best, base - 0.1 * (dist - 1))
    return max(best, 0.05)


def situation_match(scope: Scope, context: Mapping[str, Any] | None) -> bool:
    """False only when the situation (``context``) positively violates ``where`` or matches ``where_not``.
    Fields the situation does not mention are unknown and never exclude an entry."""
    if not context:
        return True
    ctx = {str(k).strip().lower(): str(v).strip().lower() for k, v in context.items() if v is not None}
    for k, allowed in scope.where.items():
        if k in ctx and ctx[k] not in allowed:
            return False
    for k, banned in scope.where_not.items():
        if k in ctx and ctx[k] in banned:
            return False
    return True


# ----------------------------------------------------------------------------------------------- parts
@dataclasses.dataclass
class DriftEvent:
    """A dated change of what holds: ``before`` held until ``t``, ``after`` holds from ``t``.
    ``evidence`` names the earlier and later records (hermit: ``drift: <earlier> -> <later>``)."""

    t: int | None = None
    before: str = ""
    after: str = ""
    evidence: list[str] = dataclasses.field(default_factory=list)
    note: str = ""


@dataclasses.dataclass
class SettleCase:
    """The case that would settle an open question: the situation to look for (or create), what to do in it,
    and what each outcome would mean."""

    description: str
    scope: str = ""
    where: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    probe: str = ""  # the action / decision to take in that situation
    outcomes: dict[str, str] = dataclasses.field(default_factory=dict)  # candidate label -> what it would mean

    def __post_init__(self) -> None:
        self.scope = norm_path(self.scope)
        self.where = _norm_constraints(self.where)
        self.outcomes = {str(k): str(v) for k, v in self.outcomes.items()}


@dataclasses.dataclass
class Candidate:
    label: str
    statement: str = ""
    entry_id: str = ""  # a hypothesis entry backing this reading, if any
    status: str = "open"  # open / excluded / confirmed
    evidence: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Question:
    """Docket information of a ``question`` entry (an open investigation)."""

    question: str
    settle: list[SettleCase] = dataclasses.field(default_factory=list)
    candidates: list[Candidate] = dataclasses.field(default_factory=list)
    working_default: str = ""
    about: list[str] = dataclasses.field(default_factory=list)  # entry ids the question concerns
    priority: float = 0.5
    state: str = "open"  # open / deferred (over the docket cap: kept, not served) / settled / dropped
    opened_t: int | None = None
    closed_t: int | None = None
    resolution: str = ""
    resolved_by: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ContradictionInfo:
    """Two or more entries that cannot all hold, with the evidence each side rests on."""

    entries: list[str]
    evidence: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    state: str = "open"  # open / resolved
    resolution: str = ""
    winner: str = ""
    resolved_t: int | None = None
    question: str = ""  # docket question opened to settle it, if any


@dataclasses.dataclass
class Entry:
    """One typed, scoped, dated, provenance-tagged item of the repository.

    Every kind shares this spine; ``payload`` carries opaque JSON owned by another team (mechanisms: the
    world-model team; skills: the skills team; episodes: the raw evidence record). ``question`` is set for
    kind 'question' and ``contradiction`` for kind 'contradiction'.
    """

    id: str
    kind: str
    brief: str
    body: str = ""
    scope: Scope = dataclasses.field(default_factory=Scope)
    status: str = "hypothesis"
    confidence: float | None = None
    first_seen_t: int | None = None
    last_confirmed_t: int | None = None
    valid_from_t: int | None = None
    valid_to_t: int | None = None
    superseded_by: str | None = None
    drift: list[DriftEvent] = dataclasses.field(default_factory=list)
    derived_from: list[str] = dataclasses.field(default_factory=list)
    evidence_for: list[str] = dataclasses.field(default_factory=list)
    evidence_against: list[str] = dataclasses.field(default_factory=list)
    open: str = ""
    tags: list[str] = dataclasses.field(default_factory=list)
    links: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    owner: str = ""
    payload_type: str = ""
    payload: Any = None
    question: Question | None = None
    contradiction: ContradictionInfo | None = None
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.scope, dict):
            self.scope = Scope(**self.scope)
        elif isinstance(self.scope, (str, list, tuple)):
            self.scope = Scope(paths=list(self.scope) if not isinstance(self.scope, str) else [self.scope])
        if not self.owner and self.kind in DEFAULT_OWNER:
            self.owner = DEFAULT_OWNER[self.kind]

    # convenience ---------------------------------------------------------------------------------------
    @property
    def n_for(self) -> int:
        return len(self.evidence_for)

    @property
    def n_against(self) -> int:
        return len(self.evidence_against)

    @property
    def active(self) -> bool:
        return self.status != "retired"

    def link(self, rel: str) -> list[str]:
        return list(self.links.get(rel, []))

    def add_link(self, rel: str, *targets: str) -> None:
        cur = self.links.setdefault(rel, [])
        for t in targets:
            if t not in cur:
                cur.append(t)

    def copy(self) -> "Entry":
        return copy.deepcopy(self)

    def search_text(self) -> str:
        return " ".join([self.brief, self.body, self.scope.when, self.open])

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready dict (for other processes, LLM edit formats, logs)."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Entry":
        """Inverse of ``to_dict``; nested parts may be dicts. Unknown keys raise TypeError."""
        d = dict(d)
        if isinstance(d.get("scope"), Mapping):
            d["scope"] = Scope(**d["scope"])
        d["drift"] = [x if isinstance(x, DriftEvent) else DriftEvent(**x) for x in d.get("drift") or []]
        if isinstance(d.get("question"), Mapping):
            d["question"] = question_from_dict(d["question"])
        if isinstance(d.get("contradiction"), Mapping):
            d["contradiction"] = ContradictionInfo(**d["contradiction"])
        return cls(**d)


def _ordered_unique(xs: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def union(*lists: Iterable[str]) -> list[str]:
    """Ordered union (first occurrence wins) -- deterministic, unlike set()."""
    return _ordered_unique(x for xs in lists for x in xs)


# ----------------------------------------------------------------------------------------------- ids
def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    if len(s) > max_len:
        s = s[:max_len].rsplit("-", 1)[0] or s[:max_len]
    return s or "entry"


def id_ok(entry_id: str) -> bool:
    return bool(entry_id) and len(entry_id) <= ID_MAX_CHARS and bool(_ID_RE.match(entry_id)) and ".." not in entry_id \
        and not entry_id.endswith(".payload")


# ----------------------------------------------------------------------------------------------- validation
def _json_roundtrips(x: Any) -> bool:
    try:
        return json.loads(json.dumps(x, allow_nan=False, sort_keys=True)) == x
    except (TypeError, ValueError):
        return False


def _is_str_list(x: Any) -> bool:
    return isinstance(x, list) and all(isinstance(s, str) and s for s in x)


def _is_opt_int(x: Any) -> bool:
    return x is None or (isinstance(x, int) and not isinstance(x, bool))


def validate_entry(e: Entry) -> list[str]:
    """Schema checks on one entry (no repository context). Returns a list of error strings."""
    err: list[str] = []
    p = f"[{getattr(e, 'id', '?')}]"
    if not isinstance(e.id, str) or not id_ok(e.id):
        err.append(f"{p} bad id (letters, digits, '_', '.', '-'; <= {ID_MAX_CHARS} chars)")
    if e.kind not in KINDS:
        err.append(f"{p} unknown kind {e.kind!r} (one of {', '.join(KINDS)})")
    if e.status not in STATUSES:
        err.append(f"{p} unknown status {e.status!r} (one of {', '.join(STATUSES)})")
    if not isinstance(e.brief, str) or not e.brief.strip():
        err.append(f"{p} brief is required")
    else:
        if "\n" in e.brief or "\r" in e.brief:
            err.append(f"{p} brief must be one line")
        if len(e.brief) > BRIEF_MAX_CHARS:
            err.append(f"{p} brief is {len(e.brief)} chars (max {BRIEF_MAX_CHARS})")
        if e.brief != e.brief.strip():
            err.append(f"{p} brief has leading/trailing whitespace")
    if not isinstance(e.body, str):
        err.append(f"{p} body must be a string")
    sc = e.scope
    if not isinstance(sc, Scope):
        err.append(f"{p} scope must be a Scope")
    else:
        for path in sc.paths + sc.excludes:
            if not path_ok(path):
                err.append(f"{p} bad scope path {path!r} (segments [a-z0-9][a-z0-9_.:-]*)")
        if sc.paths:
            for x in sc.excludes:
                if not any(is_within(x, a) and x != a for a in sc.paths):
                    err.append(f"{p} scope_not {x!r} is not strictly inside any scope path")
        for name in ("when", "not_when"):
            v = getattr(sc, name)
            if not isinstance(v, str) or "\n" in v:
                err.append(f"{p} scope.{name} must be one line")
    for name in ("first_seen_t", "last_confirmed_t", "valid_from_t", "valid_to_t"):
        if not _is_opt_int(getattr(e, name)):
            err.append(f"{p} {name} must be an int or None")
    if _is_opt_int(e.first_seen_t) and _is_opt_int(e.last_confirmed_t) and e.first_seen_t is not None \
            and e.last_confirmed_t is not None and e.last_confirmed_t < e.first_seen_t:
        err.append(f"{p} last_confirmed_t < first_seen_t")
    if _is_opt_int(e.valid_from_t) and _is_opt_int(e.valid_to_t) and e.valid_from_t is not None \
            and e.valid_to_t is not None and e.valid_to_t < e.valid_from_t:
        err.append(f"{p} valid_to_t < valid_from_t")
    if e.confidence is not None and (not isinstance(e.confidence, (int, float)) or isinstance(e.confidence, bool)
                                     or not 0.0 <= float(e.confidence) <= 1.0):
        err.append(f"{p} confidence must be in [0, 1] or None")
    for name in ("derived_from", "evidence_for", "evidence_against", "tags"):
        v = getattr(e, name)
        if not _is_str_list(v):
            err.append(f"{p} {name} must be a list of non-empty strings")
        elif len(set(v)) != len(v):
            err.append(f"{p} {name} has duplicates")
        elif any("\n" in s for s in v):
            err.append(f"{p} {name} items must be one line")
    if e.superseded_by is not None:
        if not isinstance(e.superseded_by, str) or not id_ok(e.superseded_by):
            err.append(f"{p} superseded_by is not an id")
        elif e.superseded_by == e.id:
            err.append(f"{p} superseded_by points at itself")
        if e.status != "retired":
            err.append(f"{p} a superseded entry must have status 'retired'")
    if not isinstance(e.open, str) or "\n" in e.open:
        err.append(f"{p} open must be one line")
    if not isinstance(e.links, dict):
        err.append(f"{p} links must be a dict rel -> [ids]")
    else:
        for rel, ids in e.links.items():
            if not isinstance(rel, str) or not _REL_RE.match(rel):
                err.append(f"{p} bad link relation {rel!r}")
            if not _is_str_list(ids) or len(set(ids)) != len(ids):
                err.append(f"{p} links[{rel!r}] must be a list of unique ids")
            elif e.id in ids:
                err.append(f"{p} links[{rel!r}] points at itself")
    for i, d in enumerate(e.drift if isinstance(e.drift, list) else [None]):
        if not isinstance(d, DriftEvent) or not _is_opt_int(d.t) or not isinstance(d.before, str) \
                or not isinstance(d.after, str) or not (d.evidence == [] or _is_str_list(d.evidence)) \
                or not isinstance(d.note, str):
            err.append(f"{p} drift[{i}] malformed")
    for name in ("owner", "payload_type"):
        v = getattr(e, name)
        if not isinstance(v, str) or "\n" in v or v != v.strip():
            err.append(f"{p} {name} must be one line")
    if e.kind == "procedure" and not (isinstance(e.payload, dict) and isinstance(e.payload.get("trigger"), str)
                                      and e.payload["trigger"].strip()):
        err.append(f"{p} a procedure entry needs payload {{'trigger': <expression>, ...}}")
    if e.kind in REFERENCE_KINDS and e.payload is None:
        err.append(f"{p} a {e.kind} entry needs an opaque payload (and payload_type)")
    if e.payload is not None:
        if not e.payload_type:
            err.append(f"{p} payload_type is required with a payload")
        if not _json_roundtrips(e.payload):
            err.append(f"{p} payload must be JSON (str keys, lists not tuples, no NaN)")
    if not isinstance(e.meta, dict) or not _json_roundtrips(e.meta):
        err.append(f"{p} meta must be a JSON object")
    # kind-specific ----------------------------------------------------------------------------------------
    if e.kind == "question":
        q = e.question
        if not isinstance(q, Question):
            err.append(f"{p} a question entry needs question=Question(...)")
        else:
            if q.state not in QUESTION_STATES:
                err.append(f"{p} question.state must be one of {QUESTION_STATES}")
            live = q.state in ("open", "deferred")
            if live and not q.settle:
                err.append(f"{p} an open question must name the case that would settle it (settle=[SettleCase])")
            if live and e.status == "retired":
                err.append(f"{p} an open question cannot be retired")
            if not live and q.state in QUESTION_STATES and e.status != "retired":
                err.append(f"{p} a closed question must have status 'retired'")
            if not isinstance(q.priority, (int, float)) or not 0.0 <= float(q.priority) <= 1.0:
                err.append(f"{p} question.priority must be in [0, 1]")
            for c in q.candidates:
                if not isinstance(c, Candidate) or c.status not in CANDIDATE_STATES:
                    err.append(f"{p} malformed candidate")
            for s in q.settle:
                if not isinstance(s, SettleCase) or not s.description.strip():
                    err.append(f"{p} settle case needs a description")
                elif s.scope and not path_ok(s.scope):
                    err.append(f"{p} bad settle scope {s.scope!r}")
            size = len(q.question) + len(e.body) + sum(len(s.description) + len(s.probe) for s in q.settle)
            if size > QUESTION_MAX_CHARS:
                err.append(f"{p} question is {size} chars (max {QUESTION_MAX_CHARS}; rewrite it tighter)")
            if not _json_roundtrips(dataclasses.asdict(q)):
                err.append(f"{p} question fields must be plain JSON values (lists, not tuples)")
    elif e.question is not None:
        err.append(f"{p} only question entries carry question=...")
    if e.kind == "contradiction":
        c = e.contradiction
        if not isinstance(c, ContradictionInfo):
            err.append(f"{p} a contradiction entry needs contradiction=ContradictionInfo(...)")
        else:
            if not _is_str_list(c.entries) or len(set(c.entries)) < 2:
                err.append(f"{p} a contradiction links at least two distinct entries")
            if c.state not in CONTRADICTION_STATES:
                err.append(f"{p} contradiction.state must be one of {CONTRADICTION_STATES}")
            if c.winner and c.winner not in c.entries:
                err.append(f"{p} contradiction.winner must be one of its entries")
            if not _json_roundtrips(dataclasses.asdict(c)):
                err.append(f"{p} contradiction fields must be plain JSON values (lists, not tuples)")
    elif e.contradiction is not None:
        err.append(f"{p} only contradiction entries carry contradiction=...")
    return err


# ----------------------------------------------------------------------------------------------- file format
# (key, type) in the order written. Only non-default values are written; id/kind/status/brief always are.
HEADER = (
    ("id", "str"), ("kind", "str"), ("status", "str"), ("brief", "str"),
    ("scope", "json"), ("scope_not", "json"), ("when", "str"), ("not_when", "str"),
    ("where", "json"), ("where_not", "json"),
    ("first_seen_t", "int"), ("last_confirmed_t", "int"), ("valid_from_t", "int"), ("valid_to_t", "int"),
    ("superseded_by", "str"), ("confidence", "float"),
    ("derived_from", "json"), ("evidence_for", "json"), ("evidence_against", "json"),
    ("open", "str"), ("tags", "json"), ("links", "json"), ("drift", "json"),
    ("owner", "str"), ("payload_type", "str"), ("payload_sha256", "str"),
    ("question", "json"), ("contradiction", "json"), ("meta", "json"),
)
_HEADER_TYPES = dict(HEADER)
_ALWAYS = ("id", "kind", "status", "brief")


def _enc_str(s: str) -> str:
    if s and "\n" not in s and "\r" not in s and s == s.strip() and not s.startswith('"'):
        return s
    return json.dumps(s, ensure_ascii=False)


def _dec_str(s: str) -> str:
    return json.loads(s) if s.startswith('"') else s


def _dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(", ", ": "), allow_nan=False)


def payload_digest(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _header_values(e: Entry) -> dict[str, Any]:
    v: dict[str, Any] = {
        "id": e.id, "kind": e.kind, "status": e.status, "brief": e.brief,
        "scope": e.scope.paths or None, "scope_not": e.scope.excludes or None,
        "when": e.scope.when or None, "not_when": e.scope.not_when or None,
        "where": e.scope.where or None, "where_not": e.scope.where_not or None,
        "first_seen_t": e.first_seen_t, "last_confirmed_t": e.last_confirmed_t,
        "valid_from_t": e.valid_from_t, "valid_to_t": e.valid_to_t,
        "superseded_by": e.superseded_by, "confidence": e.confidence,
        "derived_from": e.derived_from or None, "evidence_for": e.evidence_for or None,
        "evidence_against": e.evidence_against or None, "open": e.open or None,
        "tags": e.tags or None, "links": {k: v for k, v in sorted(e.links.items()) if v} or None,
        "drift": [dataclasses.asdict(d) for d in e.drift] or None,
        "owner": e.owner or None, "payload_type": e.payload_type or None,
        "payload_sha256": payload_digest(e.payload) if e.payload is not None else None,
        "question": dataclasses.asdict(e.question) if e.question is not None else None,
        "contradiction": dataclasses.asdict(e.contradiction) if e.contradiction is not None else None,
        "meta": e.meta or None,
    }
    return v


def entry_to_files(e: Entry) -> tuple[str, str | None]:
    """(markdown text, payload json text or None)."""
    vals = _header_values(e)
    lines = []
    for key, typ in HEADER:
        x = vals[key]
        if x is None and key not in _ALWAYS:
            continue
        if typ == "str":
            s = _enc_str(x if x is not None else "")
        elif typ == "int":
            s = str(int(x))
        elif typ == "float":
            s = repr(float(x))
        else:
            s = _dumps(x)
        lines.append(f"{key}: {s}")
    md = "\n".join(lines) + "\n\n" + e.body + "\n"
    pj = None
    if e.payload is not None:
        pj = json.dumps(e.payload, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    return md, pj


def _settle_from(d: dict) -> SettleCase:
    return SettleCase(**d)


def question_from_dict(d: Mapping[str, Any]) -> Question:
    d = dict(d)
    d["settle"] = [x if isinstance(x, SettleCase) else _settle_from(x) for x in d.get("settle", [])]
    d["candidates"] = [x if isinstance(x, Candidate) else Candidate(**x) for x in d.get("candidates", [])]
    return Question(**d)


def entry_from_files(md: str, payload_json: str | None = None, *, where: str = "") -> Entry:
    try:
        cut = md.index("\n\n")
    except ValueError as exc:
        raise FormatError(f"{where}: no blank line after the header") from exc
    head, rest = md[:cut], md[cut + 2:]
    body = rest[:-1] if rest.endswith("\n") else rest
    vals: dict[str, Any] = {}
    for line in head.split("\n"):
        key, sep, raw = line.partition(": ")
        if not sep:
            if line.endswith(":") and line[:-1] in _HEADER_TYPES:
                key, raw = line[:-1], ""
            else:
                raise FormatError(f"{where}: malformed header line {line!r}")
        if key not in _HEADER_TYPES:
            raise FormatError(f"{where}: unknown header key {key!r}")
        if key in vals:
            raise FormatError(f"{where}: duplicate header key {key!r}")
        typ = _HEADER_TYPES[key]
        try:
            if typ == "str":
                vals[key] = _dec_str(raw)
            elif typ == "int":
                vals[key] = int(raw)
            elif typ == "float":
                vals[key] = float(raw)
            else:
                vals[key] = json.loads(raw)
        except ValueError as exc:
            raise FormatError(f"{where}: bad value for {key!r}: {raw!r}") from exc
    for k in _ALWAYS:
        if k not in vals:
            raise FormatError(f"{where}: missing header key {k!r}")
    payload = None
    if "payload_sha256" in vals:
        if payload_json is None:
            raise FormatError(f"{where}: payload file missing")
        payload = json.loads(payload_json)
        if payload_digest(payload) != vals["payload_sha256"]:
            raise FormatError(f"{where}: payload does not match payload_sha256")
    scope = Scope(paths=vals.get("scope") or [], excludes=vals.get("scope_not") or [],
                  when=vals.get("when", ""), not_when=vals.get("not_when", ""),
                  where=vals.get("where") or {}, where_not=vals.get("where_not") or {})
    q = vals.get("question")
    c = vals.get("contradiction")
    e = Entry(
        id=vals["id"], kind=vals["kind"], status=vals["status"], brief=vals["brief"], body=body, scope=scope,
        confidence=vals.get("confidence"), first_seen_t=vals.get("first_seen_t"),
        last_confirmed_t=vals.get("last_confirmed_t"), valid_from_t=vals.get("valid_from_t"),
        valid_to_t=vals.get("valid_to_t"), superseded_by=vals.get("superseded_by"),
        drift=[DriftEvent(**d) for d in vals.get("drift") or []],
        derived_from=list(vals.get("derived_from") or []), evidence_for=list(vals.get("evidence_for") or []),
        evidence_against=list(vals.get("evidence_against") or []), open=vals.get("open", ""),
        tags=list(vals.get("tags") or []), links=dict(vals.get("links") or {}), owner=vals.get("owner", ""),
        payload_type=vals.get("payload_type", ""), payload=payload,
        question=question_from_dict(q) if q is not None else None,
        contradiction=ContradictionInfo(**c) if c is not None else None, meta=dict(vals.get("meta") or {}),
    )
    return e


def entries_equal(a: Entry, b: Entry) -> bool:
    return dataclasses.asdict(a) == dataclasses.asdict(b)


def approx_tokens(text: str) -> int:
    """Same estimate as the Phase I store (swm/src/swm/store.py:114): ~4 characters per token."""
    return max(1, len(text) // 4) if text else 0
