"""The structural environment map: a typed graph learned incrementally from the agent's own observations.

Node kinds (``SMap.d[...]``)
    ``apps``         application / service
    ``resources``    view / resource, identified by a structural signature (API: ``<service>/<route with {id}>``;
                     GUI: masked title + field-key hash), never by record ids; ``parent`` gives the hierarchy
    ``operations``   control / operation (API: method + route template; GUI: ``click:<control>``); purpose (docs
                     text, observed effect), parameters (types, required-ness, allowed / rejected values, value
                     sources), failure modes with observed fixes, availability evidence, parent resource
    ``entities``     entity type with a field schema learned from responses
Edge kinds
    ``relations``    entity field -> entity (value match, id format, name)
    ``transitions``  source state + operation + arg pattern -> outcomes (destination, counts), per-flag context
                     counters (the basis of state splitting), side effects seen in later reads, history
    (hierarchy edges are the ``parent`` / ``resource`` fields; ``yields`` / param ``sources`` are the value-flow
    edges operation -> entity field -> operation parameter, i.e. the preconditions)

Every node and edge carries ``ev`` = {n_for, n_against, first, last, refs, version}; confidence is derived from the
counts (``confidence``). ``Learner.observe`` folds ONE normalised ``Event`` into the map: deterministic, no LLM.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from typing import Any

from swm2.map.l0 import id_shape, type_name

from .routes import (doc_literals, is_legacy, learn_id_value, learn_root, learn_seen, legacy_routing, new_routing,
                     note_open, reresolve)

SCHEMA = "swm2.smap/1"
BUILDER = 2     # version of the deterministic builder (this module + routes + adapters) that wrote a map; a map
#                 without the key was written by builder 1 (before audit round 2) and is replayed with ITS rules
AVAIL_N = 3     # change point of a service's availability: available in the AVAIL_N episodes before, unavailable
#                 in AVAIL_N consecutive later episodes, no return
AVAIL_CRITERION = (f"the scope answered in each of the {AVAIL_N} episodes that used it before, then its first call "
                   f"failed with a connectivity / authorisation error and nothing of it worked in {AVAIL_N} "
                   "consecutive later episodes (no return in between); while availability merely VARIES between "
                   "interleaved episodes it is a per-episode condition, not a change")
SCHEMA_MIN_OK = 2    # successes of an argument-name pattern before its failures can mean a schema change
SCHEMA_EPISODES = 2  # distinct episodes the failure must be seen in (no success in between)
SCHEMA_ARG_CRITERION = (f"an argument-name pattern that succeeded >= {SCHEMA_MIN_OK} times fails in >= "
                        f"{SCHEMA_EPISODES} episodes, no success in between, with an unknown-field style error "
                        "naming one of its previously accepted argument NAMES (with >= 2 different argument "
                        "values), or -- for a read -- with a validation error on a call identical to one that "
                        "succeeded")
RESP_PRIOR = 5       # responses a field must have been in (all of them) / absent from before a drift is considered
RESP_RUN = 3         # consecutive responses (in >= 2 episodes) that must miss / carry it; a return cancels
RESP_OPTIONAL = 0.2  # share of sometimes-present fields above which a response shape is "sparse": no drift events
SCHEMA_RESP_CRITERION = (f"a field present in every one of >= {RESP_PRIOR} earlier responses of the same call "
                         f"shape is missing from {RESP_RUN} consecutive later ones in >= 2 episodes (or a field "
                         "never seen appears in all of them), and the shape is otherwise stable (at most "
                         f"{RESP_OPTIONAL:.0%} of its fields are seen only sometimes); a field seen only sometimes "
                         "is optional and never raises; a raised field that returns / disappears again is withdrawn")
MAX_REFS = 8
MAX_FIELDS = 40
MAX_VALUES = 8
RECENT = 4
SPLIT_MIN = 2  # observations needed in each branch before a state is split on a flag
PURITY = 0.67  # share of a flag value's observations that must agree (one contradiction does not undo a split)
_ID_KEY = re.compile(r"(^id$|^Id$|^ID$|_id$|Id$|ID$|^gid$|^uuid$|^key$)")
_FLAG_VAL = re.compile(r"^[A-Za-z][A-Za-z _-]{0,23}$")
_DATEISH = re.compile(r"^\d{4}-\d{2}-\d{2}")
_NUM = re.compile(r"^-?\d+(\.\d+)?$")
ARG_W = 0.5     # weight of an argument-content failure in an edge's posterior (it is about the call, not the edge)
MIN_KEY_USE = 1
# failure classes (see ``Learner._fail_class``): the service is not reachable / authorised in this workspace ...
AVAIL_RE = re.compile(
    r"\b(401|403)\b|unauthori[sz]ed|unauthenticated|forbidden|not connected|no \S+ account|no credentials|"
    r"account (is )?not (connected|linked)|invalid (token|credentials|api key)|authentication|permission denied|"
    r"access denied|not authori[sz]ed|connection (refused|reset)|could not resolve", re.I)
# ... or the CONTENT of an argument was rejected (validation / parse / unknown field or object)
ARG_RE = re.compile(
    r"\b(400|422)\b|invalid|malformed|unknown (field|column|object|parameter|type|property|name)|"
    r"unexpected (token|field|parameter|argument)|unable to parse|parse error|syntax|is required|are required|"
    r"missing (required )?(field|parameter|argument|property)|must be|not a valid|unsupported|not supported|"
    r"bad request|no such (column|field)|cannot be (blank|empty|null)|out of range|unrecognized", re.I)
_DISCRIMINATORS = ("attributes.type", "type", "object", "kind", "sobjectType", "objectType", "object_type",
                   "__typename", "_type", "resource_type", "entity_type")
SCHEMA_RE = re.compile(
    r"unknown (field|column|property|parameter|attribute|key|argument)|"
    r"unrecogni[sz]ed (field|property|parameter|key|argument)|unexpected (field|parameter|argument|property|key)|"
    r"no such (column|field|property)|not (a valid|an allowed|a permitted|a supported) (field|property|parameter)|"
    r"(field|property|parameter|argument) \S{0,40} ?(does not exist|is not (supported|allowed|recogni[sz]ed)|"
    r"is no longer|was removed)|additional propert", re.I)
_SELECT_FROM = re.compile(r"^\s*select\b.*?\bfrom\s+([A-Za-z_][A-Za-z0-9_]*)", re.I | re.S)
_FROM = re.compile(r"\bfrom\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)
_TYPE_ARG = re.compile(r"(^|\.)(type|object|entity|sobject|resource|kind|object_type|objectType)$")
_STRONG_ID = ("uuid", "gid", "guid", "key", "uri")


# ------------------------------------------------------------------------------------------------ small helpers
def new_ev() -> dict[str, Any]:
    return {"n_for": 0, "n_against": 0, "first": None, "last": None, "refs": [], "version": 1}


def touch(ev: dict[str, Any], ref: str, clock: int, ok: bool = True) -> None:
    ev["n_for" if ok else "n_against"] += 1
    if ev["first"] is None:
        ev["first"] = [clock, ref]
    ev["last"] = [clock, ref]
    if ref not in ev["refs"] and len(ev["refs"]) < MAX_REFS:
        ev["refs"].append(ref)


def laplace(n_for: int, n_against: int) -> float:
    return round((n_for + 1) / (n_for + n_against + 2), 4)


def confidence(x: dict[str, Any]) -> float:
    """Confidence of a node / edge: the posterior mean of P(success) under a uniform prior over the outcomes seen
    for it (for a transition: for its argument pattern), conditioned on the service being available -- failures
    recorded as "service not connected in this workspace" are excluded, and a failure caused by the CONTENT of an
    argument counts ``ARG_W`` (it says little about the edge). A transition also respects its recent
    environment-class outcomes: once an edge that used to work fails for no argument / availability reason, it
    loses confidence faster than its lifetime average would say; a clean recent window never caps it."""
    ev = x.get("ev", x)
    n_arg, n_avail = x.get("n_arg", 0), x.get("n_avail", 0)
    n_env = max(0, ev["n_against"] - n_arg - n_avail)
    c = round((ev["n_for"] + 1) / (ev["n_for"] + n_env + ARG_W * n_arg + 2), 4)
    rec = x.get("recent")
    if rec and "0" in rec:
        c = min(c, laplace(rec.count("1"), rec.count("0")))
    return c


def is_id_key(k: str) -> bool:
    return bool(_ID_KEY.search(str(k).rsplit(".", 1)[-1]))


def is_flag(k: str, v: Any) -> bool:
    """A low-cardinality observable condition: a bool, or a short word value under a non-id key."""
    if is_id_key(k):
        return False
    return isinstance(v, bool) or (isinstance(v, str) and bool(_FLAG_VAL.match(v)))


def is_id_value(k: str, v: Any) -> bool:
    """A value that names a record: scalar under an id-like key, or an id-shaped string (digit, no blanks)."""
    if isinstance(v, bool) or v is None or isinstance(v, (dict, list, float)):
        return False
    s = str(v)
    if not s or len(s) > 64 or re.search(r"\s", s):
        return False
    if is_id_key(k):
        return True
    if not isinstance(v, str) or len(s) < 4 or _DATEISH.match(s) or _NUM.match(s) or "://" in s or "@" in s:
        return False
    return bool(re.search(r"\d", s))


def flat(d: Any, prefix: str = "", depth: int = 2) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict) and depth > 1 and v:
            out.update(flat(v, p + ".", depth - 1))
        else:
            out[p] = v
        if len(out) >= MAX_FIELDS:
            break
    return out


def explain_split(ctx: dict[str, dict[str, int]], total: int) -> tuple[str, dict[str, str], list[str]] | None:
    """Is the outcome a function of one observable flag? ``ctx``: {"flag=value": {outcome class: n}}.
    -> (flag, {value: outcome class}, other flags that fit equally) or None. A flag qualifies when it was
    observable on (almost) every occurrence, every value maps to one outcome class, at least two classes occur,
    and each class has ``SPLIT_MIN`` observations (one odd failure is a contradiction, not a state)."""
    by: dict[str, dict[str, dict[str, int]]] = {}
    for fv, oc in ctx.items():
        f, _, v = fv.partition("=")
        by.setdefault(f, {})[v] = oc
    good: list[tuple[int, str, dict[str, str]]] = []
    for f, vals in by.items():
        cover = sum(sum(oc.values()) for oc in vals.values())
        if cover < max(2 * SPLIT_MIN, int(0.8 * total + 0.999)):
            continue
        major = {v: max(sorted(oc), key=lambda c: oc[c]) for v, oc in vals.items()}
        if any(oc[major[v]] < PURITY * sum(oc.values()) for v, oc in vals.items()):
            continue  # some value of the flag shows mixed outcomes: the flag does not explain them
        per: dict[str, int] = {}
        for v, oc in vals.items():
            per[major[v]] = per.get(major[v], 0) + oc[major[v]]
        if len(per) < 2 or min(per.values()) < SPLIT_MIN:
            continue
        good.append((cover, f, major))
    if not good:
        return None
    good.sort(key=lambda g: (-g[0], len(g[2]), g[1]))
    return good[0][1], good[0][2], [g[1] for g in good[1:]]


# ------------------------------------------------------------------------------------------------ events
@dataclasses.dataclass
class Event:
    """One observed transition, normalised by an adapter (``swm2.smap.adapters``). Only agent-visible material."""
    app: str
    op: str                       # operation id, stable across records
    kind: str                     # get/post/... | click/type/... | "doc" | "tool"
    src: str | None               # resource the control lives in; None: the current state (GUI)
    ok: bool = True
    params: dict[str, Any] = dataclasses.field(default_factory=dict)   # flattened "path.p0", "query.q", "body.x"
    error: str = ""               # masked template of the failure
    raw_error: str = ""
    dst: str | None = None        # resource / view reached (None: unchanged)
    label: str = ""
    dst_label: str = ""
    records: list[tuple[str, dict[str, Any], str]] = dataclasses.field(default_factory=list)  # (entity, rec, path)
    controls: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # advertised by the reached view
    docs: list[dict[str, Any]] = dataclasses.field(default_factory=list)      # documented operations
    read: bool = False
    located: bool = False         # the operation is only available while AT ``src`` (GUI)
    path_entities: dict[str, str] = dataclasses.field(default_factory=dict)   # param -> entity whose id it is
    skip: bool = False            # not part of the environment (helper tools)
    call: dict[str, Any] = dataclasses.field(default_factory=dict)  # how to issue it again (tool + arg template)
    raw: tuple | None = None      # the raw step (action, args, ok, obs): the learner re-derives the event from it
    scope: str = ""               # the unit that is connected / not connected in a workspace (service / product)
    prov: list[str] = dataclasses.field(default_factory=list)   # candidate literals of the route (may be ids)
    open: bool = False            # the route holds a literal decided without documentation (re-checked later)


@dataclasses.dataclass
class Session:
    """Episode-local memory of the learner (values and records the agent has seen so far in this task)."""
    episode: str = ""
    state: str | None = None
    flags: dict[str, Any] = dataclasses.field(default_factory=dict)
    values: dict[str, list[tuple[str, str, str]]] = dataclasses.field(default_factory=dict)  # value->(ent,field,op)
    weak: dict[str, list[tuple[str, str]]] = dataclasses.field(default_factory=dict)  # value -> (entity, field)
    records: dict[tuple[str, str], dict[str, Any]] = dataclasses.field(default_factory=dict)
    touched: dict[tuple[str, str], str] = dataclasses.field(default_factory=dict)  # record -> last write tkey
    pending: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)   # op -> last unresolved failure
    step: int = 0
    done: set[str] = dataclasses.field(default_factory=set)  # operations done (located ones: on the current view)
    svc: dict[str, str] = dataclasses.field(default_factory=dict)  # scope -> connected | unavailable (this episode)
    keyc: dict[str, list[tuple[str, str, str]]] = dataclasses.field(default_factory=dict)  # value -> candidate keys

    def known(self, value: Any) -> bool:
        """Was this value seen in an earlier observation of the episode (as an id or an id-like field value)?"""
        v = str(value)
        return v in self.values or v in self.weak or v in self.keyc

    def have(self) -> set[str]:
        """Facts the agent holds now: values of entity fields it has seen, operations it has done."""
        return {f"have:{e}.{f}" for vs in self.values.values() for e, f, _ in vs} | {f"done:{o}" for o in self.done}


class SMap:
    KINDS = ("apps", "resources", "operations", "entities", "relations", "transitions")

    def __init__(self, d: dict[str, Any] | None = None) -> None:
        self.d = d or {"schema": SCHEMA, "builder": BUILDER, "version": 0, "clock": 0, "episodes": [],
                       "changes": [], **{k: {} for k in self.KINDS}}

    @classmethod
    def legacy_map(cls) -> "SMap":
        """An empty map of builder 1 (only for re-deriving a store written before audit round 2)."""
        m = cls()
        del m.d["builder"]
        m.d["routing"] = legacy_routing()
        return m

    @property
    def legacy(self) -> bool:
        return int(self.d.get("builder", 1)) < BUILDER

    def __getitem__(self, k: str) -> Any:
        return self.d[k]

    @property
    def routing(self) -> dict[str, Any]:
        """Routing knowledge (documented templates, hosts, id formats): see ``swm2.smap.routes``."""
        return self.d.setdefault("routing", legacy_routing() if self.legacy else new_routing())

    @property
    def obs(self) -> dict[str, dict[str, int]]:
        """Episode -> {"n": observed steps, "max": highest step index}: what every evidence ref must resolve to."""
        return self.d.setdefault("obs", {})

    def relation_status(self, r: dict[str, Any]) -> str:
        """``observed`` (the same value was seen on both sides) or ``hypothesis`` (name / id format only)."""
        return "observed" if r["ev"]["n_for"] > 0 and (r["basis"].get("value_match") or r["basis"].get("same_id")) \
            else "hypothesis"

    def availability_conditions(self) -> dict[str, dict[str, Any]]:
        """Scopes (service / product) seen NOT connected for a whole episode: scope -> counters."""
        return {sc: a for app in self.d["apps"].values() for sc, a in (app.get("avail") or {}).items()
                if a.get("unavailable", 0) > 0}

    def copy(self) -> "SMap":
        return SMap(copy.deepcopy(self.d))

    def to_json(self) -> str:
        return json.dumps(self.d, sort_keys=True, default=str, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "SMap":
        d = json.loads(text)
        if d.get("schema") != SCHEMA:
            raise ValueError(f"not a structural map (schema {d.get('schema')!r})")
        return cls(d)

    # ---------------------------------------------------------------------------------------- derived views
    def ops_of(self, rid: str) -> list[str]:
        return sorted(o for o, x in self.d["operations"].items() if x["resource"] == rid)

    def transitions_of(self, op: str) -> list[tuple[str, dict[str, Any]]]:
        return sorted((k, t) for k, t in self.d["transitions"].items() if t["op"] == op)

    def split_of(self, t: dict[str, Any]) -> tuple[str, dict[str, str], list[str]] | None:
        return explain_split(t["ctx"], t["ev"]["n_for"] + t["ev"]["n_against"])

    def conf(self, t: dict[str, Any]) -> float:
        """Confidence that a transition succeeds *in the state where it is known to work*: for a split transition
        the evidence of its ok-branches (a locked record failing does not make the open case less certain)."""
        sp = self.split_of(t)
        if not sp:
            return confidence(t)
        okv = [v for v, c in sp[1].items() if c == "ok"]
        n_ok = sum(t["ctx"][f"{sp[0]}={v}"].get("ok", 0) for v in okv)
        n_bad = sum(n for v in okv for c, n in t["ctx"][f"{sp[0]}={v}"].items() if c != "ok")
        return laplace(n_ok, n_bad)

    def states(self) -> dict[str, dict[str, Any]]:
        """State nodes: every visited resource, split into ``resource[flag=value]`` where transitions out of it
        behave incompatibly under that flag (behavioural split); incidental differences stay merged."""
        out: dict[str, dict[str, Any]] = {}
        for rid, r in self.d["resources"].items():
            flags: dict[str, set[str]] = {}
            for t in self.d["transitions"].values():
                if t["src"] != rid:
                    continue
                sp = self.split_of(t)
                if sp:
                    flags.setdefault(sp[0], set()).update(sp[1])
            if not flags:
                out[rid] = {"resource": rid, "cond": {}}
            for f, vals in sorted(flags.items()):
                for v in sorted(vals):
                    out[f"{rid}[{f}={v}]"] = {"resource": rid, "cond": {f: v}}
        return out

    def counts(self) -> dict[str, int]:
        c = {k: len(self.d[k]) for k in self.KINDS}
        ops = self.d["operations"].values()
        c.update(states=len(self.states()),
                 operations_observed=sum(1 for o in ops if o["ev"]["n_for"] + o["ev"]["n_against"] > 0),
                 operations_documented_only=sum(1 for o in ops if o["ev"]["n_for"] + o["ev"]["n_against"] == 0),
                 operations_with_params=sum(1 for o in ops if o["params"] or o.get("doc_params")),
                 entity_fields=sum(len(e["fields"]) for e in self.d["entities"].values()),
                 hierarchy_edges=sum(1 for r in self.d["resources"].values() if r.get("parent")),
                 value_flow_edges=sum(len(p.get("sources", {})) for o in ops for p in o["params"].values()),
                 yield_edges=sum(len(o.get("yields", {})) for o in ops),
                 failure_modes=sum(len(o["failures"]) for o in ops),
                 fixes=sum(len(f["fixes"]) for o in ops for f in o["failures"].values()),
                 side_effects=sum(len(t["side_effects"]) for t in self.d["transitions"].values()),
                 split_transitions=sum(1 for t in self.d["transitions"].values() if self.split_of(t)),
                 changes=len(self.d["changes"]), episodes=len(self.d["episodes"]),
                 relations_observed=sum(1 for r in self.d["relations"].values()
                                        if self.relation_status(r) == "observed"),
                 relations_polymorphic=sum(1 for r in self.d["relations"].values() if r.get("via_poly")),
                 availability_conditions=len(self.availability_conditions()),
                 operations_provisional=sum(1 for o in ops if o.get("provisional")),
                 regressions=sum(1 for c in self.d["changes"] if c["kind"] == "transition_regressed")
                 - sum(1 for c in self.d["changes"] if c["kind"] == "regression_reclassified"),
                 argument_failures=sum(t.get("n_arg", 0) for t in self.d["transitions"].values()),
                 availability_failures=sum(t.get("n_avail", 0) for t in self.d["transitions"].values()))
        return c


# ------------------------------------------------------------------------------------------------ learner
class Learner:
    """Folds events into an ``SMap``. One instance per map; ``Session`` holds what is local to an episode."""

    def __init__(self, smap: SMap) -> None:
        self.m = smap
        self.v2 = not smap.legacy and not is_legacy(smap.routing)

    # ---- nodes
    def _app(self, app: str, ref: str, ok: bool = True) -> None:
        a = self.m["apps"].setdefault(app, {"ev": new_ev()})
        touch(a["ev"], ref, self.m.d["clock"], ok)

    def resource(self, rid: str, app: str, *, label: str = "", parent: str | None = None, located: bool = False,
                 implied: bool = False) -> dict:
        r = self.m["resources"].get(rid)
        segs = rid.split("/")
        real = "screen" if located else ("item" if segs[-1].startswith("{id}") else "collection")
        if r is not None and r["kind"] == "prefix" and not implied:
            r["kind"] = real  # a path prefix that turned out to be a resource of its own
        if r is None:
            kind = "prefix" if implied else real
            if parent is None and not located and len(segs) > 2:
                parent = "/".join(segs[:-1])
                self.resource(parent, app, implied=True)
            ent = None
            if not located:
                names = [s for s in segs[1:] if not s.startswith("{id}")]
                ent = f"{app}:{names[-1]}" if names else None
            r = self.m["resources"][rid] = {"app": app, "kind": kind, "label": label or rid, "parent": parent,
                                           "entity": ent, "ev": new_ev()}
        if label and r["label"] == rid:
            r["label"] = label
        return r

    def operation(self, op: str, app: str, rid: str, kind: str, *, read: bool = False, located: bool = False,
                  label: str = "") -> dict:
        o = self.m["operations"].get(op)
        if o is None:
            o = self.m["operations"][op] = {
                "app": app, "resource": rid, "kind": kind, "label": label or op, "read": read, "located": located,
                "purpose": "", "doc_params": {}, "params": {}, "failures": {}, "yields": {}, "creates": {},
                "requires_ops": {}, "avail": {}, "resp_keys": {}, "n_doc": 0, "ev": new_ev()}
            if self.v2:
                o.update(provisional=False, doc_refs=[])
        return o

    def _saw(self, value: str) -> None:
        """The environment returned this id / id-like value: path segments equal to it are ids (hash only)."""
        if self.v2:
            learn_seen(self.m.routing, value)

    def _entity(self, name: str, app: str) -> dict:
        return self.m["entities"].setdefault(name, {"app": app, "fields": {}, "id_field": None, "id_shapes": {},
                                                    "ev": new_ev()})

    def _change(self, kind: str, ref: str, **data: Any) -> None:
        self.m["changes"].append({"kind": kind, "clock": self.m.d["clock"], "ref": ref, **data})

    # ---- the map's own view of a raw step
    def canon(self, e: Event, s: Session | None = None, learn: bool = False) -> Event:
        """Re-derive an event from its raw step against the map's routing knowledge (documented templates, hosts,
        id formats, values seen this episode), in place. Events without ``raw`` (custom adapters) are kept."""
        if e.raw is None:
            return e
        from .adapters import api_event, doc_events, obs_json  # noqa: PLC0415  (adapters imports this module)
        action, args, ok, obs = e.raw
        if e.kind == "doc":
            if learn:
                e.docs = doc_events(obs_json(obs), self.m.routing)
            return e
        e2 = api_event(action, args, ok, obs, routing=self.m.routing, known=(s.known if s is not None else None),
                       learn=learn)
        for f in dataclasses.fields(Event):
            setattr(e, f.name, getattr(e2, f.name))
        return e

    def _fail_class(self, e: Event, s: Session, scope: str) -> str:
        """Why did it fail? ``avail``: the service is not connected / authorised and nothing of it has worked in
        this episode; ``arg``: the content of an argument was rejected (validation / parse / unknown field, or the
        error names a parameter / a value, or the record addressed by a path id is "not found"); ``env``: anything else -- the only class that can be a regression."""
        low = (e.raw_error or e.error).lower()
        if not e.located and AVAIL_RE.search(low) and s.svc.get(scope) != "connected":
            return "avail"
        input_error = "<id>" in e.error or "<value>" in e.error or any(
            len(k.rsplit(".", 1)[-1]) > 2 and k.rsplit(".", 1)[-1].lower() in low for k in e.params)
        missing_record = "not found" in low and any(k.startswith("path.") for k in e.params)  # that id, not the route
        return "arg" if input_error or missing_record or ARG_RE.search(low) else "env"

    def _svc(self, e: Event, s: Session, scope: str, ref: str, fclass: str | None) -> None:
        """Per-episode availability of a service: decided by the first call's outcome ("connected" once any call
        succeeds; "unavailable" when the first call fails with a connectivity / authorisation error)."""
        a = self.m["apps"][e.app].setdefault("avail", {}).setdefault(
            scope, {"connected": 0, "unavailable": 0, "intermittent": 0, "errors": {}, "refs": []})
        st = s.svc.get(scope)
        if e.ok:
            if st is None:
                a["connected"] += 1
                self._avail_seq(a, "c", e.app, scope, ref)
            elif st == "unavailable":  # it did work later in the same episode: not a property of the workspace
                a["unavailable"] -= 1
                a["intermittent"] += 1
                self._avail_seq(a, "i", e.app, scope, ref, flip=True)
            s.svc[scope] = "connected"
        elif fclass == "avail":
            if st is None:
                s.svc[scope] = "unavailable"
                a["unavailable"] += 1
                if len(a["refs"]) < MAX_REFS:
                    a["refs"].append(ref)
                self._avail_seq(a, "u", e.app, scope, ref)
            if e.error in a["errors"] or len(a["errors"]) < MAX_VALUES:
                a["errors"][e.error] = a["errors"].get(e.error, 0) + 1

    def _avail_seq(self, a: dict[str, Any], verdict: str, app: str, scope: str, ref: str, flip: bool = False) -> None:
        """Per-episode availability verdicts of a scope IN ORDER (c connected, u unavailable, i both), and the
        change point: see ``AVAIL_CRITERION``. A later return raises ``availability_restored``."""
        if not self.v2:
            return
        seq = a.get("seq", "")
        seq = (seq[:-1] if flip and seq else seq) + verdict
        a["seq"] = seq[-200:]
        run = len(seq) - len(seq.rstrip("u"))
        before = seq[:len(seq) - run]
        if verdict == "u" and not a.get("changed") and run >= AVAIL_N and len(before) >= AVAIL_N \
                and "u" not in before[-AVAIL_N:]:
            a["changed"] = {"ref": ref, "clock": self.m.d["clock"], "unavailable_run": run}
            self._change("availability_changed", ref, app=app, scope=scope, unavailable_run=run,
                         available_before=len(before) - before.count("u"), criterion=AVAIL_CRITERION)
        elif verdict != "u" and a.get("changed"):
            was = a.pop("changed")
            self._change("availability_restored", ref, app=app, scope=scope, changed_ref=was.get("ref"))

    # ---- re-keying provisional operations when evidence arrives
    def _migrate(self, s: Session | None = None) -> dict[str, str]:
        """Resolve every stored route that holds an undocumented literal again; a route whose name changed (a
        literal now has id evidence: documented, returned as a value, or the position varies) is merged INTO the
        template with its evidence. -> {old operation id: new operation id}."""
        rt = self.m.routing
        if not self.v2 or rt.get("epoch", 0) == rt.get("migrated", 0):
            return {}
        renames: dict[str, str] = {}
        for _ in range(4):  # a merge can complete another template's evidence
            epoch = rt.get("epoch", 0)
            for service in sorted(rt.get("prov") or {}):
                for route in sorted(rt["prov"][service]):
                    rs = reresolve(rt, route, learn=True)
                    if rs.route == route:
                        continue
                    del rt["prov"][service][route]
                    if rs.open:
                        note_open(rt, rs.route)
                    renames.update(self._rekey(route, rs, s))
            if rt.get("epoch", 0) == epoch:
                break
        rt["migrated"] = rt.get("epoch", 0)
        return renames

    def _rekey(self, old: str, rs: Any, s: Session | None) -> dict[str, str]:
        m, new = self.m, rs.route
        app = old.split("/", 1)[0]
        osegs, nsegs = old.split("/")[1:], new.split("/")[1:]
        pmap: dict[str, str] = {}
        added: dict[str, str] = {}
        oi = ni = 0
        for a, b in zip(osegs, nsegs):
            if b.startswith("{id}"):
                if a.startswith("{id}"):
                    pmap[f"path.p{oi}"] = f"path.p{ni}"
                    oi += 1
                else:
                    added[f"path.p{ni}"] = a[:len(a) - len(b) + 4] if len(b) > 4 else a
                ni += 1
        ents = _path_entities(new)

        def pk(k: str) -> str:
            return pmap.get(k, k)
        r_old = m["resources"].pop(old, None)
        r_new = self.resource(new, app)
        if r_old is not None:
            _merge_ev(r_new["ev"], r_old["ev"])
            if r_old["kind"] != "prefix" and r_new["kind"] == "prefix":
                r_new["kind"] = "item" if nsegs[-1].startswith("{id}") else "collection"
            if r_old.get("entity") and (r_new["ev"]["n_for"] == r_old["ev"]["n_for"] or not r_new.get("entity")):
                r_new["entity"] = r_old["entity"]
            if r_old["label"] != old and r_new["label"] == new:
                r_new["label"] = r_old["label"]
        for rid, r in m["resources"].items():
            if r.get("parent") == old:
                r["parent"] = new
        ops: dict[str, str] = {}
        tks: dict[str, str] = {}
        for op_old in sorted(k for k, o in m["operations"].items() if o["resource"] == old and not o["located"]):
            o = m["operations"].pop(op_old)
            op_new = f"{o['kind']}_{new}" if op_old == f"{o['kind']}_{old}" else op_old
            n_ok, n_err = o["ev"]["n_for"], o["ev"]["n_against"]
            o["params"] = {pk(k): v for k, v in o["params"].items()}
            for k, lit in added.items():
                o["params"][k] = {"types": {"str": n_ok + n_err}, "n_ok": n_ok, "n_err": n_err,
                                  "values": ({lit: n_ok} if n_ok and len(lit) <= 24 else {}),
                                  "bad_values": ({lit: n_err} if n_err and len(lit) <= 24 else {}), "sources": {},
                                  "given": n_ok, "missing_err": 0, "allowed": [], "entity": ents.get(k)}
            for k, p_ in o["params"].items():
                if k.startswith("path."):
                    p_["entity"] = ents.get(k, p_.get("entity"))
            o["resource"] = new
            if o["label"] in (op_old, f"{o['kind'].upper()} {old}"):
                o["label"] = f"{o['kind'].upper()} {new}"
            call = o.get("call") or {}
            if "url" in call and "://" in call["url"]:
                scheme, rest = call["url"].split("://", 1)
                call["url"] = f"{scheme}://{rest.split('/', 1)[0]}/" + "/".join(rs.tsegs)
            o["resp_keys"] = {_repattern(k, pk, added): v for k, v in o["resp_keys"].items()}
            o["provisional"] = bool(rs.prov)
            dst = m["operations"].get(op_new)
            if dst is None:
                m["operations"][op_new] = o
            else:
                _merge_op(dst, o)
                dst["provisional"] = bool(rs.prov)
            ops[op_old] = op_new
            for tk_old in sorted(k for k, t in m["transitions"].items() if t["op"] == op_old):
                t = m["transitions"].pop(tk_old)
                names = sorted([pk(k) for k in t["pattern"].split(",") if k] + list(added))
                t.update(src=new if t["src"] == old else t["src"], op=op_new, pattern=",".join(names)[:200])
                t["outcomes"] = {(f"ok->{new}" if k == f"ok->{old}" else k): dict(oc, dst=new if oc["dst"] == old
                                                                                else oc["dst"])
                                 for k, oc in t["outcomes"].items()}
                tk_new = f"{t['src']}|{op_new}|{t['pattern']}"
                cur = m["transitions"].get(tk_new)
                if cur is None:
                    m["transitions"][tk_new] = t
                else:
                    _merge_transition(cur, t)
                tks[tk_old] = tk_new
        for o in m["operations"].values():
            for k in [k for k in o["requires_ops"] if k in ops]:
                o["requires_ops"][ops[k]] = o["requires_ops"].get(ops[k], 0) + o["requires_ops"].pop(k)
            for p_ in o["params"].values():
                for fl in (p_.get("flows") or {}).values():
                    for k in [k for k in fl if k in ops]:
                        fl[ops[k]] = fl.get(ops[k], 0) + fl.pop(k)
        # a path prefix that only existed for the old name
        par = "/".join(old.split("/")[:-1])
        while "/" in par:
            r = m["resources"].get(par)
            if r is None or r["kind"] != "prefix" or r["ev"]["n_for"] + r["ev"]["n_against"] > 0 \
                    or any(x.get("parent") == par for x in m["resources"].values()) \
                    or any(x["resource"] == par for x in m["operations"].values()):
                break
            del m["resources"][par]
            par = "/".join(par.split("/")[:-1])
        log = m.d.setdefault("rekeyed", [])
        for a, b in sorted(ops.items()):
            if len(log) < 500:
                log.append({"from": a, "to": b, "clock": m.d["clock"], "basis": sorted(set(rs.basis))})
        if s is not None:
            s.done = {ops.get(x, x) for x in s.done}
            s.state = new if s.state == old else s.state
            s.values = {v: [(en, f, ops.get(o_, o_)) for en, f, o_ in xs] for v, xs in s.values.items()}
            s.keyc = {v: [(en, f, ops.get(o_, o_)) for en, f, o_ in xs] for v, xs in s.keyc.items()}
            s.pending = {ops.get(k, k): v for k, v in s.pending.items()}
            s.touched = {k: tks.get(v, v) for k, v in s.touched.items()}
        return {**ops, **tks}

    # ---- one event
    def observe(self, e: Event, ref: str, s: Session) -> dict[str, Any]:
        """Fold one event into the map, then re-key the provisional operations for which evidence just arrived."""
        rep = self._observe(e, ref, s)
        ren = self._migrate(s)
        if ren:
            rep["rekeyed"] = ren
            for k in ("op", "tkey"):
                if rep.get(k) in ren:
                    rep[k] = ren[rep[k]]
            e.op = ren.get(e.op, e.op)
        return rep

    def _observe(self, e: Event, ref: str, s: Session) -> dict[str, Any]:
        m = self.m
        m.d["clock"] += 1
        clock = m.d["clock"]
        s.step += 1
        ep, _, idx = str(ref).rpartition(":")
        ob = m.obs.setdefault(ep if ep and idx.isdigit() else str(ref), {"n": 0, "max": -1})
        ob["n"] += 1
        if ep and idx.isdigit():
            ob["max"] = max(ob["max"], int(idx))
        self.canon(e, s, learn=True)
        rep: dict[str, Any] = {"op": e.op, "ok": e.ok}
        if e.skip:
            return rep
        for doc in e.docs:  # documentation the agent read: operations it now knows to exist (not evidence of use)
            self.resource(doc["resource"], doc["app"])
            self.m["apps"].setdefault(doc["app"], {"ev": new_ev()})
            o = self.operation(doc["op"], doc["app"], doc["resource"], doc["kind"], read=doc.get("read", False))
            o["n_doc"] += 1
            if self.v2 and ref not in o.setdefault("doc_refs", []) and len(o["doc_refs"]) < MAX_REFS:
                o["doc_refs"].append(ref)  # the documented basis: an api_search observation that lists the route
            o["purpose"] = o["purpose"] or str(doc.get("purpose", ""))[:160]
            for k, v in (doc.get("params") or {}).items():
                o["doc_params"].setdefault(k, v)
        if e.kind == "doc":
            return rep
        self._app(e.app, ref, e.ok)
        scope = e.scope or e.app
        fclass = None if e.ok else self._fail_class(e, s, scope)
        if not e.located:
            self._svc(e, s, scope, ref, fclass)
            if e.ok and e.raw is not None and e.src:
                learn_root(m.routing, e.app, e.src)
        src = e.src or s.state or f"{e.app}/@start"
        if e.located and not e.op.endswith("@" + src):
            e.op = f"{e.op}@{src}"  # a control is identified together with the view it lives in
        rep["op"] = e.op
        self.resource(src, e.app, located=e.located)
        o = self.operation(e.op, e.app, src, e.kind, read=e.read, located=e.located, label=e.label)
        touch(o["ev"], ref, clock, e.ok)
        if self.v2 and e.raw is not None and not e.located:
            o["provisional"] = bool(e.prov)
            if e.open:
                note_open(m.routing, src)
        if e.call and (e.ok or not o.get("call")):
            o["call"] = e.call
        if e.located and e.call.get("args"):  # the argument NAME this environment uses for the control
            key = next(iter(e.call["args"]))
            app = m["apps"][e.app]
            if app.get("ctl_key") != key:
                app["ctl_key"] = key
                for o2 in m["operations"].values():  # controls known only from being advertised: same name
                    c2 = o2.get("call") or {}
                    if o2["app"] == e.app and o2["located"] and o2["ev"]["n_for"] + o2["ev"]["n_against"] == 0 \
                            and len(c2.get("args") or {}) == 1:
                        c2["args"] = {key: next(iter(c2["args"].values()))}
        # ---- parameters: types, presence, flag values, value sources (the precondition edges)
        ctx: dict[str, Any] = dict(s.flags) if e.located else {}
        touched: set[tuple[str, str]] = set()
        for k, v in sorted(e.params.items()):
            p = o["params"].setdefault(k, {"types": {}, "n_ok": 0, "n_err": 0, "values": {}, "bad_values": {},
                                           "sources": {}, "given": 0, "missing_err": 0, "allowed": [],
                                           "entity": e.path_entities.get(k)})
            ghost = o["params"].pop(f"?.{k.rsplit('.', 1)[-1]}", None)  # first learned from an error message
            if ghost:
                p["missing_err"] += ghost["missing_err"]
                p["allowed"] = sorted(set(p["allowed"]) | set(ghost["allowed"]))
            p["types"][type_name(v)] = p["types"].get(type_name(v), 0) + 1
            p["n_ok" if e.ok else "n_err"] += 1
            sv = str(v)
            if is_flag(k, v) or (k.startswith("path.") and len(sv) <= 24):
                tgt = p["values"] if e.ok else p["bad_values"]
                if sv in tgt or len(tgt) < MAX_VALUES:
                    tgt[sv] = tgt.get(sv, 0) + 1
            if is_flag(k, v):
                ctx[f"arg:{k}"] = v
            if e.ok and sv not in s.values and sv in s.keyc and not isinstance(v, bool):
                self._key_used(sv, s)  # a field of an id-less entity is used as a key: that is its identifier
            srcs = s.values.get(sv) or []
            if srcs and not isinstance(v, bool):
                if e.ok:
                    for key in sorted({f"{en}.{f}" for en, f, _ in srcs}):
                        p["sources"][key] = p["sources"].get(key, 0) + 1
                    if self.v2:  # WHICH operation returned the value (the planner binds to observed producers only)
                        for en, f, op2 in sorted(set(srcs)):
                            fl = p.setdefault("flows", {}).setdefault(f"{en}.{f}", {})
                            if op2 != e.op and (op2 in fl or len(fl) < MAX_VALUES):
                                fl[op2] = fl.get(op2, 0) + 1
                for en, _, _ in srcs:
                    rec = s.records.get((en, sv))
                    if rec is not None:
                        touched.add((en, sv))
                        for fk, fv in rec.items():
                            if is_flag(fk, fv):
                                ctx.setdefault(fk, fv)
            elif e.ok and not is_flag(k, v):
                p["given"] += 1
        rep["ctx"] = ctx
        # ---- transition edge
        pattern = ",".join(sorted(e.params))[:200]
        tkey = f"{src}|{e.op}|{pattern}"
        dst = (e.dst or src) if e.ok else src
        t = m["transitions"].setdefault(tkey, {"src": src, "op": e.op, "pattern": pattern, "outcomes": {}, "ctx": {},
                                               "recent": "", "side_effects": {}, "history": [], "regressed": False,
                                               "ctx_drop": [], "n_arg": 0, "n_avail": 0,
                                               "ev": new_ev()})
        cls = "ok" if e.ok else f"err:{e.error}"
        okey = f"ok->{dst}" if e.ok else cls
        was_ok = t["recent"][-3:]
        sp0 = m.split_of(t)
        branch = t["ctx"].get(f"{sp0[0]}={ctx[sp0[0]]}", {}) if sp0 and sp0[0] in ctx else None
        oc = t["outcomes"].setdefault(okey, {"n": 0, "ok": e.ok, "dst": dst, "error": e.error, "refs": []})
        oc["n"] += 1
        if fclass:
            oc["class"] = fclass
        if len(oc["refs"]) < MAX_REFS:
            oc["refs"].append(ref)
        before = {"n_ok": t["ev"]["n_for"], "n_err": t["ev"]["n_against"], "confidence": m.conf(t),
                  "version": t["ev"]["version"]}
        for fk, fv in ctx.items():
            if fk in t["ctx_drop"] or fclass == "avail":  # "not connected" says nothing about the record's state
                continue
            if f"{fk}={fv}" not in t["ctx"] and sum(1 for x in t["ctx"] if x.startswith(fk + "=")) >= MAX_VALUES:
                for x in [x for x in t["ctx"] if x.startswith(fk + "=")]:  # too many values: not a state flag
                    del t["ctx"][x]
                t["ctx_drop"].append(fk)
                continue
            c = t["ctx"].setdefault(f"{fk}={fv}", {})
            c[cls] = c.get(cls, 0) + 1
        touch(t["ev"], ref, clock, e.ok)
        if fclass == "arg":
            t["n_arg"] = t.get("n_arg", 0) + 1
        elif fclass == "avail":
            t["n_avail"] = t.get("n_avail", 0) + 1
            sv2 = o["avail"].setdefault("svc", {"scope": scope, "unavailable": 0})
            sv2["unavailable"] += 1
        else:  # successes and environment-class failures are what "recently" means for an edge
            t["recent"] = (t["recent"] + ("1" if e.ok else "0"))[-RECENT:]
        rep.update(tkey=tkey, okey=okey, src=src, dst=dst)
        if fclass:
            rep["failure_class"] = fclass
        if branch is not None:  # the state is split: judge the failure against its own branch
            stable = branch.get("ok", 0) >= 2 and branch.get("ok", 0) == sum(branch.values()) - 1
        else:
            stable = len(was_ok) >= 2 and "0" not in was_ok and m.split_of(t) is None
        sig = arg_sig(e.params)
        if not e.ok and stable and fclass == "env":
            # it used to succeed with this arg pattern; no observable flag, no argument content and no missing
            # connection explains the failure: contradiction (a change of the environment until shown otherwise)
            t["history"].append(before)
            t["ev"]["version"] += 1
            t["regressed"] = True
            t["reg"] = {"sig": sig, "ref": ref, "episodes": [s.episode]}
            self._change("transition_regressed", ref, transition=tkey, error=e.error, before=before,
                         after={"confidence": m.conf(t)})
            rep["contradiction"] = True
        elif not e.ok and stable:
            # NOT a regression: recorded as a failure mode of the argument pattern / an availability condition
            rc = m.d.setdefault("reclassified", {"argument": 0, "availability": 0})
            rc["argument" if fclass == "arg" else "availability"] += 1
        elif not e.ok and fclass == "env" and t["regressed"]:
            eps = t.setdefault("reg", {}).setdefault("episodes", [])
            if s.episode not in eps and len(eps) < MAX_REFS:
                eps.append(s.episode)
                if len(eps) == 2:  # still failing in another episode / context: a persistent change
                    self._change("regression_confirmed", ref, transition=tkey, error=e.error)
        elif e.ok and t["regressed"]:
            reg = t.pop("reg", None) or {}
            t["history"].append(before)
            t["ev"]["version"] += 1
            t["regressed"] = False
            if reg.get("sig") in (None, sig):  # the very same call works again: the environment recovered
                self._change("transition_recovered", ref, transition=tkey, before=before)
            else:  # the same operation + argument names work with other values: it was the argument, not a change
                t["n_arg"] = t.get("n_arg", 0) + 1
                t["recent"] = t["recent"].replace("0", "")
                self._change("regression_reclassified", ref, transition=tkey, regressed_ref=reg.get("ref"),
                             reason="same operation and argument names succeed with different values")
        if self.v2:
            self._schema_args(e, o, t, tkey, ref, s, sig, fclass, before, rep)
        r_dst = self.resource(dst, e.app, label=e.dst_label, located=e.located,
                              parent=src if (e.located and dst != src) else None)
        if (e.ok or e.located) and dst != src:
            for pd in s.pending.values():
                pd["moved"] = True
            s.done = {x for x in s.done if "@" not in x}  # what was done on a view does not outlive leaving it
        if e.ok:
            s.done.add(e.op)
        if e.ok:
            touch(r_dst["ev"], ref, clock, True)
            if e.records and (e.located or r_dst["ev"]["n_for"] == 1):
                r_dst["entity"] = e.records[0][0]  # what its responses actually hold beats the name guess
            self._ok(e, o, t, tkey, ref, s, touched, ctx)
        else:
            touch(m["resources"][src]["ev"], ref, clock, False)
            self._fail(e, o, ref, s, ctx, fclass or "env")
        # ---- controls the reached view advertises (GUI): operations known before they are used, + availability
        if e.controls:
            seen = set()
            ctl_key = m["apps"][e.app].get("ctl_key") or "control"
            for c in e.controls:
                cid = f"{c['op']}@{dst}"
                cop = self.operation(cid, e.app, dst, c.get("kind", "click"), located=True,
                                     label=str(c.get("label", "")), read=bool(c.get("read")))
                cop["purpose"] = cop["purpose"] or str(c.get("label", ""))[:160]
                cop.setdefault("call", {"tool": cop["kind"], "args": {ctl_key: c["op"].split(":", 1)[-1]}})
                for pn in c.get("params") or []:
                    cop["doc_params"].setdefault(str(pn), {"type": None, "required": True, "in": "arg"})
                seen.add(cid)
            flags = {k: v for k, v in (e.records[0][1] if e.records else {}).items() if is_flag(k, v)}
            for opid in m.ops_of(dst):
                if not m["operations"][opid]["located"]:
                    continue
                avd = m["operations"][opid]["avail"]
                cls2 = "present" if opid in seen else "absent"
                avd["n"] = avd.get("n", 0) + 1
                avd[cls2] = avd.get(cls2, 0) + 1
                av = avd.setdefault("ctx", {})
                for fk, fv in flags.items():
                    c2 = av.setdefault(f"{fk}={fv}", {})
                    c2[cls2] = c2.get(cls2, 0) + 1
        if e.ok or e.located:
            s.state = dst
            if e.located:
                s.flags = {k: v for k, v in (e.records[0][1] if e.records else {}).items() if is_flag(k, v)}
        return rep

    def _schema_args(self, e: Event, o: dict, t: dict, tkey: str, ref: str, s: Session, sig: str,
                     fclass: str | None, before: dict[str, Any], rep: dict[str, Any]) -> None:
        """An argument-class failure is a failure mode of the CALL -- unless the same argument names used to be
        accepted and are now rejected as unknown, repeatedly: then the environment's schema changed
        (``SCHEMA_ARG_CRITERION``). A later success of the pattern withdraws the flag."""
        if e.ok:
            oks = t.setdefault("ok_sigs", [])
            if sig not in oks and len(oks) < 16:
                oks.append(sig)
            t.pop("sch_fail", None)
            if t.pop("schema_flag", None):
                self._change("schema_restored", ref, operation=e.op, transition=tkey)
            return
        if fclass != "arg" or t["ev"]["n_for"] < SCHEMA_MIN_OK:
            return
        low = (e.raw_error or e.error).lower()
        named = sorted(k.rsplit(".", 1)[-1] for k in e.params
                       if len(k.rsplit(".", 1)[-1]) >= 2 and o["params"][k]["n_ok"] >= SCHEMA_MIN_OK
                       and re.search(rf"(?<![a-z0-9_]){re.escape(k.rsplit('.', 1)[-1].lower())}(?![a-z0-9_])", low))
        identical = sig in t.get("ok_sigs", [])
        if not ((SCHEMA_RE.search(low) and named) or (identical and e.read)):
            return
        sf = t.setdefault("sch_fail", {"episodes": [], "sigs": [], "n": 0, "identical": 0})
        sf["n"] += 1
        sf["identical"] += int(identical)
        for key, val in (("episodes", s.episode), ("sigs", sig)):
            if val not in sf[key] and len(sf[key]) < MAX_REFS:
                sf[key].append(val)
        if not t.get("schema_flag") and len(sf["episodes"]) >= SCHEMA_EPISODES and (len(sf["sigs"]) >= 2
                                                                                 or sf["identical"]):
            t["schema_flag"] = True
            t["history"].append(before)
            t["ev"]["version"] += 1
            t["regressed"] = True
            self._change("schema_changed", ref, operation=e.op, transition=tkey, basis="arguments", arguments=named,
                         error=e.error, episodes=len(sf["episodes"]), identical_call=bool(sf["identical"]),
                         criterion=SCHEMA_ARG_CRITERION)
            rep["contradiction"] = True

    def _resp_drift(self, e: Event, o: dict, t: dict, ref: str, s: Session, all_fl: list[dict[str, Any]]) -> None:
        """Response schema drift (``SCHEMA_RESP_CRITERION``): consistent loss / gain of a field, never a field
        that is merely optional."""
        have_any = set().union(*map(set, all_fl))
        have_all = set(all_fl[0]).intersection(*map(set, all_fl[1:]))
        asig = t["pattern"] + "#" + ";".join(f"{k}={v}" for k, v in sorted(e.params.items())
                                             if not k.startswith("path.") and not is_id_value(k, v))[:300]
        sch = o["resp_keys"].get(asig)
        if sch is None:
            if len(o["resp_keys"]) >= 6:
                return
            sch = o["resp_keys"][asig] = {"n": 0, "keys": {}, "miss": {}, "new": {}}
        miss, new = sch.setdefault("miss", {}), sch.setdefault("new", {})
        if sch["n"] and not have_any & set(sch["keys"]):
            return  # nothing in common: another record type, not a drift

        def pend(d: dict, k: str) -> dict:
            x = d.setdefault(k, {"base": sch["n"], "n": 0, "eps": [], "raised": False})
            x["n"] += 1
            if s.episode not in x["eps"] and len(x["eps"]) < MAX_REFS:
                x["eps"].append(s.episode)
            return x
        gone, added, back = [], [], []
        pending = set(miss) | set(new)
        sometimes = sum(1 for k, n in sch["keys"].items() if k not in pending and 0 < n < sch["n"])
        stable = sometimes <= RESP_OPTIONAL * max(1, len(sch["keys"]))  # else: records of this shape are sparse
        for k in sorted(sch["keys"]):
            if k in have_any:
                if (miss.pop(k, None) or {}).get("raised"):  # it is back: an optional field after all
                    back.append(k)
            elif k in miss or (sch["n"] >= RESP_PRIOR and sch["keys"][k] == sch["n"]):
                x = pend(miss, k)
                if not x["raised"] and stable and x["n"] >= RESP_RUN and len(x["eps"]) >= 2:
                    x["raised"] = True
                    gone.append(k)
        for k in sorted(new):
            if k not in have_any and new.pop(k).get("raised"):  # seen for a while, then absent again: optional
                back.append(k)
        for k in sorted(have_all):
            if k in new or (k not in sch["keys"] and sch["n"] >= RESP_PRIOR):
                x = pend(new, k)
                if not x["raised"] and stable and x["n"] >= RESP_RUN and len(x["eps"]) >= 2:
                    x["raised"] = True
                    added.append(k)
        if back:
            self._change("schema_change_withdrawn", ref, operation=e.op, fields=back[:10],
                         reason="the field returned / disappeared again: optional, not a schema change")
        if gone or added:
            o["ev"]["version"] += 1
            ent = e.records[0][0]
            en0 = self._entity(ent, e.app)
            for k in gone:
                f = en0["fields"].get(k)
                if f is not None:
                    f["against"] += 1
            en0["ev"]["n_against"] += 1 if gone else 0
            self._change("schema_changed", ref, operation=e.op, entity=ent, basis="response", missing=gone[:10],
                         added=added[:10], criterion=SCHEMA_RESP_CRITERION)
        sch["n"] += 1
        for k in have_any:
            sch["keys"][k] = sch["keys"].get(k, 0) + 1

    def _key_used(self, sv: str, s: Session) -> None:
        for en_name, k2, op2 in s.keyc.get(sv, []):
            en2 = self.m["entities"].get(en_name)
            if en2 is None or en2["id_field"] not in (None, k2):
                continue
            ku = en2.setdefault("key_use", {})
            ku[k2] = ku.get(k2, 0) + 1
            if ku[k2] >= MIN_KEY_USE:
                en2["id_field"] = k2
                o2 = self.m["operations"].get(op2)
                if o2 is not None:
                    o2["yields"][f"{en_name}.{k2}"] = o2["yields"].get(f"{en_name}.{k2}", 0) + 1
                s.values.setdefault(sv, []).append((en_name, k2, op2))

    # ---- entity typing helpers
    def _pick_id(self, ent: str, fl: dict[str, Any], path_ids: set[str], located: bool,
                 all_fl: list[dict[str, Any]]) -> str | None:
        """The identifier field of an entity type, from a record: ``id``; the field named after the type
        (``envelopeId``; preferred when ``id`` evidently is the parent's, i.e. equals a path id); ``uuid`` /
        ``uri``-like keys; otherwise an id-like key only if a listing shows it distinct in every record (a foreign
        key such as ``bot_id`` repeats). Screens keep the first id-like field (their fields describe one record)."""
        top = [k for k, v in fl.items() if "." not in k and not isinstance(v, (dict, list)) and v is not None]
        stem = _norm(re.split(r"[.:/#]", ent)[-1]).rstrip("s")
        generic = next((k for k in ("id", "Id", "ID") if k in top), None)
        stemk = next((k for k in top if stem and _norm(k) == stem + "id"), None)
        if generic and stemk and str(fl[generic]) in path_ids:
            return stemk
        if generic or stemk:
            return generic or stemk
        strong = next((k for k in top if k.lower() in _STRONG_ID), None)
        if strong:
            return strong
        ids = [k for k in top if is_id_key(k)]
        if located:
            old = ent.split(":")[-1].lower().rstrip("s")
            return next((k for k in ids if old and k.lower().startswith(old)), None) or (ids[0] if ids else None)
        if len(all_fl) >= 2:
            for k in sorted(ids, key=lambda k: (not (stem and _norm(k).startswith(stem)), ids.index(k))):
                vals = [str(r.get(k)) for r in all_fl if r.get(k) not in (None, "")]
                if len(vals) == len(all_fl) and len(set(vals)) == len(vals):
                    return k
        return None

    @staticmethod
    def _id_key(en: dict[str, Any], fl: dict[str, Any]) -> str | None:
        """The key holding this record's id: the entity's id field, tolerant of case / separator differences
        between endpoints (``Id`` in a read, ``id`` in the answer of a create)."""
        idf = en["id_field"]
        if idf is None or idf in fl:
            return idf
        n = _norm(idf)
        return next((k for k in fl if "." not in k and _norm(k) == n), None)

    def _match_entity(self, app: str, name: str, docs: bool = False) -> str | None:
        st = str(name).lower().rstrip("s")
        for en_name, en in sorted(self.m["entities"].items()):
            if en["app"] == app and not en.get("poly") and en_name.split(":", 1)[-1].lower().rstrip("s") == st:
                return en_name
        if docs:
            for lit in sorted(doc_literals(self.m.routing, app)):
                if lit.lower().rstrip("s") == st:
                    return f"{app}:{lit}"
        return None

    def _retype(self, e: Event, o: dict, ent: str, fl: dict[str, Any]) -> tuple[str, str | None]:
        """Type a returned record by ITS OWN evidence when the endpoint is not tied to one type (a query / search
        endpoint): a discriminator field, the object named in the query argument, the id prefix, or the field set.
        -> (entity, basis | None)."""
        if e.located or e.raw is None:
            return ent, None
        app = e.app
        if not e.read:
            # an action segment right after a collection (``messages/send``) answering with a record of that
            # collection: typed as the collection's entity when the record's fields are (a subset of) its schema
            segs = (e.src or "").split("/")
            parent = f"{app}:{segs[-2]}" if len(segs) >= 3 and not segs[-1].startswith("{id}") \
                and not segs[-2].startswith("{id}") else None
            pe = self.m["entities"].get(parent or "")
            if pe and not pe.get("poly") and parent != ent and pe["id_field"]:
                have = {_norm(k) for k in pe["fields"]}
                keys = {_norm(k) for k in fl if "." not in k}
                if _norm(pe["id_field"]) in keys and len(keys & have) >= max(2, 0.6 * len(keys)):
                    return parent, "action"
            return ent, None
        for k in _DISCRIMINATORS:
            v = fl.get(k)
            generic = k in ("type", "object", "kind")
            if isinstance(v, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", v) and (not generic or o.get("poly")):
                cand = self._match_entity(app, v, docs=not generic)
                if cand and cand != ent:
                    return cand, f"discriminator:{k}"
        for k, v in sorted(e.params.items()) if self.v2 else ():
            if not isinstance(v, str) or k.startswith("path."):
                continue
            name = query_object(v, select=True)  # the OUTERMOST from of a select (quotes / parentheses respected)
            if name:
                return (self._match_entity(app, name, docs=True) or f"{app}:{name}"), f"query:{k}"
            if _TYPE_ARG.search(k) and re.fullmatch(r"[A-Za-z]+", v):
                cand = self._match_entity(app, v, docs=True)
                if cand and cand != ent:
                    return cand, f"query:{k}"
            name = query_object(v, select=False)
            if name:
                cand = self._match_entity(app, name, docs=True)
                if cand and cand != ent:
                    return cand, f"query:{k}"
        for k, v in sorted(e.params.items()) if not self.v2 else ():
            if not isinstance(v, str) or k.startswith("path."):
                continue
            mm = _SELECT_FROM.search(v)
            if mm:
                return (self._match_entity(app, mm.group(1), docs=True) or f"{app}:{mm.group(1)}"), f"query:{k}"
            if _TYPE_ARG.search(k) and re.fullmatch(r"[A-Za-z]+", v):
                cand = self._match_entity(app, v, docs=True)
                if cand and cand != ent:
                    return cand, f"query:{k}"
            mm = _FROM.search(v)
            if mm:
                cand = self._match_entity(app, mm.group(1), docs=True)
                if cand and cand != ent:
                    return cand, f"query:{k}"
        if not o.get("poly"):
            return ent, None
        others = {n: x for n, x in self.m["entities"].items() if x["app"] == app and not x.get("poly") and n != ent}
        rid = next((str(fl[k]) for k in ("id", "Id", "ID") if fl.get(k) not in (None, "")), "")
        pfx = id_prefix(rid)
        if pfx:
            hits = sorted(n for n, x in others.items() if x.get("id_pfx", {}).get(pfx, 0) >= 2)
            if len(hits) == 1:
                return hits[0], "id_prefix"
        keys = {k for k in fl if "." not in k}
        if len(keys) >= 3:
            sims = sorted(((len(keys & set(x["fields"])) / max(1, len(keys | set(x["fields"]))), n)
                           for n, x in others.items() if x["fields"]), reverse=True)
            if sims and sims[0][0] >= 0.6 and (len(sims) == 1 or sims[0][0] - sims[1][0] >= 0.15):
                return sims[0][1], "schema"
        return ent, None

    def _ok(self, e: Event, o: dict, t: dict, tkey: str, ref: str, s: Session, touched: set[tuple[str, str]],
            ctx: dict[str, Any]) -> None:
        m, clock = self.m, self.m.d["clock"]
        # a retry that now works resolves the pending failure of this operation: record what changed (the fix)
        pend = s.pending.pop(e.op, None)
        if pend is not None:
            added = sorted(set(e.params) - set(pend["params"]))
            removed = sorted(set(pend["params"]) - set(e.params))
            changed = sorted(k for k in set(e.params) & set(pend["params"]) if e.params[k] != pend["params"][k])
            parts = ([f"add {', '.join(added)}"] if added else []) + ([f"drop {', '.join(removed)}"] if removed else [])
            for k in changed:
                v = e.params[k]
                listed = str(v) in o["params"][k]["allowed"] or isinstance(v, bool)
                parts.append(f"other record for {k}" if is_id_value(k, v) else
                             f"change {k}" + (f" to {v!r}" if listed else ""))
            host = _host(e)
            if host and pend.get("host") and host != pend["host"]:
                parts.insert(0, f"use host {host}")  # the call that failed went to another host
            flags = sorted(f"{k}={v}" for k, v in ctx.items() if pend["ctx"].get(k, v) != v)
            if not parts and (flags or pend["moved"]):
                parts = ["different state" + (f" ({', '.join(flags[:3])})" if flags else " (another record)")]
            elif not parts and pend["since"]:
                parts = ["first do " + ", ".join(pend["since"][:3])]
                for op2 in pend["since"][:3]:
                    o["requires_ops"][op2] = o["requires_ops"].get(op2, 0) + 1
            fx = o["failures"][pend["error"]]["fixes"]
            desc = "; ".join(parts) or "retry unchanged"
            fx[desc] = fx.get(desc, 0) + 1
        for p in s.pending.values():
            if not e.read and e.op not in p["since"]:
                p["since"].append(e.op)
        # ---- entity schemas, yielded values, relations, side effects of earlier writes
        yielded: set[str] = set()
        new_ids = 0
        created: str | None = None
        echo = {str(v) for v in e.params.values() if not isinstance(v, (dict, list))}
        path_ids = {str(v) for k, v in e.params.items() if k.startswith("path.")} | set(e.prov)  # (+ possible ids)
        all_fl = [flat(r) for _, r, _ in e.records[:50]]
        for (ent0, _rec, path), fl in zip(e.records[:50], all_fl):
            ent, basis = self._retype(e, o, ent0, fl)
            poly = basis not in (None, "action") and ent != ent0
            en = self._entity(ent, e.app)
            touch(en["ev"], ref, clock, True)
            if en["id_field"] is None:
                en["id_field"] = self._pick_id(ent, fl, path_ids, e.located,
                                               all_fl if not poly and len({x[0] for x in e.records[:50]}) == 1 else [fl])
            idk = self._id_key(en, fl)
            cf = en["id_field"]
            if idk and str(fl.get(idk)) in path_ids:  # that id is the parent's (it is in the path): the record's
                stem = _norm(re.split(r"[.:/#]", ent)[-1]).rstrip("s")  # own id is the field named after its type
                alt = next((k for k in fl if "." not in k and stem and _norm(k) == stem + "id" and k != idk), None)
                idk = alt or idk
            rid_v = str(fl.get(idk, "")) if idk else ""
            if poly:  # the endpoint returns many types: keep it as a union node, attach facts to the real type
                o["poly"] = True
                ty = o.setdefault("typed", {})
                ty[basis.split(":")[0]] = ty.get(basis.split(":")[0], 0) + 1
                un = self._entity(ent0, e.app)
                un["poly"] = True
                touch(un["ev"], ref, clock, True)
                mem = un.setdefault("members", {})
                mem[ent] = mem.get(ent, 0) + 1
                en["via_poly"] = en.get("via_poly", 0) + 1
                if un["id_field"] is None and cf:
                    un["id_field"] = cf
            for k, v in fl.items():
                f = en["fields"].setdefault(k, {"types": {}, "n": 0, "values": {}, "shapes": {}, "against": 0})
                f["n"] += 1
                f["types"][type_name(v)] = f["types"].get(type_name(v), 0) + 1
                if is_flag(k, v) and (str(v) in f["values"] or len(f["values"]) < MAX_VALUES):
                    f["values"][str(v)] = f["values"].get(str(v), 0) + 1
                own = k == idk and not isinstance(v, (dict, list, bool)) and v not in (None, "")
                if own or is_id_value(k, v):
                    sh = id_shape(str(v))
                    if sh in f["shapes"] or len(f["shapes"]) < 4:
                        f["shapes"][sh] = f["shapes"].get(sh, 0) + 1
                    sv = str(v)
                    if own:
                        en["id_shapes"][sh] = en["id_shapes"].get(sh, 0) + 1
                        pfx = id_prefix(sv)
                        if pfx and (pfx in en.setdefault("id_pfx", {}) or len(en["id_pfx"]) < MAX_VALUES):
                            en["id_pfx"][pfx] = en["id_pfx"].get(pfx, 0) + 1
                        if e.raw is not None:
                            learn_id_value(m.routing, e.app, sv)
                        if sv not in s.values and not e.read:
                            new_ids += 1
                            created = created or ent
                        for b_ent, b_f, b_op in s.values.get(sv, []):  # the same record id under another entity type
                            if b_ent != ent and b_f == m["entities"][b_ent]["id_field"]:
                                vp = poly or bool((m["operations"].get(b_op) or {}).get("poly"))
                                self._relate(ent, cf, b_ent, "same_id", ref, vp)
                                self._relate(b_ent, b_f, ent, "same_id", ref, vp)
                        for a_ent, a_f in s.weak.get(sv, []):  # seen earlier as a field of another entity
                            self._relate(a_ent, a_f, ent, "value_match", ref, poly)
                        s.values.setdefault(sv, []).append((ent, cf, e.op))
                        self._saw(sv)
                        tail = sv.rstrip("/").rsplit("/", 1)[-1] if "://" in sv else sv
                        if tail and tail != sv:  # a self link: its last path segment is what calls put in the path
                            s.values.setdefault(tail, []).append((ent, cf, e.op))
                            self._saw(tail)
                        if sv not in echo and tail not in echo:  # an id it was given and echoes back is not a source of ids
                            yielded.add(f"{ent}.{cf}")
                            if poly:
                                yielded.add(f"{ent0}.{m['entities'][ent0]['id_field']}")
                                yw = o.setdefault("yields_when", {}).setdefault(f"{ent}.{cf}", {"basis": basis, "n": 0})
                                yw["n"] += 1
                    elif k != cf:  # (the parent's id under the entity's own id name is not a reference field)
                        for b_ent, b_f, b_op in s.values.get(sv, []):
                            if b_ent != ent and b_f == m["entities"][b_ent]["id_field"]:
                                self._relate(ent, k, b_ent, "value_match", ref,
                                             poly or bool((m["operations"].get(b_op) or {}).get("poly")))
                        if (ent, k) not in s.weak.setdefault(sv, []):
                            s.weak[sv].append((ent, k))
                        self._saw(sv)
                        self._name_relation(ent, k, e.app, sh)
            if not idk and not e.located and len(s.keyc) < 4000:
                for k, v in fl.items():  # no identifier yet: a later call that uses one of these values names it
                    sv = str(v)
                    if "." in k or isinstance(v, (dict, list, bool)) or v is None or not (4 <= len(sv) <= 64) \
                            or re.search(r"\s", sv) or not re.search(r"\d", sv) or _DATEISH.match(sv):
                        continue
                    self._saw(sv)
                    kc = s.keyc.setdefault(sv, [])
                    if len(kc) < 4 and (ent, k, e.op) not in kc:
                        kc.append((ent, k, e.op))
            if rid_v:
                key = (ent, rid_v)
                old = s.records.get(key)
                w = s.touched.get(key)
                if not e.read and (key in touched or (e.located and ent == t["src"])):
                    w = tkey  # a write's own response shows its effect on the record it addressed
                if old is not None and w:
                    for k in sorted(set(old) & set(fl)):
                        if old[k] != fl[k] and not isinstance(fl[k], (dict, list)):
                            d = f"{ent}.{k}: {old[k]}->{fl[k]}" if is_flag(k, fl[k]) and is_flag(k, old[k]) \
                                else f"{ent}.{k} changed"
                            se = m["transitions"][w]["side_effects"]
                            se[d] = se.get(d, 0) + 1
                    s.touched.pop(key, None)
                s.records[key] = fl
                if not e.read:
                    touched.add(key)
        for y in sorted(yielded):
            o["yields"][y] = o["yields"].get(y, 0) + 1
        if new_ids and not e.read and e.records and created:
            o["creates"][created] = o["creates"].get(created, 0) + 1
        if not e.read:
            for key in touched:
                s.touched[key] = tkey
        # ---- response schema drift
        if e.records and self.v2:
            self._resp_drift(e, o, t, ref, s, all_fl)
        elif e.records:
            keys = set(all_fl[0])
            asig = t["pattern"] + "#" + ";".join(f"{k}={v}" for k, v in sorted(e.params.items())
                                                 if not k.startswith("path.") and not is_id_value(k, v))[:300]
            sch = o["resp_keys"].get(asig)
            if sch is None:
                if len(o["resp_keys"]) >= 6:
                    return
                sch = o["resp_keys"][asig] = {"n": 0, "keys": {}}
            if sch["n"] >= 3 and keys & set(sch["keys"]):  # nothing in common: another record type, not a drift
                gone = sorted(k for k, n in sch["keys"].items() if n == sch["n"] and k not in keys)
                if gone:
                    o["ev"]["version"] += 1
                    ent = e.records[0][0]
                    en0 = self._entity(ent, e.app)
                    for k in gone:
                        f = en0["fields"].get(k)
                        if f is not None:
                            f["against"] += 1
                    en0["ev"]["n_against"] += 1
                    self._change("schema_changed", ref, operation=e.op, entity=ent, missing=gone[:10])
            sch["n"] += 1
            for k in keys:
                sch["keys"][k] = sch["keys"].get(k, 0) + 1

    def _fail(self, e: Event, o: dict, ref: str, s: Session, ctx: dict[str, Any], fclass: str = "env") -> None:
        f = o["failures"].setdefault(e.error, {"n": 0, "refs": [], "fixes": {}, "mentions": []})
        f["n"] += 1
        f["class"] = fclass  # arg: a failure mode of the argument pattern; avail: an availability condition
        if len(f["refs"]) < MAX_REFS:
            f["refs"].append(ref)
        low = e.raw_error.lower()
        names = {k.rsplit(".", 1)[-1]: k for k in [f"doc.{d}" for d in o["doc_params"]] + list(o["params"])}
        for short, full in sorted(names.items()):
            if len(short) >= 2 and re.search(rf"(?<![a-z0-9_]){re.escape(short.lower())}(?![a-z0-9_])", low):
                if short not in f["mentions"]:
                    f["mentions"].append(short)
                p = o["params"].get(full)
                if full not in e.params:
                    if p is None:  # a parameter the agent never sent, named by the error: learned from the error
                        p = o["params"].setdefault(f"?.{short}", {"types": {}, "n_ok": 0, "n_err": 0, "values": {},
                                                                  "bad_values": {}, "sources": {}, "given": 0,
                                                                  "missing_err": 0, "allowed": [], "entity": None})
                    p["missing_err"] += 1
                mm = re.search(r"(?:one of|allowed(?: values)?|expected|valid values)[^\[:]*[:\[]\s*([^\].]+)", e.error)
                if mm and p is not None:
                    vals = [v.strip(" '\"") for v in re.split(r"[,|]", mm.group(1)) if v.strip(" '\"")]
                    p["allowed"] = sorted(set(p["allowed"]) | set(vals[:12]))
        s.pending[e.op] = {"params": dict(e.params), "error": e.error, "since": [], "ctx": dict(ctx), "moved": False,
                           "host": _host(e)}

    def _relate(self, a_ent: str, a_field: str, b_ent: str, basis: str, ref: str, via_poly: bool = False) -> None:
        if a_ent == b_ent:
            return
        r = self.m["relations"].setdefault(f"{a_ent}.{a_field}->{b_ent}",
                                           {"src": a_ent, "field": a_field, "dst": b_ent, "basis": {}, "ev": new_ev()})
        r["basis"][basis] = r["basis"].get(basis, 0) + 1
        if via_poly:  # one side was typed by a polymorphic endpoint's own evidence (not by the route)
            r["via_poly"] = r.get("via_poly", 0) + 1
        if basis in ("value_match", "same_id"):
            touch(r["ev"], ref, self.m.d["clock"], True)

    def _name_relation(self, ent: str, field: str, app: str, shape: str) -> None:
        """Hypothesised relation (no evidence count -> status ``hypothesis``, never used by the planner as known):
        the field is named after another entity type of the app, or its id format equals that entity's (prefixed)
        id format."""
        stem = re.sub(r"(_id|Id|ID|_ids)$", "", field.rsplit(".", 1)[-1]).lower().rstrip("s")
        for b, be in self.m["entities"].items():
            if b == ent or be["app"] != app or be.get("poly"):
                continue
            bn = b.split(":")[-1].lower().rstrip("s")
            key = f"{ent}.{field}->{b}"
            if stem and stem == bn:
                basis = "name"
            elif shape in be["id_shapes"] and re.match(r"^[A-Za-z]{1,4}[_\-:.]", shape):
                basis = "id_format"
            else:
                continue
            r = self.m["relations"].setdefault(key, {"src": ent, "field": field, "dst": b, "basis": {},
                                                     "ev": new_ev()})
            r["basis"][basis] = r["basis"].get(basis, 0) + 1


def _norm(k: Any) -> str:
    return re.sub(r"[_\-]", "", str(k)).lower()


_QWORD = re.compile(r"[A-Za-z_][A-Za-z0-9_$.]*")


def query_tokens(text: str) -> list[tuple[str, int]]:
    """Words and punctuation of a query string with their parenthesis depth; quoted strings ('..', "..", `..`,
    with backslash or doubled-quote escapes) are skipped whole, so a keyword inside a literal is not a keyword."""
    out: list[tuple[str, int]] = []
    i, n, depth = 0, len(text), 0
    while i < n:
        c = text[i]
        if c in "'\"`":
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == c:
                    if i + 1 < n and text[i + 1] == c:
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            out.append(("''", depth))
        elif c in "([{":
            depth += 1
            out.append((c, depth))
            i += 1
        elif c in ")]}":
            out.append((c, depth))
            depth = max(0, depth - 1)
            i += 1
        elif (mm := _QWORD.match(text, i)):
            out.append((mm.group(0), depth))
            i = mm.end()
        else:
            if not c.isspace():
                out.append((c, depth))
            i += 1
    return out


def query_object(text: str, select: bool = True) -> str | None:
    """The object a query reads: the identifier after the OUTERMOST ``from`` (depth 0, outside string literals).
    ``select``: the text must start with ``select``. A sub-query (``(select .. from Child)``), a quoted column
    named "from ...", or a derived table (``from (select ..)``) never names it."""
    toks = query_tokens(str(text))
    if not toks or (select and toks[0][0].lower() != "select"):
        return None
    for j in range(1, len(toks) - 1):
        w, d = toks[j]
        if d == 0 and w.lower() == "from":
            nxt, d2 = toks[j + 1]
            if d2 == 0 and _QWORD.fullmatch(nxt) and nxt.lower() not in ("select", "where", "from"):
                return nxt.rsplit(".", 1)[-1]
            return None
    return None


def _path_entities(route: str) -> dict[str, str]:
    app, _, rest = route.partition("/")
    out, prev, i = {}, None, 0
    for seg in rest.split("/"):
        if seg.startswith("{id}"):
            if prev:
                out[f"path.p{i}"] = f"{app}:{prev}"
            i += 1
        else:
            prev = seg
    return out


def _merge_ev(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["n_for"] += src["n_for"]
    dst["n_against"] += src["n_against"]
    for k, pick in (("first", min), ("last", max)):
        both = [x for x in (dst.get(k), src.get(k)) if x]
        dst[k] = pick(both, key=lambda x: x[0]) if both else None
    for r in src["refs"]:
        if r not in dst["refs"] and len(dst["refs"]) < MAX_REFS:
            dst["refs"].append(r)
    dst["version"] = max(dst.get("version", 1), src.get("version", 1))


def _add(dst: dict[str, Any], src: dict[str, Any], cap: int | None = None) -> None:
    for k, n in src.items():
        if k in dst or cap is None or len(dst) < cap:
            dst[k] = dst.get(k, 0) + n


def _merge_op(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Fold a provisional operation node into the template's node (counts add up, refs are kept)."""
    _merge_ev(dst["ev"], src["ev"])
    dst["purpose"] = dst["purpose"] or src["purpose"]
    dst["n_doc"] += src.get("n_doc", 0)
    for k, v in src["doc_params"].items():
        dst["doc_params"].setdefault(k, v)
    for k, p in src["params"].items():
        q = dst["params"].get(k)
        if q is None:
            dst["params"][k] = p
            continue
        for f, cap in (("types", None), ("values", MAX_VALUES), ("bad_values", MAX_VALUES), ("sources", None)):
            _add(q[f], p[f], cap)
        for f in ("n_ok", "n_err", "given", "missing_err"):
            q[f] += p[f]
        q["allowed"] = sorted(set(q["allowed"]) | set(p["allowed"]))
        q["entity"] = q.get("entity") or p.get("entity")
        for y, fl in (p.get("flows") or {}).items():
            _add(q.setdefault("flows", {}).setdefault(y, {}), fl, MAX_VALUES)
    for k, f in src["failures"].items():
        g = dst["failures"].get(k)
        if g is None:
            dst["failures"][k] = f
            continue
        g["n"] += f["n"]
        g["refs"] = (g["refs"] + [r for r in f["refs"] if r not in g["refs"]])[:MAX_REFS]
        _add(g["fixes"], f["fixes"])
        g["mentions"] = sorted(set(g["mentions"]) | set(f["mentions"]))
    for f in ("yields", "creates", "requires_ops"):
        _add(dst[f], src[f])
    for k, v in src["resp_keys"].items():
        if k not in dst["resp_keys"] and len(dst["resp_keys"]) < 6:
            dst["resp_keys"][k] = v
    sv = (src.get("avail") or {}).get("svc")
    if sv:
        d2 = dst["avail"].setdefault("svc", {"scope": sv["scope"], "unavailable": 0})
        d2["unavailable"] += sv["unavailable"]
    for k in (r for r in src.get("doc_refs", []) if r not in dst.setdefault("doc_refs", [])):
        if len(dst["doc_refs"]) < MAX_REFS:
            dst["doc_refs"].append(k)
    if src.get("poly"):
        dst["poly"] = True
        _add(dst.setdefault("typed", {}), src.get("typed", {}))
        for y, w in (src.get("yields_when") or {}).items():
            dst.setdefault("yields_when", {}).setdefault(y, {"basis": w["basis"], "n": 0})["n"] += w["n"]
    if not dst.get("call") and src.get("call"):
        dst["call"] = src["call"]


def _merge_transition(dst: dict[str, Any], src: dict[str, Any]) -> None:
    older, newer = (src, dst) if (src["ev"].get("last") or [0])[0] <= (dst["ev"].get("last") or [0])[0] else (dst, src)
    dst["recent"] = (older["recent"] + newer["recent"])[-RECENT:]
    _merge_ev(dst["ev"], src["ev"])
    for k, oc in src["outcomes"].items():
        cur = dst["outcomes"].get(k)
        if cur is None:
            dst["outcomes"][k] = oc
        else:
            cur["n"] += oc["n"]
            cur["refs"] = (cur["refs"] + [r for r in oc["refs"] if r not in cur["refs"]])[:MAX_REFS]
    for k, c in src["ctx"].items():
        if k.partition("=")[0] not in dst["ctx_drop"]:
            _add(dst["ctx"].setdefault(k, {}), c)
    _add(dst["side_effects"], src["side_effects"])
    dst["history"] += src["history"]
    dst["regressed"] = bool(newer["regressed"])
    dst["n_arg"] = dst.get("n_arg", 0) + src.get("n_arg", 0)
    dst["n_avail"] = dst.get("n_avail", 0) + src.get("n_avail", 0)
    dst["ok_sigs"] = (dst.get("ok_sigs", []) + [x for x in src.get("ok_sigs", []) if x not in dst.get("ok_sigs", [])])[:16]


def _repattern(asig: str, pk: Any, added: dict[str, str]) -> str:
    pat, sep, rest = asig.partition("#")
    return ",".join(sorted([pk(k) for k in pat.split(",") if k] + list(added)))[:200] + sep + rest


def _host(e: Event) -> str:
    url = str((e.call or {}).get("url") or "")
    return url.split("://", 1)[-1].split("/", 1)[0] if url else ""


def arg_sig(params: dict[str, Any]) -> str:
    """Fingerprint of a call's argument VALUES (never stored in clear): same call again vs other values."""
    return hashlib.sha1(json.dumps(sorted((k, str(v)) for k, v in params.items())).encode()).hexdigest()[:12]


def id_prefix(v: str) -> str:
    """Type prefix of an id value: the letters before a separator (``opp_``), or the first 3 characters of a long
    opaque id (``00Q...``) -- a format, never the value."""
    v = str(v)
    mm = re.match(r"^([A-Za-z]{1,6}[_\-])", v)
    if mm:
        return mm.group(1)
    return v[:3] if len(v) >= 12 and re.fullmatch(r"[A-Za-z0-9]+", v) and re.search(r"\d", v) else ""


def canon_event(smap: SMap, e: Event, s: Session | None = None, learn: bool = False) -> Event:
    """See ``Learner.canon``."""
    return Learner(smap).canon(e, s, learn)


__all__ = ["SCHEMA", "BUILDER", "SMap", "Learner", "Session", "Event", "confidence", "laplace", "explain_split",
           "is_flag", "is_id_key", "is_id_value", "flat", "new_ev", "touch", "canon_event", "arg_sig", "id_prefix",
           "query_object", "query_tokens", "AVAIL_N", "AVAIL_CRITERION", "SCHEMA_ARG_CRITERION",
           "SCHEMA_RESP_CRITERION"]
