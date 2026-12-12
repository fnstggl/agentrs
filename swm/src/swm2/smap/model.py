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
import json
import re
from typing import Any

from swm2.map.l0 import id_shape, type_name

SCHEMA = "swm2.smap/1"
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
    """Confidence of a node / edge from its evidence counts; a transition's also respects its recent outcomes, so
    an edge that used to work and now fails loses confidence faster than its lifetime average would say."""
    ev = x.get("ev", x)
    c = laplace(ev["n_for"], ev["n_against"])
    rec = x.get("recent")
    if rec:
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

    def have(self) -> set[str]:
        """Facts the agent holds now: values of entity fields it has seen, operations it has done."""
        return {f"have:{e}.{f}" for vs in self.values.values() for e, f, _ in vs} | {f"done:{o}" for o in self.done}


class SMap:
    KINDS = ("apps", "resources", "operations", "entities", "relations", "transitions")

    def __init__(self, d: dict[str, Any] | None = None) -> None:
        self.d = d or {"schema": SCHEMA, "version": 0, "clock": 0, "episodes": [], "changes": [],
                       **{k: {} for k in self.KINDS}}

    def __getitem__(self, k: str) -> Any:
        return self.d[k]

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
                 changes=len(self.d["changes"]), episodes=len(self.d["episodes"]))
        return c


# ------------------------------------------------------------------------------------------------ learner
class Learner:
    """Folds events into an ``SMap``. One instance per map; ``Session`` holds what is local to an episode."""

    def __init__(self, smap: SMap) -> None:
        self.m = smap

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
        return o

    def _entity(self, name: str, app: str) -> dict:
        return self.m["entities"].setdefault(name, {"app": app, "fields": {}, "id_field": None, "id_shapes": {},
                                                    "ev": new_ev()})

    def _change(self, kind: str, ref: str, **data: Any) -> None:
        self.m["changes"].append({"kind": kind, "clock": self.m.d["clock"], "ref": ref, **data})

    # ---- one event
    def observe(self, e: Event, ref: str, s: Session) -> dict[str, Any]:
        m = self.m
        m.d["clock"] += 1
        clock = m.d["clock"]
        s.step += 1
        rep: dict[str, Any] = {"op": e.op, "ok": e.ok}
        if e.skip:
            return rep
        for doc in e.docs:  # documentation the agent read: operations it now knows to exist (not evidence of use)
            self.resource(doc["resource"], doc["app"])
            self.m["apps"].setdefault(doc["app"], {"ev": new_ev()})
            o = self.operation(doc["op"], doc["app"], doc["resource"], doc["kind"], read=doc.get("read", False))
            o["n_doc"] += 1
            o["purpose"] = o["purpose"] or str(doc.get("purpose", ""))[:160]
            for k, v in (doc.get("params") or {}).items():
                o["doc_params"].setdefault(k, v)
        if e.kind == "doc":
            return rep
        self._app(e.app, ref, e.ok)
        src = e.src or s.state or f"{e.app}/@start"
        if e.located and not e.op.endswith("@" + src):
            e.op = f"{e.op}@{src}"  # a control is identified together with the view it lives in
        rep["op"] = e.op
        self.resource(src, e.app, located=e.located)
        o = self.operation(e.op, e.app, src, e.kind, read=e.read, located=e.located, label=e.label)
        touch(o["ev"], ref, clock, e.ok)
        if e.call and (e.ok or not o.get("call")):
            o["call"] = e.call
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
            srcs = s.values.get(sv) or []
            if srcs and not isinstance(v, bool):
                if e.ok:
                    for key in sorted({f"{en}.{f}" for en, f, _ in srcs}):
                        p["sources"][key] = p["sources"].get(key, 0) + 1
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
                                               "ctx_drop": [],
                                               "ev": new_ev()})
        cls = "ok" if e.ok else f"err:{e.error}"
        okey = f"ok->{dst}" if e.ok else cls
        was_ok = t["recent"][-3:]
        sp0 = m.split_of(t)
        branch = t["ctx"].get(f"{sp0[0]}={ctx[sp0[0]]}", {}) if sp0 and sp0[0] in ctx else None
        oc = t["outcomes"].setdefault(okey, {"n": 0, "ok": e.ok, "dst": dst, "error": e.error, "refs": []})
        oc["n"] += 1
        if len(oc["refs"]) < MAX_REFS:
            oc["refs"].append(ref)
        before = {"n_ok": t["ev"]["n_for"], "n_err": t["ev"]["n_against"], "confidence": m.conf(t),
                  "version": t["ev"]["version"]}
        for fk, fv in ctx.items():
            if fk in t["ctx_drop"]:
                continue
            if f"{fk}={fv}" not in t["ctx"] and sum(1 for x in t["ctx"] if x.startswith(fk + "=")) >= MAX_VALUES:
                for x in [x for x in t["ctx"] if x.startswith(fk + "=")]:  # too many values: not a state flag
                    del t["ctx"][x]
                t["ctx_drop"].append(fk)
                continue
            c = t["ctx"].setdefault(f"{fk}={fv}", {})
            c[cls] = c.get(cls, 0) + 1
        touch(t["ev"], ref, clock, e.ok)
        t["recent"] = (t["recent"] + ("1" if e.ok else "0"))[-RECENT:]
        rep.update(tkey=tkey, okey=okey, src=src, dst=dst)
        low = e.raw_error.lower()
        input_error = (not e.ok) and ("<id>" in e.error or "<value>" in e.error or any(
            len(k.rsplit(".", 1)[-1]) > 2 and k.rsplit(".", 1)[-1].lower() in low for k in e.params))
        if branch is not None:  # the state is split: judge the failure against its own branch
            stable = branch.get("ok", 0) >= 2 and branch.get("ok", 0) == sum(branch.values()) - 1
        else:
            stable = len(was_ok) >= 2 and "0" not in was_ok and m.split_of(t) is None
        if not e.ok and stable and not input_error:
            # it used to succeed with this arg pattern and no observable flag explains the failure: contradiction
            t["history"].append(before)
            t["ev"]["version"] += 1
            t["regressed"] = True
            self._change("transition_regressed", ref, transition=tkey, error=e.error, before=before,
                         after={"confidence": m.conf(t)})
            rep["contradiction"] = True
        elif e.ok and t["regressed"]:
            t["history"].append(before)
            t["ev"]["version"] += 1
            t["regressed"] = False
            self._change("transition_recovered", ref, transition=tkey, before=before)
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
            self._fail(e, o, ref, s, ctx)
        # ---- controls the reached view advertises (GUI): operations known before they are used, + availability
        if e.controls:
            seen = set()
            for c in e.controls:
                cid = f"{c['op']}@{dst}"
                cop = self.operation(cid, e.app, dst, c.get("kind", "click"), located=True,
                                     label=str(c.get("label", "")), read=bool(c.get("read")))
                cop["purpose"] = cop["purpose"] or str(c.get("label", ""))[:160]
                cop.setdefault("call", {"tool": cop["kind"], "args": {"control": c["op"].split(":", 1)[-1]}})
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
        echo = {str(v) for v in e.params.values() if not isinstance(v, (dict, list))}
        for ent, rec, path in e.records[:50]:
            en = self._entity(ent, e.app)
            touch(en["ev"], ref, clock, True)
            fl = flat(rec)
            if en["id_field"] is None:
                stem = ent.split(":")[-1].lower().rstrip("s")
                ids = [k for k in fl if is_id_key(k) and "." not in k]
                en["id_field"] = next((k for k in ("id", "Id", "ID") if k in fl), None) or \
                    next((k for k in ids if stem and k.lower().startswith(stem)), None) or (ids[0] if ids else None)
            rid_v = str(fl.get(en["id_field"], "")) if en["id_field"] else ""
            for k, v in fl.items():
                f = en["fields"].setdefault(k, {"types": {}, "n": 0, "values": {}, "shapes": {}, "against": 0})
                f["n"] += 1
                f["types"][type_name(v)] = f["types"].get(type_name(v), 0) + 1
                if is_flag(k, v) and (str(v) in f["values"] or len(f["values"]) < MAX_VALUES):
                    f["values"][str(v)] = f["values"].get(str(v), 0) + 1
                if is_id_value(k, v):
                    sh = id_shape(str(v))
                    if sh in f["shapes"] or len(f["shapes"]) < 4:
                        f["shapes"][sh] = f["shapes"].get(sh, 0) + 1
                    sv = str(v)
                    if k == en["id_field"]:
                        en["id_shapes"][sh] = en["id_shapes"].get(sh, 0) + 1
                        if sv not in s.values and not e.read:
                            new_ids += 1
                        for b_ent, b_f, _ in s.values.get(sv, []):  # the same record id under another entity type
                            if b_ent != ent and b_f == m["entities"][b_ent]["id_field"]:
                                self._relate(ent, k, b_ent, "same_id", ref)
                                self._relate(b_ent, b_f, ent, "same_id", ref)
                        for a_ent, a_f in s.weak.get(sv, []):  # seen earlier as a field of another entity
                            self._relate(a_ent, a_f, ent, "value_match", ref)
                        s.values.setdefault(sv, []).append((ent, k, e.op))
                        if sv not in echo:  # an id it was given and echoes back is not a source of ids
                            yielded.add(f"{ent}.{k}")
                    else:
                        for b_ent, b_f, _ in s.values.get(sv, []):
                            if b_ent != ent and b_f == m["entities"][b_ent]["id_field"]:
                                self._relate(ent, k, b_ent, "value_match", ref)
                        if (ent, k) not in s.weak.setdefault(sv, []):
                            s.weak[sv].append((ent, k))
                        self._name_relation(ent, k, e.app, sh)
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
        if new_ids and not e.read and e.records:
            ent = e.records[0][0]
            o["creates"][ent] = o["creates"].get(ent, 0) + 1
        if not e.read:
            for key in touched:
                s.touched[key] = tkey
        # ---- response schema drift
        if e.records:
            keys = set(flat(e.records[0][1]))
            asig = t["pattern"] + "#" + ";".join(f"{k}={v}" for k, v in sorted(e.params.items())
                                                 if not k.startswith("path.") and not is_id_value(k, v))[:300]
            sch = o["resp_keys"].get(asig)
            if sch is None:
                if len(o["resp_keys"]) >= 6:
                    return
                sch = o["resp_keys"][asig] = {"n": 0, "keys": {}}
            if sch["n"] >= 3:
                gone = sorted(k for k, n in sch["keys"].items() if n == sch["n"] and k not in keys)
                if gone:
                    o["ev"]["version"] += 1
                    ent = e.records[0][0]
                    for k in gone:
                        f = m["entities"].get(ent, {}).get("fields", {}).get(k)
                        if f is not None:
                            f["against"] += 1
                    m["entities"][ent]["ev"]["n_against"] += 1
                    self._change("schema_changed", ref, operation=e.op, entity=ent, missing=gone[:10])
            sch["n"] += 1
            for k in keys:
                sch["keys"][k] = sch["keys"].get(k, 0) + 1

    def _fail(self, e: Event, o: dict, ref: str, s: Session, ctx: dict[str, Any]) -> None:
        f = o["failures"].setdefault(e.error, {"n": 0, "refs": [], "fixes": {}, "mentions": []})
        f["n"] += 1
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
        s.pending[e.op] = {"params": dict(e.params), "error": e.error, "since": [], "ctx": dict(ctx), "moved": False}

    def _relate(self, a_ent: str, a_field: str, b_ent: str, basis: str, ref: str) -> None:
        if a_ent == b_ent:
            return
        r = self.m["relations"].setdefault(f"{a_ent}.{a_field}->{b_ent}",
                                           {"src": a_ent, "field": a_field, "dst": b_ent, "basis": {}, "ev": new_ev()})
        r["basis"][basis] = r["basis"].get(basis, 0) + 1
        if basis in ("value_match", "same_id"):
            touch(r["ev"], ref, self.m.d["clock"], True)

    def _name_relation(self, ent: str, field: str, app: str, shape: str) -> None:
        """Hypothesised relation (no evidence count): the field is named after another entity type of the app, or
        its id format equals that entity's (prefixed) id format."""
        stem = re.sub(r"(_id|Id|ID|_ids)$", "", field.rsplit(".", 1)[-1]).lower().rstrip("s")
        for b, be in self.m["entities"].items():
            if b == ent or be["app"] != app:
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


__all__ = ["SCHEMA", "SMap", "Learner", "Session", "Event", "confidence", "laplace", "explain_split", "is_flag",
           "is_id_key", "is_id_value", "flat", "new_ev", "touch"]
