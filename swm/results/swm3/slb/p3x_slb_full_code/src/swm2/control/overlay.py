"""Task-local state and overlay, written by a fast learner without an LLM (``SWMConfig.online_context``).

``TaskState``   what is observable in the running task: every step (action key, service, outcome, argument names),
                services that answered, services that are not connected, entities in hand, the last error.
``Overlay``     facts learned in THIS task, each marked ``observed`` (the environment said so) or ``provisional``
                (inferred from a pattern), with the id of the event that created it and three action indices:
                ``created_at`` (the action that produced it), ``available_at`` (the first decision boundary at which
                the controller could resolve against it: the index of the action decided there; None if no boundary
                followed) and ``used_at`` (the boundaries where it changed a decision: it made a predicate TRUE or
                FALSE, or was itself injected).
``FastLearner`` subscribes to ``ActionExecuted`` on the task's event bus and updates both; it publishes
                ``TransitionObserved``, ``ConstraintDiscovered``, ``NovelStateDiscovered`` and ``ProcedureRepeated``.

What the fast learner writes
----------------------------
* ``service_not_connected`` (observed): an error that says no account / no credentials for the service.
* ``requires_field`` (observed): a validation error that names the missing field(s) of an operation.
* ``endpoint_missing`` (observed): an error that says the route / tool does not exist (not a missing record).
* ``works_with_fields`` (provisional): an operation failed and later succeeded with additional argument names.
* ``entity_in_hand`` (observed): records of an entity came back from a successful call.

Nothing here touches a persistent store. Promotion happens once, at task end, in ``Controller.promote``: observed
entries of the promotable kinds only (``PROMOTABLE``), through a knowledge-repository transaction and the hygiene
checks; provisional entries and workspace-state entries are never promoted."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from typing import Any, Callable

from swm2.experience.decision import TaskObs
from swm2.experience.extract import DOC_KEYS, service_of
from swm2.smap.adapters import AutoAdapter, route_of

from .events import (ActionExecuted, ConstraintDiscovered, EventBus, NovelStateDiscovered, ProcedureRepeated,
                     TransitionObserved)

PROMOTABLE = ("requires_field", "endpoint_missing")   # generalizable, directly observed facts about operations
MIN_PROMOTION_EPISODES = 2  # a promoted overlay fact is served only once this many DISTINCT episodes observed it
TASK_LOCAL = ("service_not_connected", "entity_in_hand")  # state of this workspace: never promoted

_NOT_CONNECTED = re.compile(
    r"no (?P<svc>[\w.-]+) account is connected|no credentials configured|account (?:is )?not (?:connected|linked)|"
    r"(?:service|integration|app) (?:is )?not connected|not connected to this workspace", re.I)
_NAMES = r"(?P<f>[A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*)"
_REQUIRED = (
    re.compile(r"required fields? (?:are|is) missing:?\s*[\[\"'`(]*" + _NAMES, re.I),
    re.compile(r"missing (?:required )?(?:field|parameter|argument|property)s?:?\s*[\[\"'`(]*" + _NAMES, re.I),
    re.compile(r"[\"'`](?P<f>[\w.]+)[\"'`] is (?:a )?required", re.I),
    re.compile(r"(?:field|parameter|argument|property) [\"'`]?(?P<f>[\w.]+)[\"'`]? is required", re.I),
    re.compile(r"(?<![\w\"'`])(?P<f>[A-Za-z_][\w.]*) is a required (?:field|parameter|argument|property)", re.I),
)
_NOT_FIELDS = frozenset("and or the a an field fields is are in for of on to request body payload this that your "
                        "parameter parameters argument arguments property value values missing required".split())
_NO_ROUTE = re.compile(r"no handler|unknown (?:route|endpoint|tool|method)|route not found|endpoint not found|"
                       r"no such (?:route|endpoint|tool)|not a valid (?:route|endpoint)", re.I)
_FIELD = re.compile(r"^[A-Za-z_][\w.]{0,60}$")


def default_keyer(action: str, args: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Action key when the environment adapter gives none: ``<method>_<service/route>`` for a call with a URL (the
    structural map's operation id), else the tool name."""
    args = dict(args or {})
    if "url" not in args:
        return str(action), args
    method = str(args.get("method") or "GET").strip().lower() or "get"
    route, ids = route_of(str(args.get("url", "")))
    kargs: dict[str, Any] = {}
    if ids:
        kargs["path"] = {f"p{i}": v for i, v in enumerate(ids)}
    for k in ("params", "body"):
        v = args.get(k)
        if isinstance(v, str) and v.strip()[:1] in "{[":
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                pass
        if v not in (None, "", {}, []):
            kargs[k] = v
    return f"{method}_{route}", kargs


def _operation_key(action: str, args: dict[str, Any] | None, routing: Any) -> str:
    """The structural map's id of a raw step: ``swm2.smap.routes.operation_key`` (THE canonical keyer; with the
    map's ``routing`` it is the map's own id). "" when that function does not exist or cannot key the call."""
    try:
        from swm2.smap.routes import operation_key  # noqa: PLC0415
        return str(operation_key(action, args, routing))
    except Exception:  # noqa: BLE001 -- older map package / malformed call: the caller falls back to the adapter
        return ""


def _template_match(template: str, key: str) -> bool:
    """Is ``key`` (computed with less routing knowledge) an instance of the map operation ``template``?"""
    if "{id}" not in template or not key:
        return False
    try:
        from swm2.smap.routes import key_matches  # noqa: PLC0415
        return bool(key_matches(template, key))
    except Exception:  # noqa: BLE001
        return False


def default_is_read(key: str) -> bool:
    k = str(key).lower()
    return k.startswith(("get", "list", "search", "read", "find", "query", "head_", "options_", "lookup", "fetch",
                         "api_search"))


@dataclasses.dataclass
class Step:
    index: int
    action: str
    key: str            # the environment adapter's action key (experience patterns use it)
    op: str             # the structural map's operation id
    service: str
    ok: bool
    read: bool
    error: str = ""
    arg_names: frozenset[str] = frozenset()
    args_sig: str = ""
    source: str = "llm"
    entities: tuple[str, ...] = ()
    status: str = ""    # outcome class as the world model names it: "ok" or "err:<template>" (lower case)
    alt: tuple[str, ...] = ()  # further ids of the same call (the map's id under its routing knowledge)

    def is_op(self, name: str) -> bool:
        """Did this step execute ``name``? Equality with one of the step's ids (adapter key, map operation id --
        ``swm2.smap.routes.operation_key`` -- or tool name); a map id with ``{id}`` slots also matches the id of
        the same call computed with less routing knowledge (``swm2.smap.routes.key_matches``)."""
        if not name:
            return False
        if name in (self.key, self.op, self.action) or name in self.alt:
            return True
        return any(_template_match(name, k) for k in dict.fromkeys((self.op, self.key) + self.alt))


@dataclasses.dataclass
class OverlayEntry:
    id: str
    kind: str
    key: str
    text: str
    status: str                      # "observed" | "provisional"
    event_id: str
    created_at: int                  # index of the action that produced it
    available_at: int | None = None  # index of the first action decided with it resolvable
    used_at: list[int] = dataclasses.field(default_factory=list)
    subject: dict[str, Any] = dataclasses.field(default_factory=dict)
    evidence: list[int] = dataclasses.field(default_factory=list)  # action indices
    promotion: str = ""              # filled at task end

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class Overlay:
    def __init__(self) -> None:
        self.entries: dict[str, OverlayEntry] = {}
        self._by_key: dict[str, str] = {}

    def add(self, kind: str, key: str, text: str, status: str, event_id: str, at: int,
            subject: dict[str, Any]) -> tuple[OverlayEntry, bool]:
        k = f"{kind}|{key}"
        if k in self._by_key:
            e = self.entries[self._by_key[k]]
            if at not in e.evidence:
                e.evidence.append(at)
            if status == "observed" and e.status == "provisional":
                e.status = "observed"
            return e, False
        e = OverlayEntry(f"ov{len(self.entries) + 1}", kind, key, text, status, event_id, at, subject=dict(subject),
                         evidence=[at])
        self.entries[e.id] = e
        self._by_key[k] = e.id
        return e, True

    def of_kind(self, kind: str) -> list[OverlayEntry]:
        return [e for e in self.entries.values() if e.kind == kind]

    def get(self, kind: str, key: str) -> OverlayEntry | None:
        i = self._by_key.get(f"{kind}|{key}")
        return self.entries[i] if i else None

    def mark_available(self, action_index: int) -> None:
        for e in self.entries.values():
            if e.available_at is None and e.created_at < action_index:
                e.available_at = action_index

    def mark_used(self, ids: Any, action_index: int) -> None:
        for i in ids:
            e = self.entries.get(i)
            if e is not None and action_index not in e.used_at:
                e.used_at.append(action_index)


class TaskState:
    def __init__(self, instruction: str = "", scope: str = "", tools: Any = ()) -> None:
        self.instruction = instruction
        self.scope = scope
        self.tools = set(tools or ())
        self.steps: list[Step] = []
        self.services_ok: set[str] = set()
        self.services_seen: set[str] = set()
        self.entities: set[str] = set()
        self.overlay = Overlay()
        self.obs = TaskObs(instruction)   # what the successful reads of this task returned (value classes only)

    @property
    def action_index(self) -> int:
        """Index of the next action (= number of actions executed so far)."""
        return len(self.steps)

    @property
    def last(self) -> Step | None:
        return self.steps[-1] if self.steps else None

    def unavailable(self) -> dict[str, str]:
        return {e.subject["service"]: e.id for e in self.overlay.of_kind("service_not_connected")}

    def done(self, name: str) -> bool:
        return any(s.ok and s.is_op(name) for s in self.steps)

    def wrote(self) -> bool:
        return any(s.ok and not s.read for s in self.steps)

    def summary(self) -> dict[str, Any]:
        last = self.last
        return {"action_index": self.action_index, "services_ok": sorted(self.services_ok),
                "services_unavailable": sorted(self.unavailable()),
                "ops_ok": len([s for s in self.steps if s.ok]), "ops_failed": len([s for s in self.steps if not s.ok]),
                "entities_in_hand": sorted(self.entities)[:20],
                "last": None if last is None else {"key": last.key, "ok": last.ok, "error": last.error[:160]},
                "overlay": {e.id: e.kind for e in self.overlay.entries.values()}}


def _arg_names(params: dict[str, Any]) -> frozenset[str]:
    return frozenset(str(k).split(".", 1)[-1] if str(k).startswith(("body.", "query.")) else str(k) for k in params)


def required_fields(text: str) -> list[str]:
    """Field names a validation error says are missing (deterministic patterns; [] when the text names none)."""
    out: list[str] = []
    for rx in _REQUIRED:
        for m in rx.finditer(text):
            for f in re.split(r"[,\s]+", m.group("f").strip()):
                f = f.strip(".'\"`[]")
                if f and _FIELD.match(f) and f.lower() not in _NOT_FIELDS:
                    out.append(f)
    return list(dict.fromkeys(out))


class FastLearner:
    """Deterministic, LLM-free. One instance per task."""

    def __init__(self, state: TaskState, bus: EventBus, *, keyer: Callable[..., Any] | None = None,
                 is_read: Callable[[str], bool] | None = None, adapter: Any = None, known_ops: Any = (),
                 env_name: str = "env", routing: Any = None, op_keyer: Callable[..., Any] | None = None) -> None:
        """``routing``: the structural map's routing knowledge (``SMap.routing`` of the snapshot the candidates
        came from), so that ``Step.op`` is the MAP's operation id; ``op_keyer(action, args) -> id``: a second
        source of that id (the live map plugin's ``operation_key``)."""
        self.state = state
        self.bus = bus
        self.routing = routing
        self.op_keyer = op_keyer
        self.keyer = keyer or default_keyer
        self.is_read = is_read
        self.adapter = adapter or AutoAdapter(app=env_name)
        self.known_ops = set(known_ops or ())
        self._seen_seq: dict[tuple[str, str], int] = {}
        bus.subscribe(ActionExecuted, self.on_action)

    # ------------------------------------------------------------------ parsing
    def step_of(self, ev: ActionExecuted) -> tuple[Step, Any]:
        try:
            key, _ = self.keyer(ev.action, dict(ev.args or {}))
        except Exception:  # noqa: BLE001 -- an adapter that cannot key a malformed call
            key = str(ev.action)
        me = self.adapter.parse(ev.action, ev.args, ev.ok, ev.observation)
        op = me.op
        alt: list[str] = []
        if "url" in (ev.args or {}):  # the canonical operation id (audit2 SM2-K1); the adapter's id stays an alias
            canon = _operation_key(str(ev.action), dict(ev.args or {}), self.routing)
            if canon and canon != op:
                alt.append(str(op))
                op = canon
            if self.op_keyer is not None:
                try:
                    live = str(self.op_keyer(str(ev.action), dict(ev.args or {})))
                except Exception:  # noqa: BLE001
                    live = ""
                if live and live != op:
                    alt.append(live)
        service = service_of(str(key)) or (me.app if me.app not in ("_docs", "_tools") and "url" in (ev.args or {})
                                           else "")
        read = bool(self.is_read(str(key))) if self.is_read is not None else (bool(me.read) or default_is_read(key))
        ok = bool(ev.ok) and bool(me.ok)
        names = _arg_names(me.params) if me.params else frozenset(str(k) for k in (ev.args or {}))
        sig = hashlib.sha1(json.dumps([ev.action, ev.args], sort_keys=True, default=str).encode()).hexdigest()[:12]
        ents = tuple(dict.fromkeys(e for e, _, _ in (me.records or []))) if ok else ()
        try:
            from swm2.wm import classify_obs  # noqa: PLC0415
            status = str(classify_obs(str(ev.observation))[0]).lower()
        except Exception:  # noqa: BLE001
            status = ""
        if not status or (status == "ok") != ok:
            status = "ok" if ok else (status if status.startswith("err") else "err")
        st = Step(len(self.state.steps), str(ev.action), str(key), str(op), service, ok, read,
                  "" if ok else str(ev.observation)[:600], names, sig, ev.source, ents, status,
                  tuple(dict.fromkeys(a for a in alt if a)))
        return st, me

    # ------------------------------------------------------------------ learning
    def _constraint(self, kind: str, key: str, text: str, status: str, ev: ActionExecuted, st: Step,
                    subject: dict[str, Any]) -> None:
        e, new = self.state.overlay.add(kind, key, text, status, ev.id, st.index, subject)
        if new:
            self.bus.publish(ConstraintDiscovered(action_index=st.index, turn=ev.turn, constraint=kind,
                                                  subject=dict(subject), status=status, overlay_id=e.id))

    def on_action(self, ev: ActionExecuted) -> None:
        s = self.state
        st, me = self.step_of(ev)
        prior = list(s.steps)
        s.steps.append(st)
        if st.service:
            if st.service not in s.services_seen:
                self.bus.publish(NovelStateDiscovered(action_index=st.index, turn=ev.turn, what="service",
                                                      name=st.service))
            s.services_seen.add(st.service)
        if st.op and st.op not in self.known_ops and not any(p.op == st.op for p in prior) \
                and me.kind not in ("doc",) and not me.skip:
            self.bus.publish(NovelStateDiscovered(action_index=st.index, turn=ev.turn, what="operation", name=st.op))
        new_ents: list[str] = []
        if st.ok and st.read and st.key not in DOC_KEYS:
            try:
                s.obs.add(st.key, str(ev.observation))
            except Exception:  # noqa: BLE001 -- an observation that cannot be classified resolves no condition
                pass
        if st.ok:
            if st.service:
                s.services_ok.add(st.service)
            for ent in st.entities:
                if ent not in s.entities:
                    new_ents.append(ent)
                    s.entities.add(ent)
                    s.overlay.add("entity_in_hand", ent, f"records of {ent} are in hand", "observed", ev.id, st.index,
                                  {"entity": ent})
            earlier = [p for p in prior if p.key == st.key and not p.ok]
            if earlier:
                added = sorted(st.arg_names - earlier[-1].arg_names)
                if added and not any(p.key == st.key and p.ok for p in prior):
                    self._constraint("works_with_fields", f"{st.key}|{','.join(added)}",
                                     f"{st.key} succeeded after adding {', '.join(added)}", "provisional", ev, st,
                                     {"op": st.key, "fields": added})
        else:
            text = st.error
            m = _NOT_CONNECTED.search(text)
            if m:
                svc = st.service or (m.groupdict().get("svc") or "").lower()
                if svc:
                    self._constraint("service_not_connected", svc,
                                     f"{svc} is not connected in this workspace", "observed", ev, st,
                                     {"service": svc})
            elif _NO_ROUTE.search(text):
                self._constraint("endpoint_missing", st.key, f"{st.key} does not exist", "observed", ev, st,
                                 {"op": st.key})
            else:
                for f in required_fields(text):
                    self._constraint("requires_field", f"{st.key}|{f}", f"{st.key} requires field {f}", "observed",
                                     ev, st, {"op": st.key, "field": f})
            same = [p for p in prior if p.args_sig == st.args_sig and not p.ok]
            if same:
                self.bus.publish(ProcedureRepeated(action_index=st.index, turn=ev.turn, what="identical_call",
                                                   keys=[st.key], count=len(same) + 1))
        if prior and st.ok and prior[-1].ok:
            pair = (prior[-1].key, st.key)
            self._seen_seq[pair] = self._seen_seq.get(pair, 0) + 1
            if self._seen_seq[pair] == 2 and pair[0] != pair[1]:
                self.bus.publish(ProcedureRepeated(action_index=st.index, turn=ev.turn, what="sequence",
                                                   keys=list(pair), count=2))
        self.bus.publish(TransitionObserved(action_index=st.index, turn=ev.turn, key=st.key, service=st.service,
                                            ok=st.ok, error=st.error[:200], new_entities=new_ents))


def violated(state: TaskState, e: OverlayEntry) -> bool:
    """Did the executor act against an overlay fact after it was created? (It repeats a mistake.)"""
    later = [p for p in state.steps if p.index > e.created_at]
    if e.kind == "service_not_connected":
        return any(p.service == e.subject.get("service") for p in later)
    if e.kind == "requires_field":
        return any(p.key == e.subject.get("op") and not p.ok and e.subject.get("field") not in p.arg_names
                   for p in later)
    if e.kind == "endpoint_missing":
        return any(p.key == e.subject.get("op") for p in later)
    return False


__all__ = ["FastLearner", "MIN_PROMOTION_EPISODES", "Overlay", "OverlayEntry", "PROMOTABLE", "Step", "TASK_LOCAL", "TaskState", "default_is_read",
           "default_keyer", "required_fields", "violated"]
