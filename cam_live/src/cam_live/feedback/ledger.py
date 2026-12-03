"""cam_live.feedback.ledger — observed environmental consequences as an append-only, hash-chained record (directive
sections 4-5 A, 10, 12).

Every reading of a metric about an artifact (or an account, or the objective) becomes at most one
``ConsequenceEvent``. What a reading *contributes* is a change, never a level, and one consequence is credited once:

    first reading of (artifact, metric)    ``anchor``: delta = value - baseline when the creator declared a baseline
                                           (a new post has 0 replies), else None (the level before is unknown)
    a later reading, in time order         ``change``: delta = value - latest reading (negative changes are kept)
    a reading older than the latest one    ``late``: delta 0 — its interval was already credited
    a corrected reading of the latest one  ``correction``: delta = corrected - reported
    INCREMENT / EVENT semantics            ``increment``: delta = value (each reading is itself a change)
    the artifact was removed               ``removed``: a separate event of metric ``<scope>.removed`` (value 1)
    unavailable                            ``unavailable``: delta None — a missing measurement is never 0
    the same reading again                 nothing (dedup key, or (artifact, metric, observed_at, value))

So for LEVEL / CUMULATIVE metrics the deltas of an artifact sum to (latest reading - first known level) whatever the
order, repetition or correction of the readings. A CUMULATIVE total that falls is recorded as the change it is and
lowers the metric's reliability (``MetricRegistry.note_conflict``): it is not silently clipped.

Each event keeps its origin (the decision, experience, action and objective that created the artifact, and the policy
versions in force then), the horizon since that origin, provenance, reliability and uncertainty. The file is replayed
and its hash chain verified on open. Nothing here assigns a value to any consequence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from .metrics import (CUMULATIVE, EVENT, INCREMENT, LEVEL, PROV_RESULT, SCOPE_ARTIFACT, MetricDescriptor,
                      MetricRegistry)

ANCHOR, CHANGE, LATE, CORRECTION, INCR, REMOVED, UNAVAILABLE = (
    "anchor", "change", "late", "correction", "increment", "removed", "unavailable")
OBSERVED = "observed"
GENESIS = "0" * 64


class LedgerError(ValueError):
    """The ledger file does not verify, or a reading violates a ledger rule; nothing was written."""


@dataclass
class Origin:
    """What caused an artifact to exist (or which decision a reading is about)."""
    decision_id: str = ""
    exp_id: str = ""
    action_id: str = ""
    objective_id: str = ""
    operation: str = ""
    ts: float = 0.0                                   # when the originating action executed
    procedure: str = ""                               # procedural / strategic context (multiscale ids), if any
    strategy: str = ""
    versions: Dict[str, str] = field(default_factory=dict)   # model / reward / policy versions in force

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Origin":
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class Reading:
    metric: str
    value: Optional[float]                            # None = not measurable now (never stored as 0)
    observed_at: float
    artifact: str = ""                                # "" = about the origin decision itself / its objective
    status: str = OBSERVED                            # OBSERVED | UNAVAILABLE | REMOVED
    uncertainty: float = 0.0
    source: str = ""
    dedup_key: str = ""
    corrects: bool = False                            # this reading replaces the latest reading's value
    origin: Optional[Origin] = None                   # for readings not about a registered artifact


@dataclass
class ConsequenceEvent:
    eid: str
    seq: int
    metric: str
    artifact: str
    value: Optional[float]
    delta: Optional[float]
    kind: str
    observed_at: float
    recorded_at: float
    origin: Dict[str, Any]
    horizon_s: Optional[float]
    provenance: str
    reliability: float
    verified: bool
    uncertainty: float
    source: str
    dedup_key: str
    prev: str = ""
    hash: str = ""

    def body(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("hash")
        return d

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _hash(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def _fin(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class ConsequenceLedger:
    """``path=None`` keeps everything in memory (tests, diagnostics)."""

    def __init__(self, registry: Optional[MetricRegistry] = None, path: Optional[str] = None,
                 clock: Optional[Any] = None):
        self.registry = registry or MetricRegistry()
        self.path, self.clock = path, clock
        self.events: List[ConsequenceEvent] = []
        self.head = GENESIS
        self.artifacts: Dict[str, Dict[str, Any]] = {}          # artifact -> {origin, baselines, scope, removed}
        self._latest: Dict[Tuple[str, str], Tuple[float, float, str]] = {}   # (artifact, metric) -> (t, value, eid)
        self._seen: set = set()
        self._by_exp: Dict[str, List[int]] = {}
        self._by_obj: Dict[str, List[int]] = {}
        if path and os.path.exists(path):
            self._replay(path)

    # ------------------------------------------------------------------------------------------ artifacts
    def register_artifact(self, artifact: str, origin: Origin, *, baselines: Optional[Mapping[str, float]] = None,
                          scope: str = SCOPE_ARTIFACT, kind: str = "") -> bool:
        """Record that ``origin`` created ``artifact``. ``baselines``: levels known at creation (only what the
        platform guarantees, e.g. 0 replies on a new post). Returns False when it was already registered (the first
        registration wins: an artifact has one origin)."""
        if not artifact:
            return False
        base = {k: float(v) for k, v in (baselines or {}).items() if _fin(v) is not None}
        old = self.artifacts.get(artifact)
        if old is not None:
            # the same creator may declare further metrics of its artifact later: their creation-time levels are
            # added (never changed: a baseline once known stays, and no other origin can claim the artifact)
            new = {k: v for k, v in base.items() if k not in old["baselines"]
                   and (artifact, k) not in self._latest}
            if new and old["origin"].get("exp_id") == origin.exp_id:
                old["baselines"].update(new)
                self._append_meta({"type": "baselines", "artifact": artifact, "baselines": new})
            return False
        rec = {"origin": origin.to_dict(), "baselines": base, "scope": scope, "kind": kind, "removed": False}
        self.artifacts[artifact] = rec
        self._append_meta({"type": "artifact", "artifact": artifact, **rec})
        return True

    # ------------------------------------------------------------------------------------------ readings
    def _now(self) -> float:
        return float(self.clock.now()) if self.clock is not None else 0.0

    def admit(self, r: Reading, descriptor: Optional[MetricDescriptor] = None) -> Optional[ConsequenceEvent]:
        """Admit one reading. Returns the event, or None for a duplicate. ``descriptor`` registers the metric when
        it is new (a reading of an unknown, undescribed metric gets a minimal descriptor)."""
        m = self.registry.get(r.metric)
        if m is None:
            m = self.registry.register(descriptor or MetricDescriptor(key=r.metric, provenance=PROV_RESULT),
                                       self._now())[0]
        art = self.artifacts.get(r.artifact) if r.artifact else None
        origin = (art or {}).get("origin") or (r.origin.to_dict() if r.origin is not None else {})
        if r.status == REMOVED and r.artifact:           # an artifact is removed once, however often that is read
            key = f"{r.artifact}|removed"
        else:
            key = r.dedup_key or f"{r.artifact}|{r.metric}|{float(r.observed_at)!r}|{r.value!r}|{r.status}|{r.corrects}"
        if key in self._seen:
            return None
        v = _fin(r.value)
        lk = (r.artifact, r.metric)
        latest = self._latest.get(lk)
        delta: Optional[float]
        if r.status == REMOVED:
            kind, v, delta = REMOVED, 1.0, 1.0
            if art is not None:
                art["removed"] = True
            scope = (art or {}).get("scope", SCOPE_ARTIFACT)
            self.registry.register(MetricDescriptor(
                key=f"{scope}.removed", meaning=f"the {scope} was removed or taken down by the platform",
                unit="count", kind="count", semantics=EVENT, scope=scope, source=m.source, provenance=m.provenance,
                reliability=m.reliability), self._now())
        elif r.status != OBSERVED or v is None:
            kind, v, delta = UNAVAILABLE, None, None
        elif m.semantics in (INCREMENT, EVENT):
            kind, delta = INCR, v
        elif r.corrects:
            if latest is None:
                raise LedgerError(f"correction of {lk} without an earlier reading")
            kind, delta = CORRECTION, v - latest[1]
        elif latest is None:
            base = (art or {}).get("baselines", {}).get(r.metric)
            kind, delta = ANCHOR, (v - base) if base is not None else None
        elif float(r.observed_at) < latest[0]:
            kind, delta = LATE, 0.0
        else:
            kind, delta = CHANGE, v - latest[1]
            if m.semantics == CUMULATIVE and delta < 0:
                self.registry.note_conflict(r.metric)
        ts0 = _fin(origin.get("ts")) if origin else None
        ev = ConsequenceEvent(
            eid=f"cq{len(self.events):08d}", seq=len(self.events), metric=r.metric if r.status != REMOVED else
            f"{(art or {}).get('scope', SCOPE_ARTIFACT)}.removed", artifact=r.artifact, value=v, delta=delta,
            kind=kind, observed_at=float(r.observed_at), recorded_at=self._now(), origin=dict(origin or {}),
            horizon_s=(float(r.observed_at) - ts0) if ts0 is not None else None, provenance=m.provenance,
            reliability=float(m.reliability), verified=bool(m.verified), uncertainty=float(r.uncertainty or 0.0),
            source=r.source or m.source, dedup_key=key, prev=self.head)
        self._commit(ev)
        if kind in (ANCHOR, CHANGE, CORRECTION, INCR) and v is not None and kind != INCR:
            if kind == CORRECTION or latest is None or float(r.observed_at) >= latest[0]:
                t = float(r.observed_at) if kind != CORRECTION else latest[0]
                self._latest[lk] = (t, v, ev.eid)
        self.registry.note_reading(r.metric)
        return ev

    def _commit(self, ev: ConsequenceEvent) -> None:
        ev.hash = _hash(ev.body())
        self.events.append(ev)
        self.head = ev.hash
        self._seen.add(ev.dedup_key)
        i = len(self.events) - 1
        if ev.origin.get("exp_id"):
            self._by_exp.setdefault(ev.origin["exp_id"], []).append(i)
        if ev.origin.get("objective_id"):
            self._by_obj.setdefault(ev.origin["objective_id"], []).append(i)
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps({"type": "event", **ev.to_dict()}, sort_keys=True) + "\n")

    def _append_meta(self, d: Mapping[str, Any]) -> None:
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(dict(d), sort_keys=True) + "\n")

    def _replay(self, path: str) -> None:
        p, self.path = self.path, None                    # replay without re-writing the file
        try:
            with open(path) as f:
                for n, line in enumerate(f):
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    t = d.pop("type", "")
                    if t == "artifact":
                        a = d.pop("artifact")
                        self.artifacts[a] = d
                    elif t == "baselines":
                        if d.get("artifact") in self.artifacts:
                            self.artifacts[d["artifact"]]["baselines"].update(d.get("baselines") or {})
                    elif t == "event":
                        ev = ConsequenceEvent(**d)
                        if ev.prev != self.head or _hash(ev.body()) != ev.hash:
                            raise LedgerError(f"{path}:{n + 1}: hash chain broken")
                        self.events.append(ev)
                        self.head = ev.hash
                        self._seen.add(ev.dedup_key)
                        i = len(self.events) - 1
                        if ev.origin.get("exp_id"):
                            self._by_exp.setdefault(ev.origin["exp_id"], []).append(i)
                        if ev.origin.get("objective_id"):
                            self._by_obj.setdefault(ev.origin["objective_id"], []).append(i)
                        if ev.kind in (ANCHOR, CHANGE) and ev.value is not None:
                            lk = (ev.artifact, ev.metric)
                            old = self._latest.get(lk)
                            if old is None or ev.observed_at >= old[0]:
                                self._latest[lk] = (ev.observed_at, float(ev.value), ev.eid)
                        elif ev.kind == CORRECTION and ev.value is not None:
                            lk = (ev.artifact, ev.metric)
                            old = self._latest.get(lk)
                            if old is not None:
                                self._latest[lk] = (old[0], float(ev.value), ev.eid)
        finally:
            self.path = p

    # ------------------------------------------------------------------------------------------ queries
    def latest(self, artifact: str, metric: str) -> Optional[Tuple[float, float]]:
        x = self._latest.get((artifact, metric))
        return None if x is None else (x[0], x[1])

    def for_exp(self, exp_id: str) -> List[ConsequenceEvent]:
        return [self.events[i] for i in self._by_exp.get(exp_id, [])]

    def for_objective(self, objective_id: str) -> List[ConsequenceEvent]:
        return [self.events[i] for i in self._by_obj.get(objective_id, [])]

    def iter_since(self, seq: int) -> Iterator[ConsequenceEvent]:
        for ev in self.events[max(0, int(seq)):]:
            yield ev

    def totals(self, events: Iterable[ConsequenceEvent], *, until: Optional[float] = None,
               min_reliability: float = 0.0) -> Dict[str, Tuple[float, int]]:
        """metric -> (sum of the credited deltas, number of events), over events observed by ``until``; anchors
        without a baseline and unavailable readings contribute nothing (unknown, not 0)."""
        out: Dict[str, Tuple[float, int]] = {}
        for ev in events:
            if ev.delta is None or (until is not None and ev.observed_at > until) or ev.reliability < min_reliability:
                continue
            s, n = out.get(ev.metric, (0.0, 0))
            out[ev.metric] = (s + float(ev.delta), n + 1)
        return out

    def state_dict(self, max_events: int = 20_000) -> Dict[str, Any]:
        """Checkpointable state: the newest ``max_events`` events (the hash chain continues from the head), every
        artifact and the latest reading per (artifact, metric). The full history stays in the ledger file."""
        return {"head": self.head, "n_events": len(self.events),
                "events": [e.to_dict() for e in self.events[-max_events:]],
                "artifacts": dict(self.artifacts),
                "latest": [[a, m, t, v, eid] for (a, m), (t, v, eid) in self._latest.items()],
                "seen": sorted(self._seen)[-200_000:]}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.events = [ConsequenceEvent(**e) for e in d.get("events", [])]
        self.head = str(d.get("head") or GENESIS)
        self.artifacts = {k: dict(v) for k, v in (d.get("artifacts") or {}).items()}
        self._latest = {(a, m): (float(t), float(v), str(eid)) for a, m, t, v, eid in d.get("latest", [])}
        self._seen = set(d.get("seen") or []) | {e.dedup_key for e in self.events}
        self._by_exp, self._by_obj = {}, {}
        for i, ev in enumerate(self.events):
            if ev.origin.get("exp_id"):
                self._by_exp.setdefault(ev.origin["exp_id"], []).append(i)
            if ev.origin.get("objective_id"):
                self._by_obj.setdefault(ev.origin["objective_id"], []).append(i)

    def summary(self) -> Dict[str, Any]:
        kinds: Dict[str, int] = {}
        for ev in self.events:
            kinds[ev.kind] = kinds.get(ev.kind, 0) + 1
        return {"events": len(self.events), "artifacts": len(self.artifacts), "metrics": len(self.registry.metrics),
                "kinds": kinds, "head": self.head[:16]}
