"""cam_live.feedback.obligations — persistent pending measurement obligations with adaptive intervals (directive
section 4).

An obligation says: *the consequences of this artifact (or decision) on these metrics are still arriving; measure
them again later*. It does not measure anything itself. It turns into ordinary ``OutcomeQuery`` objects with a
horizon, which the runtime schedules in its existing pending-outcome queue (``runtime.scheduler.PendingOutcomes``)
and measures through the existing paths — the independent verifier for verifiable / goal-relevant questions, the
environment adapter's ``measure`` for the rest. Only metrics the environment itself declared measurable for that
artifact (its ``expected_outcomes``) are ever re-issued, so an obligation can never widen what is collected or
from where: measurement discovery grants no permission.

Schedule. The first re-measurement follows the environment's own horizon; afterwards the interval grows
geometrically while readings do not change (``grow``) and shrinks while they do (``shrink``), within
[``min_interval_s``, ``max_interval_s``]; an obligation ends at ``horizon_s`` after its origin, after
``max_unchanged`` unchanged readings in a row beyond ``settle_after_s``, when the artifact is removed, or when the
metric is reported unavailable ``max_unavailable`` times. Obligations are persisted (atomic JSON) and carried across
run transitions (:meth:`ObligationBook.carry`), so a consequence that arrives after a strategy was replaced, an
objective ended or the live run restarted still reaches the learner.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..contracts import OutcomeQuery, new_id
from .metrics import atomic_write_json

ACTIVE, DONE, EXPIRED, REMOVED_, UNAVAILABLE_ = "active", "done", "expired", "removed", "unavailable"


@dataclass
class ObligationConfig:
    enabled: bool = False                # off by default: the live run measures exactly as before
    min_interval_s: float = 300.0
    max_interval_s: float = 2 * 86400.0
    grow: float = 2.0
    shrink: float = 0.5
    horizon_s: float = 14 * 86400.0      # how long consequences of one artifact are followed
    settle_after_s: float = 3 * 86400.0  # before this age an unchanged reading does not end the obligation
    max_unchanged: int = 4
    max_unavailable: int = 3
    max_active: int = 512                # bound on concurrently followed (artifact, metric) pairs (oldest end first)
    max_due_per_cycle: int = 16          # re-measurements handed to the runtime per cycle


@dataclass
class Obligation:
    oid: str
    artifact: str
    metric: str
    template: Dict[str, Any]             # the environment's declared OutcomeQuery (without id / time)
    origin: Dict[str, Any]               # feedback.ledger.Origin as a dict
    created_at: float
    next_due: float
    interval_s: float
    status: str = ACTIVE
    readings: int = 0
    unchanged: int = 0
    unavailable: int = 0
    last_value: Optional[float] = None
    last_at: Optional[float] = None
    issued: List[str] = field(default_factory=list)    # query ids handed to the runtime (newest last, bounded)
    outstanding: str = ""                # query id issued and not yet answered ("" = none)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ObligationBook:
    def __init__(self, cfg: Optional[ObligationConfig] = None, path: Optional[str] = None):
        self.cfg = cfg or ObligationConfig()
        self.path = path
        self.items: Dict[str, Obligation] = {}
        self.by_query: Dict[str, str] = {}
        self.counters: Dict[str, int] = {"created": 0, "issued": 0, "answered": 0, "ended": 0}
        if path and os.path.exists(path):
            self.load(path)

    # ------------------------------------------------------------------------------------------- creation
    def open(self, q: OutcomeQuery, *, artifact: str, origin: Mapping[str, Any], now: float,
             first_due: Optional[float] = None) -> Optional[Obligation]:
        """Follow ``q``'s metric for ``artifact`` beyond the environment's own horizon. The environment's query
        itself stays as it is (measured once at its horizon); this obligation re-issues the same question later.
        Returns None when the pair is already followed or the book is full of younger obligations."""
        key = f"{artifact}|{q.metric}"
        if key in self.items and self.items[key].status == ACTIVE:
            return None
        active = [o for o in self.items.values() if o.status == ACTIVE]
        if len(active) >= self.cfg.max_active:
            oldest = min(active, key=lambda o: o.created_at)
            self._end(oldest, EXPIRED)
        t0 = float(origin.get("ts") or now)
        interval = max(self.cfg.min_interval_s, float(q.horizon_s) or self.cfg.min_interval_s)
        tmpl = {k: v for k, v in q.to_dict().items() if k not in ("query_id", "issued_at", "horizon_s")} \
            if hasattr(q, "to_dict") else {"metric": q.metric, "kind": q.kind, "description": q.description,
                                           "goal_relevant": q.goal_relevant, "categories": list(q.categories)}
        ob = Obligation(oid=key, artifact=artifact, metric=q.metric, template=tmpl, origin=dict(origin),
                        created_at=t0, next_due=float(first_due) if first_due is not None
                        else t0 + float(q.horizon_s) + interval, interval_s=interval)
        self.items[key] = ob
        self.counters["created"] += 1
        return ob

    # ------------------------------------------------------------------------------------------- scheduling
    def due(self, now: float) -> List[OutcomeQuery]:
        """Re-measurement questions due now (at most ``max_due_per_cycle``, oldest first). Each obligation has at
        most one question outstanding; an obligation past its horizon ends here."""
        out: List[OutcomeQuery] = []
        ready = sorted((o for o in self.items.values() if o.status == ACTIVE and not o.outstanding
                        and o.next_due <= now), key=lambda o: o.next_due)
        for o in ready:
            if now - o.created_at > self.cfg.horizon_s:
                self._end(o, EXPIRED)
                continue
            if len(out) >= self.cfg.max_due_per_cycle:
                break
            t = dict(o.template)
            q = OutcomeQuery(query_id=new_id("q"), metric=o.metric, kind=t.get("kind", "real"),
                             horizon_s=0.0, issued_at=float(now), description=t.get("description", ""),
                             decision_id=str(o.origin.get("decision_id", "")),
                             experiment_id=t.get("experiment_id", ""), exposure=float(t.get("exposure", 1.0)),
                             categories=list(t.get("categories", [])), goal_relevant=bool(t.get("goal_relevant")))
            o.outstanding = q.query_id
            o.issued = (o.issued + [q.query_id])[-32:]
            self.by_query[q.query_id] = o.oid
            self.counters["issued"] += 1
            out.append(q)
        return out

    def answered(self, query_id: str, value: Optional[float], now: float, *, status: str = "observed"
                 ) -> Optional[Obligation]:
        """Record the answer to a re-measurement and choose the next interval. ``value`` None / status other than
        observed = unavailable (counted, never read as 0); status ``removed`` ends the obligation."""
        oid = self.by_query.pop(query_id, None)
        o = self.items.get(oid) if oid else None
        if o is None:
            return None
        o.outstanding = ""
        self.counters["answered"] += 1
        c = self.cfg
        if status == REMOVED_:
            self._end(o, REMOVED_)
            return o
        if status != "observed" or value is None or not math.isfinite(float(value)):
            o.unavailable += 1
            if o.unavailable >= c.max_unavailable:
                self._end(o, UNAVAILABLE_)
            else:
                o.next_due = now + o.interval_s
            return o
        v = float(value)
        changed = o.last_value is None or v != o.last_value
        o.readings += 1
        o.unchanged = 0 if changed else o.unchanged + 1
        o.interval_s = min(c.max_interval_s, max(c.min_interval_s, o.interval_s * (c.shrink if changed and
                                                                                    o.last_value is not None
                                                                                    else c.grow)))
        o.last_value, o.last_at = v, now
        if o.unchanged >= c.max_unchanged and now - o.created_at >= c.settle_after_s:
            self._end(o, DONE)
        else:
            o.next_due = now + o.interval_s
        return o

    def artifact_removed(self, artifact: str) -> int:
        n = 0
        for o in self.items.values():
            if o.artifact == artifact and o.status == ACTIVE:
                self._end(o, REMOVED_)
                n += 1
        return n

    def _end(self, o: Obligation, status: str) -> None:
        o.status = status
        if o.outstanding:
            self.by_query.pop(o.outstanding, None)
            o.outstanding = ""
        self.counters["ended"] += 1

    def next_due(self) -> Optional[float]:
        ts = [o.next_due for o in self.items.values() if o.status == ACTIVE and not o.outstanding]
        return min(ts) if ts else None

    def pending_for(self, *, objective_id: str = "", strategy: str = "", procedure: str = "") -> List[Obligation]:
        """Active obligations whose origin matches: consequences of this objective / strategy / procedure that are
        still expected (the progress review uses this so an effective strategy is not abandoned merely because its
        feedback has not arrived yet)."""
        out = []
        for o in self.items.values():
            if o.status != ACTIVE:
                continue
            if objective_id and o.origin.get("objective_id") != objective_id:
                continue
            if strategy and o.origin.get("strategy") != strategy:
                continue
            if procedure and o.origin.get("procedure") != procedure:
                continue
            out.append(o)
        return out

    def prune(self, keep_ended: int = 2048) -> None:
        ended = sorted((o for o in self.items.values() if o.status != ACTIVE), key=lambda o: o.created_at)
        for o in ended[:max(0, len(ended) - keep_ended)]:
            self.items.pop(o.oid, None)

    # ------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        return {"version": 1, "items": [o.to_dict() for o in self.items.values()], "by_query": dict(self.by_query),
                "counters": dict(self.counters)}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.items = {x["oid"]: Obligation(**x) for x in d.get("items", [])}
        self.by_query = dict(d.get("by_query") or {})
        self.counters.update({k: int(v) for k, v in (d.get("counters") or {}).items()})

    def save(self, path: Optional[str] = None) -> None:
        p = path or self.path
        if p:
            self.prune()
            atomic_write_json(p, self.state_dict())

    def load(self, path: str) -> None:
        with open(path) as f:
            self.load_state_dict(json.load(f))

    def carry(self, now: float) -> "ObligationBook":
        """The active obligations for a new run of the same lifetime: an outstanding question of the old run is
        re-issued (the old run's queue is gone), everything else carries over unchanged."""
        nb = ObligationBook(self.cfg)
        for o in self.items.values():
            if o.status != ACTIVE:
                continue
            x = Obligation(**o.to_dict())
            if x.outstanding:
                x.outstanding, x.next_due = "", min(x.next_due, now)
            nb.items[x.oid] = x
        nb.counters = dict(self.counters)
        return nb
