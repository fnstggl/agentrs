"""cam_live.feedback.metrics — the semantic representation of an environmental measurement (directive section 3).

A ``MetricDescriptor`` says what a number *means*, not what it is worth: key, meaning (the text the shared network
encodes), unit, outcome kind, how successive readings relate (``semantics``), what the number is about (``scope``),
who reported it (``source`` / ``provenance``) and how far it is trusted (``reliability``). It carries no reward
weight and no sign of desirability: whether more views, more replies or a removal is good is not a property of the
metric but of the objective, and is learned (``feedback.value``).

Discovery (``MetricRegistry.discover_*``) only *recognises* measurements in data that an authorized interface already
returned — tool schemas, outcome queries the environment declared, ``Quantity`` items and numeric leaves of structured
results. It never issues a request, never invents a metric, and never turns a missing value into 0. Numeric leaves
whose key looks like an identifier or a time stamp are skipped; path segments that are not plain words (numbers,
hashes, names) are replaced by ``*`` so that no account name or identifier becomes part of a metric key.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..contracts import ActionResult, Observation, OutcomeKind, OutcomeQuery, ToolDescriptor, Trust

METRIC_SCHEMA_VERSION = "1"

# how successive readings of one (artifact, metric) relate
LEVEL = "level"              # a state reading (member count, score): the consequence is the change between readings
CUMULATIVE = "cumulative"    # a running total that should not fall (views); a fall is recorded as a correction
INCREMENT = "increment"      # each reading is itself a change (new replies since the last reading)
EVENT = "event"              # a discrete occurrence (a removal, a complaint, a test failure): value = count
SEMANTICS = (LEVEL, CUMULATIVE, INCREMENT, EVENT)

# what the number is about
SCOPE_ACTION = "action"          # the immediate result of one action (exit status, latency)
SCOPE_ARTIFACT = "artifact"      # something CAM created (a post, a page, a program, a message)
SCOPE_ACCOUNT = "account"        # an account or property CAM operates (followers, site traffic)
SCOPE_OBJECTIVE = "objective"    # the objective's own measured quantity (the verifier's metric)
SCOPE_ENVIRONMENT = "environment"  # the environment at large (a community's activity)
SCOPES = (SCOPE_ACTION, SCOPE_ARTIFACT, SCOPE_ACCOUNT, SCOPE_OBJECTIVE, SCOPE_ENVIRONMENT)

# who reported it (ordered from most to least independent)
PROV_VERIFIER = "verifier"           # the independent verifier (signed)
PROV_PLATFORM = "platform_api"       # an authorized platform API / analytics endpoint
PROV_RESULT = "environment_result"   # the environment adapter's result of an executed action
PROV_OBSERVATION = "observation"     # parsed from an observed page / structured browser observation
PROV_SELF = "self"                   # CAM's own bookkeeping (costs, time); never evidence about the world
PROVENANCES = (PROV_VERIFIER, PROV_PLATFORM, PROV_RESULT, PROV_OBSERVATION, PROV_SELF)
#: prior reliability per provenance (a starting point; ``MetricRegistry.note_conflict`` lowers it on evidence)
PRIOR_RELIABILITY = {PROV_VERIFIER: 0.98, PROV_PLATFORM: 0.9, PROV_RESULT: 0.85, PROV_OBSERVATION: 0.6, PROV_SELF: 0.95}

_WORD = re.compile(r"^[a-z][a-z_]{0,39}$")
_ID_KEY = re.compile(r"(^|_)(id|ids|uuid|guid|hash|sha|token|key|nonce|ts|timestamp|time|date|at|epoch|created|updated|"
                     r"modified|expires|version|seq|index|offset|page|port|code|lat|lon|latitude|longitude)$")


_INSTANCE = re.compile(r"^(?=.*\d)[A-Za-z0-9_\-:]{5,}$|^\d+$|^[0-9a-f]{8,}$")
INSTANCE = "*"


def split_metric(metric: str, ids: Iterable[str] = ()) -> Tuple[str, str]:
    """(metric key shared by every instance, instance) of a metric that names what it is about, e.g.
    ``discord.human_responses.<channel>.<message>`` -> (``discord.human_responses.*.*``, ``<channel>.<message>``),
    ``lab.adopters.from.<action id>`` -> (``lab.adopters.from.*``, ``<action id>``). A segment is an instance when it
    is one of ``ids`` or looks like an identifier (contains a digit and is at least 5 characters, is all digits, or
    is a long hex string). The shared key is what consequence weights and question templates are learned on; the
    instance identifies the artifact."""
    known = {str(i) for i in ids if i}
    shared, inst = [], []
    for seg in str(metric).split("."):
        if seg in known or _INSTANCE.match(seg):
            shared.append(INSTANCE)
            inst.append(seg)
        else:
            shared.append(seg)
    return ".".join(shared), ".".join(inst)


def canonical_segment(seg: Any) -> str:
    """A path segment of a metric key: lower-case plain words survive, anything else (numbers, ids, names) is ``*``."""
    s = str(seg).strip().lower().replace("-", "_").replace(" ", "_")
    return s if _WORD.match(s) else "*"


@dataclass(frozen=True)
class MetricDescriptor:
    key: str                                  # canonical metric key ("reddit.post.score", "sw.tests.passed")
    meaning: str = ""                         # what is measured, in words (input of the semantic encoding)
    unit: str = ""                            # "count", "s", "usd", "fraction", "points", ...
    kind: str = OutcomeKind.REAL
    semantics: str = LEVEL
    scope: str = SCOPE_ACTION
    source: str = ""                          # adapter / platform / tool that reports it
    provenance: str = PROV_RESULT
    reliability: float = 0.85                 # in [0, 1]
    verified: bool = False                    # readings are signed by the independent verifier
    version: str = METRIC_SCHEMA_VERSION

    def text(self) -> str:
        """What the shared network encodes for this metric (meaning first; no value judgement)."""
        parts = [self.meaning or self.key.replace(".", " ").replace("_", " ")]
        if self.unit:
            parts.append(f"unit: {self.unit}")
        parts.append(f"{self.semantics} of the {self.scope}")
        if self.source:
            parts.append(f"reported by {self.source}")
        return "; ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MetricDescriptor":
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in names})


def _finite(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def numeric_leaves(data: Any, prefix: str = "", depth: int = 0, max_depth: int = 4,
                   max_leaves: int = 64) -> List[Tuple[str, float]]:
    """(canonical path, value) of the numeric leaves of a structured payload, skipping identifiers and time stamps.
    Lists are summarised by their length (``<path>.n``) — their items are never enumerated, so no per-person record
    becomes a metric."""
    out: List[Tuple[str, float]] = []

    def walk(x: Any, path: str, d: int) -> None:
        if len(out) >= max_leaves or d > max_depth:
            return
        if isinstance(x, Mapping):
            for k, v in list(x.items())[:128]:
                seg = canonical_segment(k)
                if seg == "*" or _ID_KEY.search(seg):
                    continue
                walk(v, f"{path}.{seg}" if path else seg, d + 1)
        elif isinstance(x, (list, tuple)):
            if path:
                out.append((f"{path}.n", float(len(x))))
        else:
            v = _finite(x)
            if v is not None and path and not (abs(v) >= 1e9 and float(v).is_integer()):   # epoch times, big ids
                out.append((path, v))

    walk(data, prefix, depth)
    return out


class MetricRegistry:
    """The metrics CAM knows, by key. Persisted as one JSON file (atomic replace); carried across runs."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.metrics: Dict[str, MetricDescriptor] = {}
        self.first_seen: Dict[str, float] = {}
        self.n_readings: Dict[str, int] = {}
        self.conflicts: Dict[str, int] = {}
        if path and os.path.exists(path):
            self.load(path)

    # ------------------------------------------------------------------------------------------- registration
    def register(self, m: MetricDescriptor, now: float = 0.0) -> Tuple[MetricDescriptor, bool]:
        """Add ``m`` (returns it and True) or keep the known descriptor (False). A later, more informative description
        of a known key fills only fields the known one leaves empty; reliability and provenance never rise this way."""
        old = self.metrics.get(m.key)
        if old is None:
            self.metrics[m.key] = m
            self.first_seen[m.key] = float(now)
            return m, True
        fill = {f: getattr(m, f) for f in ("meaning", "unit", "source") if not getattr(old, f) and getattr(m, f)}
        if fill:
            old = replace(old, **fill)
            self.metrics[m.key] = old
        return old, False

    def get(self, key: str) -> Optional[MetricDescriptor]:
        return self.metrics.get(key)

    def note_reading(self, key: str) -> None:
        self.n_readings[key] = self.n_readings.get(key, 0) + 1

    def note_conflict(self, key: str, factor: float = 0.8) -> None:
        """Two sources disagreed about the same reading, or a cumulative total fell: reliability decays."""
        m = self.metrics.get(key)
        self.conflicts[key] = self.conflicts.get(key, 0) + 1
        if m is not None:
            self.metrics[key] = replace(m, reliability=max(0.05, m.reliability * float(factor)))

    # ------------------------------------------------------------------------------------------- discovery
    def from_query(self, q: OutcomeQuery, *, source: str = "", verified: bool = False, now: float = 0.0
                   ) -> MetricDescriptor:
        """A metric the environment (or CAM) declared as an outcome query."""
        prov = PROV_VERIFIER if verified else PROV_RESULT
        scope = SCOPE_OBJECTIVE if q.goal_relevant else SCOPE_ACTION
        sem = INCREMENT if q.kind == OutcomeKind.COUNT and not q.goal_relevant else LEVEL
        m = MetricDescriptor(key=q.metric, meaning=q.description, unit="count" if q.kind == OutcomeKind.COUNT else "",
                             kind=q.kind, semantics=sem, scope=scope, source=source, provenance=prov,
                             reliability=PRIOR_RELIABILITY[prov], verified=verified)
        return self.register(m, now)[0]

    def discover_tool(self, tool: ToolDescriptor, now: float = 0.0) -> List[MetricDescriptor]:
        """Metrics a tool's schema says it reports: ``arg_schema["x-metrics"]`` (a list of descriptor dicts) — the
        extension point a harness adapter uses to declare what its measurement tools return. Nothing is inferred
        from free text."""
        out = []
        for d in (tool.arg_schema or {}).get("x-metrics", []) or []:
            if isinstance(d, Mapping) and d.get("key"):
                d = dict(d)
                d.setdefault("source", tool.name)
                d.setdefault("provenance", PROV_PLATFORM if tool.side_effects == "external_read" else PROV_RESULT)
                d.setdefault("reliability", PRIOR_RELIABILITY.get(d["provenance"], 0.5))
                out.append(self.register(MetricDescriptor.from_dict(d), now)[0])
        return out

    def discover_observation(self, obs: Observation, *, prefix: str = "", now: float = 0.0,
                             structured: bool = True) -> List[Tuple[MetricDescriptor, float]]:
        """(descriptor, value) of every measurement an observation carries: its ``Quantity`` items and, when
        ``structured``, the numeric leaves of ``obs.data`` (an authorized API or structured browser payload)."""
        prov = {Trust.VERIFIER: PROV_VERIFIER, Trust.SELF: PROV_SELF}.get(obs.provenance.trust, PROV_OBSERVATION
                                                                           if obs.kind in ("page", "image")
                                                                           else PROV_RESULT)
        src = obs.provenance.source or ""
        out: List[Tuple[MetricDescriptor, float]] = []
        for q in obs.quantities:
            v = _finite(q.value)
            if v is None or not q.name:
                continue
            key = ".".join(canonical_segment(s) for s in str(q.name).split("."))
            m = MetricDescriptor(key=(prefix + key) if prefix else key, meaning="", unit=q.unit, kind=q.kind,
                                 semantics=LEVEL, scope=SCOPE_ACTION, source=src, provenance=prov,
                                 reliability=PRIOR_RELIABILITY[prov], verified=prov == PROV_VERIFIER)
            out.append((self.register(m, now)[0], v))
        if structured and isinstance(obs.data, Mapping) and obs.data:
            base = canonical_segment(src.split(":")[0]) if src else "data"
            for path, v in numeric_leaves(obs.data, prefix=(prefix + base) if prefix else base):
                m = MetricDescriptor(key=path, meaning="", semantics=LEVEL, scope=SCOPE_ACTION, source=src,
                                     provenance=prov, reliability=PRIOR_RELIABILITY[prov] * 0.9)
                out.append((self.register(m, now)[0], v))
        return out

    def discover_result(self, result: ActionResult, now: float = 0.0) -> List[Tuple[MetricDescriptor, float]]:
        """Measurements in an executed action's result (its observations) and the metrics its declared outcome
        queries name (descriptors only: their values arrive later, through the obligations or the verifier)."""
        out: List[Tuple[MetricDescriptor, float]] = []
        for q in result.expected_outcomes:
            self.from_query(q, source="environment", now=now)
        for o in result.observations:
            out.extend(self.discover_observation(o, now=now))
        return out

    # ------------------------------------------------------------------------------------------- persistence
    def schema_hash(self) -> str:
        blob = json.dumps({k: self.metrics[k].to_dict() for k in sorted(self.metrics)}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def state_dict(self) -> Dict[str, Any]:
        return {"version": METRIC_SCHEMA_VERSION, "metrics": {k: m.to_dict() for k, m in self.metrics.items()},
                "first_seen": dict(self.first_seen), "n_readings": dict(self.n_readings),
                "conflicts": dict(self.conflicts)}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.metrics = {k: MetricDescriptor.from_dict(v) for k, v in (d.get("metrics") or {}).items()}
        self.first_seen = {k: float(v) for k, v in (d.get("first_seen") or {}).items()}
        self.n_readings = {k: int(v) for k, v in (d.get("n_readings") or {}).items()}
        self.conflicts = {k: int(v) for k, v in (d.get("conflicts") or {}).items()}

    def save(self, path: Optional[str] = None) -> None:
        path = path or self.path
        if not path:
            return
        atomic_write_json(path, self.state_dict())

    def load(self, path: str) -> None:
        with open(path) as f:
            self.load_state_dict(json.load(f))


def atomic_write_json(path: str, obj: Any) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
