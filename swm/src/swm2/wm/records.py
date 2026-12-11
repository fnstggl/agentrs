"""Core records of the predictive world model: transitions, queries, predictions, surprise events.

Everything here is what an agent can observe. A ``Transition`` holds the observable features of the state *before*
an action (built by an observable-state tracker such as :class:`swm2.wm.features.EpisodeState`), the action and its
arguments, and the observed outcome fields (the prediction *targets*). No simulator state is ever stored.

Outcome fields (targets) used by the extractors in this package:

* ``status`` -- ``"ok"`` or ``"err:<masked error template>"`` (an error class);
* ``shape``  -- the return shape: ``"obj{k1,k2,...}"`` for JSON objects, ``"list"``, or ``"text:<masked text>"``;
* ``effect:<entity>.<attr>`` -- an attribute change of a known entity caused by the action (``+k`` for list growth);
* ``reward`` -- the scalar feedback the protocol gives for the episode, attached to its decision transition.

Any other string key is accepted: the world model is target-agnostic.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from typing import Any

MISSING: Any = type("_Missing", (), {"__repr__": lambda self: "MISSING", "__bool__": lambda self: False})()


def vkey(v: Any) -> str:
    """Canonical, hashable key for an outcome value (values may be lists or dicts)."""
    return json.dumps(v, sort_keys=True, default=str)


def unkey(k: str) -> Any:
    return json.loads(k)


_ID_PREFIX = re.compile(r"^([A-Za-z#]{1,8})[-_#]?\d")


def flatten_args(args: Any, prefix: str = "args") -> dict[str, Any]:
    """Flatten action arguments into ``args.<name>`` features. Lists become ``#len`` plus their first scalar."""
    out: dict[str, Any] = {}
    if not isinstance(args, dict):
        if args not in (None, ""):
            out[prefix + "#raw"] = str(args)[:200]
        return out
    for k, v in args.items():
        p = f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(flatten_args(v, p))
        elif isinstance(v, list):
            out[p + "#len"] = len(v)
            if v and not isinstance(v[0], (dict, list)):
                out[p + "[0]"] = v[0]
        else:
            out[p] = v
            if isinstance(v, str):
                m = _ID_PREFIX.match(v)
                if m:  # typed identifiers (TXN-123, #W81, ACC_9): the type tag is a categorical feature
                    out[p + "#prefix"] = m.group(1)
    return out


def make_view(pre: dict[str, Any], action: str, args: dict[str, Any], t: float | None) -> dict[str, Any]:
    """The flat feature view that hypotheses are evaluated on: state features + action + flattened args + time."""
    x = dict(pre)
    x.update(flatten_args(args))
    x["action"] = action
    if t is not None:
        x["t"] = t
    return x


@dataclasses.dataclass
class Query:
    """A (possibly hypothetical) situation to predict: observable features, action, arguments, time."""

    pre: dict[str, Any]
    action: str
    args: dict[str, Any] = dataclasses.field(default_factory=dict)
    t: float | None = None
    _view: dict[str, Any] | None = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def view(self) -> dict[str, Any]:
        if self._view is None:
            self._view = make_view(self.pre, self.action, self.args, self.t)
        return self._view

    def with_changes(self, *, pre: dict[str, Any] | None = None, action: str | None = None,
                     args: dict[str, Any] | None = None, t: float | None = None) -> "Query":
        return Query(pre=dict(self.pre if pre is None else pre), action=self.action if action is None else action,
                     args=dict(self.args if args is None else args), t=self.t if t is None else t)

    def to_dict(self) -> dict[str, Any]:
        return {"pre": self.pre, "action": self.action, "args": self.args, "t": self.t}


@dataclasses.dataclass
class Transition:
    """One observed step. ``pre`` holds only agent-observable features; ``outcome`` the observed targets."""

    id: str
    episode: str
    step: int
    action: str
    args: dict[str, Any]
    pre: dict[str, Any]
    outcome: dict[str, Any]
    t: float | None = None
    obs: str = ""  # raw observation excerpt, for audit and documentation constants; never a feature
    env: str = ""
    source: dict[str, Any] = dataclasses.field(default_factory=dict)

    def query(self) -> Query:
        return Query(pre=self.pre, action=self.action, args=self.args, t=self.t)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Transition":
        return cls(**{k: d[k] for k in (f.name for f in dataclasses.fields(cls)) if k in d})


@dataclasses.dataclass
class TargetPrediction:
    """Prediction for one outcome field. ``value`` is the best guess even when ``abstained`` (then it is tentative)."""

    target: str
    value: Any = None
    has_value: bool = False
    dist: dict[str, float] = dataclasses.field(default_factory=dict)  # vkey(value) -> p ; "<new>" = unseen value
    confidence: float = 0.0
    abstained: bool = True
    reason: str = ""
    hypothesis_ids: list[str] = dataclasses.field(default_factory=list)  # hypotheses backing ``value``
    evidence_ids: list[str] = dataclasses.field(default_factory=list)  # transition ids supporting them
    alternatives: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # competing hypotheses
    n_applicable: int = 0
    source: str = "none"  # rules | program | none

    def p(self, value: Any, floor: float = 1e-3) -> float:
        return max(floor, self.dist.get(vkey(value), self.dist.get("<new>", 0.0)))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Prediction:
    action: str
    args: dict[str, Any]
    t: float | None
    targets: dict[str, TargetPrediction]

    def __getitem__(self, target: str) -> TargetPrediction:
        return self.targets[target]

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "args": self.args, "t": self.t,
                "targets": {k: v.to_dict() for k, v in self.targets.items()}}

    def to_contract(self) -> dict[str, Any]:
        """The shape promised in report/ARCHITECTURE_V2.md §3.1 (``Prediction``)."""
        st = self.targets.get("status")
        effects = []
        for k, tp in self.targets.items():
            if k.startswith("effect:") and tp.has_value:
                ent, _, attr = k[len("effect:"):].partition(".")
                effects.append({"entity": ent, "attr": attr, "value": tp.value, "p": tp.confidence})
        rule_ids = sorted({h for tp in self.targets.values() for h in tp.hypothesis_ids})
        confs = [tp.confidence for tp in self.targets.values() if tp.has_value]
        return {
            "action": self.action, "args": self.args,
            "outcome_dist": {unkey(k) if k != "<new>" else k: v for k, v in (st.dist if st else {}).items()},
            "effects": effects,
            "return_shape": self.targets["shape"].value if "shape" in self.targets else None,
            "feedback": self.targets["reward"].value if "reward" in self.targets else None,
            "rule_ids": rule_ids,
            "confidence": min(confs) if confs else 0.0,
            "source": "rules" if rule_ids else "prior",
        }


SURPRISE_KINDS = ("mispredicted", "novel", "hypothesis_refuted", "drift_suspected")


@dataclasses.dataclass
class SurpriseEvent:
    """A discrepancy between what the model expected and what was observed (or a structural change it implies)."""

    id: str
    kind: str  # one of SURPRISE_KINDS
    transition_id: str
    target: str
    action: str
    t: float | None
    observed: Any = None
    predicted: Any = None
    p_observed: float | None = None
    score: float = 0.0  # -log2 p(observed); 0 for structural events
    hypothesis_ids: list[str] = dataclasses.field(default_factory=list)  # contradicted / refuted / drifting
    new_hypothesis_ids: list[str] = dataclasses.field(default_factory=list)  # proposed in response
    details: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def contract_kind(self) -> str:
        """Map to the contract's kinds {error, effect, return, missing-effect, feedback}."""
        if self.target == "status":
            return "error"
        if self.target.startswith("effect:"):
            return "missing-effect" if self.observed is None else "effect"
        if self.target == "shape":
            return "return"
        return "feedback"

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["contract_kind"] = self.contract_kind
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SurpriseEvent":
        return cls(**{k: d[k] for k in (f.name for f in dataclasses.fields(cls)) if k in d})


def bits(p: float) -> float:
    return -math.log2(max(p, 1e-12))
