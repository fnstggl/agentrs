"""Thin adapter to the EXISTING SWM conflict diagnosis (``swm2.consolidation.model.diagnose``), used as a baseline.

The real function is called unchanged on a real ``EvidenceStore``: every observed case becomes one episode
(``t`` = its time, scope ``loan``) with one step ``decide`` whose outcome class is the reported label
(``approve`` / ``reject``). A learned rule is held the way SWM holds knowledge -- as univalent claims, one per branch
of the rule: a threshold rule "approve iff amount < 500" is the two entries ``decide -> approve`` with scope
``where side = below`` and ``decide -> reject`` with ``where side = above`` (``side`` is the rule's own predicate);
exceptions already added are ``where_not`` constraints. Observable conditions offered to ``find_condition``: binned
amount / score (10 bins: SWM conditions on categorical values), region, channel, flag, the feedback source.

The stream's decision is the decision of the branch with the most violated episodes (the branch where the conflict
is); the mapping to causes is ``SWM_TO_CAUSE``.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from swm2.consolidation.evidence import EvidenceStore
from swm2.consolidation.model import Claim, ConsolidationConfig, Decision, diagnose, evaluate
from swm2.knowledge.schema import Scope

from .evidence import Schema
from .hypotheses import CategoricalRule, Mechanism, Threshold

SWM_TO_CAUSE = {"consistent": "H0", "unreliable_observation": "H4", "missing_condition": "H2",
                "overgeneralized": "H2", "environment_changed": "H3", "valid_since": "H3", "possible_change": "H3",
                "latent_condition": "H5", "refuted": "H1", "episode_specific": "H5", "single_conflict": "uncertain"}
# decisions the consolidation engine acts on (a structural change of the knowledge); the others only move confidence
COMMITTING = ("environment_changed", "missing_condition", "overgeneralized", "refuted", "latent_condition")
KEY = "decide"


def side_of(rule: Mechanism, x: Mapping[str, Any]) -> str:
    if isinstance(rule, Threshold):
        return "below" if float(x[rule.feature]) < rule.thr else "above"
    if isinstance(rule, CategoricalRule):
        return "pos" if str(x[rule.feature]) in rule.pos else "neg"
    raise TypeError(type(rule))


def branches(rule: Mechanism) -> list[tuple[str, str]]:
    """(side value, outcome class the rule claims there)."""
    if isinstance(rule, Threshold):
        return [("below", "approve" if rule.below == 1 else "reject"),
                ("above", "reject" if rule.below == 1 else "approve")]
    if isinstance(rule, CategoricalRule):
        return [("pos", "approve"), ("neg", "reject")]
    raise TypeError(type(rule))


def episode_features(x: Mapping[str, Any], source: str, schema: Schema, rule: Mechanism) -> dict[str, str]:
    f: dict[str, str] = {}
    for k, (lo, hi) in schema.numeric.items():
        f[f"{k}_bin"] = str(min(9, max(0, int((float(x[k]) - lo) / (hi - lo) * 10))))
    for k in schema.categorical:
        f[k] = str(x[k])
    f["src"] = str(source)
    f["side"] = side_of(rule, x)
    return f


def build_store(cases: Sequence[tuple[int, Mapping[str, Any], int, str]], schema: Schema,
                rule: Mechanism) -> EvidenceStore:
    recs = []
    for t, x, y, src in cases:
        recs.append({"id": f"ep{t:05d}", "t": int(t), "scope": "loan", "learn": True,
                     "features": episode_features(x, src, schema, rule),
                     "steps": [{"key": KEY, "outcome": "approve" if y == 1 else "reject"}]})
    return EvidenceStore.from_records(recs, source="revision-bench")


def claims_for(rule: Mechanism, exceptions: Mapping[str, Sequence[str]] | None = None) -> list[tuple[Claim, Scope]]:
    wn = {k: list(v) for k, v in (exceptions or {}).items()}
    return [(Claim(KEY, outcome, explicit=True), Scope(where={"side": [side]}, where_not=wn))
            for side, outcome in branches(rule)]


def legacy_decide(store: EvidenceStore, rule: Mechanism, exceptions: Mapping[str, Sequence[str]] | None = None,
                  cfg: ConsolidationConfig | None = None) -> tuple[Decision, dict[str, Any]]:
    """Run the real ``diagnose`` on each branch claim; return the decision of the most-violated branch."""
    cfg = cfg or ConsolidationConfig()
    best = None
    info = {}
    for claim, scope in claims_for(rule, exceptions):
        ev = evaluate(store, claim, scope)
        d = diagnose(store, claim, scope, ev, cfg)
        info[claim.outcome] = {"kind": d.kind, "hold": len(ev.hold), "violate": len(ev.violate)}
        if best is None or len(ev.violate) > best[0]:
            best = (len(ev.violate), d, claim.outcome)
    assert best is not None
    return best[1], {"branch": best[2], "branches": info}
