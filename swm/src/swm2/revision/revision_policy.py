"""Revision decision by minimum expected loss.

Actions: preserve | add_exception | replace | new_version (incl. reactivating an archived version) | mark_latent |
downweight_source | abstain, plus gather_evidence (an active probe) when its value of information exceeds its cost.

Loss L(action, cause) (rows: action; the action that fits a cause costs 0):

    preserve when a structural revision was needed ...... 0.7   (keeps making the errors)
    preserve <-> downweight_source (H0 vs H4) ............ 0.3   (mild either way: the mechanism is kept)
    a wrong structural revision ......................... 1.0   (corrupts the knowledge)
    abstain ............................................. 0.35  (0 when no candidate explains the data: unknown)

A revision is COMMITTED only when it is the minimum-expected-loss action, its expected loss is <= ``commit_max`` and
the causes it fits have posterior probability >= ``min_p_commit`` (a mild, reversible action such as down-weighting
a source must not be committed on a coin flip before structural alternatives have had data);
otherwise the engine keeps the rule, may probe, and re-decides when more data have arrived.
"""
from __future__ import annotations

from typing import Mapping

from .hypotheses import ALL_CAUSES, primary_cause

ACTIONS = ("preserve", "add_exception", "replace", "new_version", "mark_latent", "downweight_source", "abstain")
FITS = {"H0": "preserve", "H6": "preserve", "H4": "downweight_source", "H2": "add_exception", "H1": "replace",
        "H3": "new_version", "H5": "mark_latent", "unknown": "abstain"}
STRUCTURAL = ("add_exception", "replace", "new_version", "mark_latent")


def action_for(cause: str) -> str:
    if cause == "uncertain":
        return "abstain"
    return FITS[primary_cause(cause)]


def default_loss(action: str, cause: str) -> float:
    target = action_for(cause)
    if action == target:
        return 0.0
    if action == "abstain":
        return 0.35
    if action == "preserve":
        return 0.3 if target == "downweight_source" else 0.7
    if action == "downweight_source":
        return 0.3 if target == "preserve" else 0.7
    return 1.0


class Policy:
    def __init__(self, commit_max: float = 0.2, probe_cost: float = 0.01, loss=default_loss, min_p_commit: float = 0.75):
        self.commit_max, self.probe_cost, self.loss, self.min_p_commit = commit_max, probe_cost, loss, min_p_commit

    def expected_losses(self, cause_post: Mapping[str, float]) -> dict[str, float]:
        return {a: sum(p * self.loss(a, c) for c, p in cause_post.items()) for a in ACTIONS}

    def min_loss(self, cause_post: Mapping[str, float]) -> float:
        return min(self.expected_losses(cause_post).values())

    def decide(self, cause_post: Mapping[str, float]) -> dict:
        el = self.expected_losses(cause_post)
        a = min(ACTIONS, key=lambda k: (el[k], ACTIONS.index(k)))
        fitting = [c for c in cause_post if action_for(c) == a]
        cause = max(fitting, key=lambda c: cause_post[c]) if fitting else "uncertain"
        p_action = sum(cause_post[c] for c in fitting)
        commit = a not in ("preserve", "abstain") and el[a] <= self.commit_max and p_action >= self.min_p_commit
        return {"action": a, "expected_loss": el[a], "cause": cause, "p_cause": cause_post.get(cause, 0.0),
                "p_action": p_action, "commit": commit, "losses": el}


def final_label(cause_post: Mapping[str, float], min_p: float = 0.6) -> tuple[str, float]:
    """Diagnosis when nothing was committed: the MAP cause if it is probable enough, else ``uncertain``."""
    c = max(ALL_CAUSES, key=lambda k: cause_post.get(k, 0.0))
    composite = [k for k in cause_post if "+" in k and cause_post[k] > cause_post.get(c, 0.0)]
    if composite:
        c = composite[0]
    p = cause_post.get(c, 0.0)
    return (c, p) if p >= min_p else ("uncertain", 1.0 - p)
