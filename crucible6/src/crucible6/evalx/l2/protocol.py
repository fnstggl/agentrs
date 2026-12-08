"""Declared L2 evaluation protocol pieces (contract v4 7.1 / 7.2; D6-72; D6-74 rulings 1-6): the primary P, the
primary query set, the gating and reported controls of P and I, and the decision-rule template (l2.stats.decide).

The margins (min_effect) and the bootstrap stream of a registered experiment are set by the lead at registration
(from a frozen development gate); `decision_template` leaves the margins unset and `stats.decide` refuses to run
without them.
"""
from __future__ import annotations

import copy

PRIMARY_P = "P_primary"
PRIMARY_P_DEFINITION = ("mean log-likelihood (log max(q, ll_floor)) of the realised bins over the registered entries "
                        "(cell x channel, at the query's h) of the discriminating queries of the primary query set "
                        "where at least one identifiability alternative's realised bin differs from the true "
                        "program's (D6-74 ruling 4); pooled over entries, per world for the statistics")
# D6-74 ruling 5: the lab source is the primary query set (common to every predictor: paired comparisons);
# learner-actor forks (per arm) and random-policy forks are reported.
PRIMARY_SOURCES = ("lab",)
REPORTED_SOURCES = ("random", "learner")

# arms (names used in score tables: arm -> [S_arm seeds, W worlds])
CANDIDATE = "trained"
# P gating controls (contract 7.2 + D6-72 ruling 2 + D6-74 ruling 4): the trained learner's P_primary must exceed each
P_GATING_CONTROLS = ("frozen", "model_free_probe", "shuffled_mechanism", "persistence", "marginal",
                     "marginal_conditional")
P_REPORTED_CONTROLS = ("uniform", "knn", "action_blind")
# I gating controls (contract 7.2: random, frozen, shuffled-mechanism); WAIT-only is reported (its I is 0 by
# construction). D6-74 ruling 1: I is not registrable until the L2 family variant gates agent intake.
I_GATING_CONTROLS = ("random", "frozen", "shuffled_mechanism")
I_REPORTED_CONTROLS = ("wait_only",)
# controls whose seed s is paired with the candidate's seed s (frozen_s = the initial weights of trained_s)
PAIRED_BY_SEED = ("frozen",)

# arms that need trained learners or WS-CD generator support (D6-74 (e): not built by the evaluator)
NOT_BUILT_HERE = ("model_free_probe", "shuffled_mechanism", "action_blind")

_TEMPLATE = {
    "alpha": 0.05,
    "ci": "two-sided 95% percentile interval of the hierarchical bootstrap distribution of (candidate - control)",
    "bootstrap_resamples": 10_000,
    "bootstrap_stream": None,                     # set at registration, e.g. "crucible6/L2/<experiment>/bootstrap/v1"
    "min_effect": {"P": None, "I": None},         # set at registration (frozen development gate)
    "tests": {"P": [[CANDIDATE, c] for c in P_GATING_CONTROLS], "I": [[CANDIDATE, c] for c in I_GATING_CONTROLS]},
    "multiplicity": "Holm-Bonferroni within each metric (P tests; I tests); L2 passes only if both halves pass",
    "per_seed": {"min_positive_seeds": 4, "n_seeds": 5, "controls": "every gating control",
                 "rule": "learner seed s is positive against control c iff mean over worlds of trained_s minus "
                         "(c_s when c is paired by seed, else the mean of c over its seeds and worlds) is > 0"},
    "pass": "a test passes iff Holm-adjusted p < alpha, ci95 lower bound - margin > 0 and the per-seed rule holds; "
            "a metric passes iff all its gating tests pass; a missing gating arm makes the metric INCOMPLETE",
}


def decision_template() -> dict:
    return copy.deepcopy(_TEMPLATE)
