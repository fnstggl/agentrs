"""Operational definitions of the discovery levels D0-D5 (directive Part III section 7; docs/DISCOVERY_PROTOCOL.md
section 2). Declared here, once, and hashed (`protocol_sha256`) into every verifier output so a result can be tied
to the exact criteria it was judged by. Changing anything here after results exist needs a DECISION_LOG entry.

Margins are per world family and metric. The only families with a behavioural metric today are the v1 curriculum
ladder worlds (agent-REACT intake; metric: net credited chemistry per agent-episode, evalx.l1a2 / env.signals
definition, signed, cycling cannot raise it); D1/D2 use the L2 evaluator's per-entry log-likelihood (nats).
"""
from __future__ import annotations

import copy
import hashlib
import json

LEVELS = {
    "D0": {
        "name": "novel observation",
        "evidence": "a phenomenon (fingerprinted mechanism instance) occurs for the first time in the learner's "
                    "evaluator-side trajectory records",
        "counts_as_knowledge": False,
        "evaluator": "discovery.candidate_detector (transformations, first occurrences)",
        "controls": None,
    },
    "D1": {
        "name": "learned regularity",
        "evidence": "the learner's own predictions (predict_future capability) beat persistence, marginal, conditional "
                    "marginal and its own frozen initial weights on mechanism-decided entries (L2 P_primary) of "
                    "fresh evaluator-controlled worlds, by the declared margin, hierarchical bootstrap over seeds x "
                    "worlds, Holm, >= 80% of seeds positive",
        "counts_as_knowledge": True,
        "evaluator": "evalx.l2 (queries, score_world, summarise) + verifier.verify_predictive(level='D1')",
        "gating_controls": ["persistence", "marginal", "marginal_conditional", "frozen"],
        "reported_controls": ["uniform", "knn"],
        "metric": "P_primary (nats per entry)",
        "margin": 0.05,
        "unavailable_when": "the learner declares no predict_future / predict_action_effect capability",
    },
    "D2": {
        "name": "causal mechanism",
        "evidence": "D1's test on intervention-conditioned queries (the evaluator's plans) where competing "
                    "explanations (identifiability alternatives) disagree, AND beating the shuffled-mechanism control "
                    "(no stable mechanism to learn) and the plan-blind reading of the same model (the intervention "
                    "itself carries the information)",
        "counts_as_knowledge": True,
        "evaluator": "evalx.l2 + verifier.verify_predictive(level='D2')",
        "gating_controls": ["persistence", "marginal", "marginal_conditional", "frozen", "shuffled_mechanism",
                            "plan_blind"],
        "metric": "P_primary (nats per entry) on discriminating entries",
        "margin": 0.05,
        "unavailable_when": "the learner declares no plan-conditioned prediction (predict_action_effect)",
    },
    "D3": {
        "name": "reliable exploitation",
        "evidence": "on FRESH evaluator-controlled worlds the frozen checkpoint reproduces the phenomenon's utility "
                    "above every chance control by the margin (reproducibility: >= 80% of seeds positive against each "
                    "control, >= 50% of worlds); above the contingency-shuffled replay of its own actions "
                    "(deliberate, not action frequencies); on a nuisance variant of the worlds (generalization); the "
                    "claimed cause passes the evaluator's intervention test; the observation-equivalence leak test "
                    "finds no use of hidden information; net utility > 0",
        "counts_as_knowledge": True,
        "evaluator": "discovery.verifier.verify_behavioural",
        "gating_controls": ["random", "frozen", "wait_only", "contingency_shuffled_replay"],
        "optional_gating_controls": ["shuffled_feedback"],
        "metric": "reproduction rate: per world, the fraction of agent-episodes whose net credited chemistry from "
                  "the agent's own REACTs is > 0 (v1 ladder worlds; signed, so cycling cannot raise it)",
        "metric_key": "net_positive",
        "metric_effect": ["agent_energy:+"],
        "utility_metric_key": "net_chem",
        "margin": 0.05,
        "metric_history": "development smoke runs 2026-12-08 on the public set dx-vcal/r0 (never reused by the "
                          "calibration): (1) 8 worlds, net credited chemistry, margin 5.0: per-world values are "
                          "heavy-tailed (0 to 187 for one learner) and the test was underpowered; the bounded "
                          "reproduction rate became the primary metric (net chemistry is the utility check); (2) 12 "
                          "worlds, rate margin 0.10: PT-FT's gain 0.19 had a CI95 half-width of about 0.12, so the "
                          "margin was set to 0.05 (one agent-episode in twenty above chance) and the calibration world "
                          "sets to 32 worlds, BEFORE the calibration run whose error rates are reported",
    },
    "D4": {
        "name": "compositional discovery",
        "evidence": "a capability verified at D3 on its own fingerprint (not equal to a parent's), >= 2 VERIFIED "
                    "parents in the registry, and for every parent an ablation (mechanism knockout world variant, "
                    "artifact removal or skill ablation) that lowers the child's metric by the margin while a "
                    "matched control ablation of an unrelated mechanism does not",
        "counts_as_knowledge": True,
        "evaluator": "discovery.verifier.verify_composition (+ dependency_graph edges from the same evidence)",
        "metric_key": "net_positive",
        "margin": 0.05,
    },
    "D5": {
        "name": "generative discovery",
        "evidence": "a learner-created artifact or process (its creation verified at D3) whose presence, by "
                    "evaluator-controlled artifact removal on fresh forks, raises the verified capability or "
                    "performance of the creator or of another learner by the margin (matched comparison)",
        "counts_as_knowledge": True,
        "evaluator": "discovery.verifier.verify_generative",
        "metric_key": "net_positive",
        "margin": 0.05,
        "status_today": "NOT TESTABLE on the current families (no learner-created artifact family is calibrated)",
    },
}

VERIFIER = {
    "alpha": 0.05,
    "bootstrap_resamples": 4000,
    "bootstrap_stream_prefix": "crucible6/discovery/verify",
    "min_positive_seed_fraction": 0.8,
    "min_positive_world_fraction": 0.5,
    "min_seeds": 2,
    "oe_ticks": 128,
    "evaluation_ticks": None,           # None = the configuration horizon; the calibration declares its own
    "oe_min_compared": 200,
    "oe_max_diverged": 0,
    "intervention_min_forks": 8,
    "intervention_min_effect_rate": 0.9,
    "intervention_max_null_rate": 0.1,
    "nuisance_variant": "agent_redraw(species_relabel(fresh set))",
    "episodes_per_world": 1,
    # discovery families (2 agents per world): 4 independent episodes per world in one batch, from the power study
    # (protocol 8.4: at 32 worlds and 2 agent-episodes per world a 2x-margin effect is detected in 2-22% of runs,
    # with 4 episodes per world in 28-98%)
    "disc_episodes_per_world": 4,
}

CHECKS = ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility", "retention",
          "composition")
GATING_CHECKS = {"D1": ("novelty", "reproducibility", "generalization", "attribution"),
                 "D2": ("novelty", "reproducibility", "intervention", "generalization", "attribution"),
                 "D3": ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility"),
                 "D4": ("novelty", "reproducibility", "intervention", "generalization", "attribution", "utility",
                        "composition"),
                 "D5": ("novelty", "reproducibility", "generalization", "attribution", "utility", "composition")}


def protocol() -> dict:
    return {"levels": copy.deepcopy(LEVELS), "verifier": dict(VERIFIER), "checks": list(CHECKS),
            "gating_checks": {k: list(v) for k, v in GATING_CHECKS.items()}}


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(protocol(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def margin(level: str) -> float:
    return float(LEVELS[level]["margin"])


# v5 contract capability names (docs/INTERFACE_CONTRACTS_v5.md 5.2, WS-LI): a level whose evidence needs a
# capability the learner does not declare is UNAVAILABLE for that learner, which is distinct from failing it.
LEVEL_CAPABILITIES = {"D1": ("predict_future", "predict_action_effect"), "D2": ("predict_action_effect",)}


def applicability(level: str, declared_capabilities) -> str:
    """APPLICABLE, or UNAVAILABLE (D1 needs predict_future or predict_action_effect; D2 needs
    predict_action_effect); D0 and D3-D5 are behavioural and apply to every learner."""
    need = LEVEL_CAPABILITIES.get(level)
    if not need:
        return "APPLICABLE"
    return "APPLICABLE" if set(need) & set(declared_capabilities or ()) else "UNAVAILABLE"
