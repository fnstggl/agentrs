"""Proposed L3 protocol (workstream EL; single definition, hashed into the proposed registry entry; a scorer refuses a
different hash). PROPOSED, NOT REGISTERED: the lead registers it (and may change it) before any sealed run.

L3 (ACCEPTANCE_MANIFEST): "Two or more learners acquire a useful communication protocol without supplied semantics."
Operationalised on ONE declared family / level (contract v3 section 5, on the v2-off base, D6-30), with independent
Track A learners (PopLearner mode "independent": one parameter set, optimiser and RNG per body; the only route between
them is the world), the declared cooperative signal team_intake (D6-25), the meaning-free PRIMARY statistics of
contract 8.5 / evalx.comm.decision.l3_template (ruling M9) with the additions listed in DECISION, and a sealed
evaluation set minted after training (as L1-C).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import m3_families as MF  # noqa: E402
import m3_pilot as MP  # noqa: E402

FAMILY = "F2_assay_novice"
LEVEL = 0
EXPERIMENT_ID = f"L3-A-{FAMILY}-L{LEVEL}-v2off-independent-team_intake-v1"
PROTOCOL_VERSION = 1
SIGNAL = "team_intake"
LEARNER_SEEDS = (0, 1, 2, 3, 4)
HP = dict(MP.HP)
SYM_ENT_COEF = MP.SYM_ENT
N_WORLDS_PARALLEL = MP.N_WORLDS
BUDGET_AGENT_STEPS = 50_000_000                      # per learner seed and arm (C0 and C5 each)
N_TRAIN_WORLDS = 1024
N_SEALED_WORLDS = 128
SEALED_CANDIDATES_FACTOR = 40
EVAL_EPISODES = 2
CIC_K = 8
CIC_MAX_RECORDS = 400
SEALED_DIR = "/root/.crucible6_sealed/l3"
RUNS_ROOT = "/workspace/crucible6-runs/l3"

DECISION = {
    "template": "evalx.comm.decision.l3_template / evaluate_l3 (contract 8.5, ruling M9), plus (c') and the per-seed "
                "rule below",
    "outcome_Y": "team net chemical energy per world episode: sum over the world's agents of "
                 "env.signals.intake_energy over the world's first episode on a sealed world (death of every agent or "
                 "the horizon), mean over EVAL_EPISODES policy-sampling repeats; one value per (learner seed, world)",
    "alpha": 0.05,
    "bootstrap_resamples": 10_000,
    "bootstrap": "evalx.stats.hierarchical_bootstrap over learner seeds x sealed worlds (crossed), percentile 95% CI, "
                 "one-sided p for H0: diff <= delta_Y",
    "delta_Y": None,                                   # fixed from the validation pilots (EL_M3_pilots.md)
    "a_task_benefit": "Y(C0) - Y(c) > delta_Y for c in C1 (ablated), C2 (shuffled), C3 (random from the pooled "
                      "marginal), on the C0 checkpoints; Holm over the three",
    "c_causal_influence": "mean listener CIC (JS divergence of the listener's action distribution under K = 8 "
                          "counterfactual messages from P_hat(M), PopLearner.policy_dist + env.intervention hook) "
                          "per (seed, evaluation episode): hierarchical CI lower bound > 0",
    "c_prime_causal_influence_vs_C5": None,            # C6-COMM-1(a): CIC(C0-trained) - CIC(C5-trained) > cic_min
    "d_learned": "Y_trained(C0) - Y_init(C0) > delta_Y and Y(C0) - Y(C5) > delta_Y (C5: matched-compute training with "
                 "receivers always given silence, same seeds, worlds, budget); Holm over the two",
    "population": "mode independent, 2 bodies (scout/forager or assay/novice); shared-policy runs are report-only",
    "per_seed": "at least 4 of the 5 learner seeds individually have Y(C0) - Y(C1) > 0 (mean over sealed worlds)",
    "secondary_reported_not_gating": ["I(M; Z) vs a 1000-permutation null that permutes Z at the WORLD level "
                                      "(C6-COMM-1(b)) for Z = the world's fuel species (m3_families.fuel_species; "
                                      "evaluator-side meaning)", "H(M)", "silence fraction",
                                      "speaker-slot MI", "C1-C3 per condition means", "survival ticks"],
    "verdict": "PASS iff (a), (c), (c'), (d), the population rule and the per-seed rule all hold; INVALID if any "
               "validity check fails (missing (seed, world) cell, mismatched checkpoints, seal or code-tree check); "
               "otherwise FAIL",
}


def protocol() -> dict:
    return {"experiment": EXPERIMENT_ID, "protocol_version": PROTOCOL_VERSION, "track": "A",
            "acceptance": "L3", "family": FAMILY, "level": LEVEL, "config": MF.cfg_record(FAMILY, LEVEL),
            "families_module_sha256": hashlib.sha256((HERE / "m3_families.py").read_bytes()).hexdigest(),
            "ladder_source_sha256": hashlib.sha256((HERE.parent / "src/crucible6/env/ladder.py").read_bytes()).hexdigest(),
            "signal": SIGNAL, "learner": "pop_ppo_rnn (crucible6.learn.pop.PopLearner, make_pop_train)",
            "population": "independent", "hp": HP, "sym_ent_coef": SYM_ENT_COEF, "learner_seeds": list(LEARNER_SEEDS),
            "n_worlds_parallel": N_WORLDS_PARALLEL, "budget_agent_steps": BUDGET_AGENT_STEPS,
            "n_train_worlds": N_TRAIN_WORLDS, "n_sealed_worlds": N_SEALED_WORLDS,
            "sealed_candidates": N_SEALED_WORLDS * SEALED_CANDIDATES_FACTOR, "eval_episodes": EVAL_EPISODES,
            "cic": {"K": CIC_K, "max_records_per_seed": CIC_MAX_RECORDS}, "decision": DECISION}


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(protocol(), sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
