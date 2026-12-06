"""L1-C protocol (single definition, hashed into the registry entry; the scorer refuses a different hash).

L1-C: Track A elementary control on DECLARED curriculum level 0 (crucible6.env.ladder; structural filter on generated
and normally admitted worlds), with the DECLARED environment signal `intake` (D6-22: net chemical energy credited by
the agent's own successful REACTs; a resource signal, NOT observation-only learning), plain recurrent PPO from random
initialisation. Metric definitions, statistics code and sealing procedure are L1-A2's (crucible6.evalx.l1a2*),
with the lead's L1-C rulings (2026-12-06):

* PRIMARY metric ep_net_chem (the L1-A2 attribution; its per-tick credit is crucible6.env.signals.intake_energy, the
  single definition, cross-checked against evalx.l1a2.react_attribution on every tick). Tests: trained vs random,
  frozen and WAIT-only, each with minimum effect 25 (not lowered), hierarchical bootstrap over learner seeds x sealed
  worlds (evalx.l1a2.hierarchical_replicates), Holm over the 3 tests; PLUS at least 4 of the 5 learner seeds
  individually positive vs random (seed mean over sealed worlds minus the random arm's mean > 0).
* Survival (ep_len) is REPORTED with its CI vs every control, NOT gating: the intake signal does not reward
  frugality, and the WAIT-only survival gate of L1-A2 existed to stop survival-by-inaction, which cannot raise
  ep_net_chem (inaction acquires exactly 0).
* Budget 50M agent-steps per seed, 5 seeds; level-0 training pool of 1,024 worlds; the level-0 validation pool used
  by the pilots is disjoint and never used by the registered runs.
* Sealing exactly as L1-A2: a NEW 256-bit salt minted by the evaluator procedure only AFTER training ends, sealed
  pool only under /root/.crucible6_sealed/l1c/ (0700/0600), level-0 selection applied to the salt-derived candidate
  seeds, scored by a separate evaluator process (scripts/l1c_score.py) that never trains; nothing sealed exists
  during training (training runs use l1_run.py --train-only and hold no salt).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import l1_common as C  # noqa: E402
from crucible6.env import ladder  # noqa: E402
from crucible6.evalx import l1a2 as P  # noqa: E402

EXPERIMENT_ID = "L1-C-L0-ppo_rnn-intake-v1"
PROTOCOL_VERSION = 1
LEVEL = 0
CFG = ladder.level_cfg(LEVEL)
MODE = "intake"
HORIZON = CFG.horizon
LEARNER = "ppo_rnn"
LEARNER_SEEDS = (0, 1, 2, 3, 4)
PPO = dict(C.PPO)                                   # the L1 pilot hyperparameters (ent_coef 0.05), anneal over budget
BUDGET_AGENT_STEPS = 50_000_000
N_WORLDS_PARALLEL = 64
N_TRAIN_WORLDS = 1024
N_SEALED_WORLDS = 128
SEALED_CANDIDATES_FACTOR = 30                       # candidate seeds derived from the salt before level selection
EVAL_EPISODES = P.EVAL_EPISODES                     # 2
WAIT_EPISODES = P.WAIT_EPISODES                     # 1
SEALED_DIR = "/root/.crucible6_sealed/l1c"
RUNS_ROOT = "/workspace/crucible6-runs/l1c"
CANDIDATE = "trained"
CONTROLS = ("random", "frozen", "wait_only")

DECISION = {
    "alpha": 0.05,
    "ci": "two-sided 95% percentile interval of the hierarchical bootstrap distribution of (candidate - control)",
    "bootstrap_resamples": 10_000,
    "bootstrap_stream": "crucible6/L1-C/bootstrap/v1",
    "min_effect": {"ep_net_chem": 25.0, "ep_len": 0.0},
    "tests": [["ep_net_chem", "random"], ["ep_net_chem", "frozen"], ["ep_net_chem", "wait_only"]],
    "multiplicity": "Holm-Bonferroni over the 3 ep_net_chem tests",
    "per_seed": {"metric": "ep_net_chem", "control": "random", "min_positive_seeds": 4, "n_seeds": 5,
                 "rule": "learner seed s is positive iff mean over the sealed worlds of trained_s minus the random "
                         "arm's mean (over its seeds and the worlds) is > 0"},
    "survival": {"metric": "ep_len", "status": "REPORTED, NOT GATING",
                 "reason": "the declared intake signal does not reward frugality; the L1-A2 WAIT-only survival gate "
                           "existed to stop survival-by-inaction, which cannot raise ep_net_chem (inaction acquires "
                           "exactly 0)",
                 "reported": "means and hierarchical-bootstrap CIs of (trained - control) for random, frozen and "
                             "WAIT-only, margin 0, no test"},
    "verdict": "PASS iff all 3 ep_net_chem tests pass (Holm p < alpha AND CI95 lower bound - 25 > 0) AND >= 4 of 5 "
               "seeds are individually positive vs random; INVALID if any validity check fails (unrecorded "
               "agent-episode, any attribution or credit mismatch, survival bound violated); otherwise FAIL",
}


def protocol() -> dict:
    return {
        "experiment": EXPERIMENT_ID, "protocol_version": PROTOCOL_VERSION, "track": "A",
        "curriculum_level": {"level": LEVEL, **ladder.describe(),
                             "predicate": "crucible6.env.ladder.matches (sha256 of env/ladder.py recorded below)"},
        "ladder_source_sha256": hashlib.sha256((Path(ladder.__file__)).read_bytes()).hexdigest(),
        "config": json.loads(CFG.to_json()), "horizon": HORIZON, "signal_mode": MODE,
        "signal_definition": "crucible6.env.signals.intake_energy / 16 (D6-22)",
        "learner": LEARNER, "ppo": PPO, "learner_seeds": list(LEARNER_SEEDS),
        "budget_agent_steps_per_seed": BUDGET_AGENT_STEPS, "n_worlds_parallel": N_WORLDS_PARALLEL,
        "n_train_worlds": N_TRAIN_WORLDS,
        "train_seed_rule": "the first 1,024 of crucible6.env.ladder.train_seeds(0, 20480) whose worlds match level 0 "
                           "and are admitted (WorldPool.build_selected)",
        "n_sealed_worlds": N_SEALED_WORLDS, "sealed_candidates": N_SEALED_WORLDS * SEALED_CANDIDATES_FACTOR,
        "sealed_seed_rule": "candidates_i = sha256('crucible6/L1-C-L0-ppo_rnn-intake-v1/sealed/<salt>/<i>')[:4] "
                            "little-endian | 2**31, first 3,840 distinct; the sealed set = the first 128 candidates "
                            "(in order) whose worlds match level 0 and are admitted",
        "eval_episodes": EVAL_EPISODES, "wait_episodes": WAIT_EPISODES,
        "policy_key_rule": "L1-A2's (evalx.l1a2.policy_key_int)",
        "candidate": CANDIDATE, "controls": list(CONTROLS), "primary": ["ep_net_chem"], "decision": DECISION,
        "unit": "an agent's first episode on a sealed world (death or horizon); per-(seed, world) score = mean over "
                "the world's agents and its eval episodes",
    }


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(protocol(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def decide(scores: dict) -> dict:
    """scores: metric -> arm -> [S_arm, W]. Applies DECISION with the L1-A2 statistics code."""
    d = P.decide(scores, DECISION, candidate=CANDIDATE)
    t = d["tests"]["ep_net_chem_vs_random"]
    per_seed = t["per_candidate_seed_delta"]
    n_pos = int(sum(1 for x in per_seed if x > 0))
    seed_rule = {"per_seed_delta_vs_random": per_seed, "positive_seeds": n_pos,
                 "required": DECISION["per_seed"]["min_positive_seeds"],
                 "pass": bool(n_pos >= DECISION["per_seed"]["min_positive_seeds"])}
    surv = {"ep_len": {}}
    if "ep_len" in scores:
        n = int(DECISION["bootstrap_resamples"])
        reps = P.hierarchical_replicates(scores["ep_len"], n, f"{DECISION['bootstrap_stream']}/ep_len")
        for c in CONTROLS:
            dd = reps[CANDIDATE] - reps[c]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            surv["ep_len"][c] = {"delta": float(np.mean(scores["ep_len"][CANDIDATE]) - np.mean(scores["ep_len"][c])),
                                 "ci95": [float(lo), float(hi)], "gating": False}
    verdict = "PASS" if (d["verdict"] == "PASS" and seed_rule["pass"]) else "FAIL"
    return {"verdict": verdict, "tests": d["tests"], "per_seed_rule": seed_rule, "survival_reported": surv,
            "alpha": d["alpha"], "bootstrap_resamples": d["bootstrap_resamples"]}
