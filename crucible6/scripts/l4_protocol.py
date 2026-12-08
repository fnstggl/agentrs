"""L4-T protocol (single definition, hashed into the registry entry; the target runner and the scorer refuse a
different hash).

L4-T-L0toL1-ppo_rnn-intake-v1 (D6-71): transfer of a level-0 intake learner (the L1-C recipe, fresh learner seeds
20-24) to curriculum level 1 (the default generator configuration with the level-1 predicate: sparse deposits, no
abundance guarantee). A resource signal (`intake`, D6-22), not observation-only learning; Track A; Track D excluded.

Arms (identical target side: intake on the level-1 training pool, fresh Adam, lr annealed over the target budget,
l1_common.PPO, 4 devices, 64 world slots):
* GATING
  * ptft    - the source's final parameters;
  * scratch - the source's own random initialisation (its sha256 must equal the one recorded at source training);
  * permft  - the source's parameters with every tensor permuted (np.random.default_rng(70_000 + 100 * seed + leaf
              index) over the leaves in jax.tree_util.tree_flatten order).
* REPORTED
  * shufft  - the SHUF source (same recipe, seeds and inits; each rollout batch's intake reward permuted across agents
              and time before the update, FusedTrainer(shuffle_feedback=True)), then the identical target side;
  * l1ref   - level-1 training from the source-seed init at the source budget (50M), seeds 20 and 21 (transfer ratio
              and total-compute comparison);
  * zero-shot: zs_pt (source), zs_perm (permuted source), zs_shuf (SHUF source), frozen (the init), random,
    wait_only;
  * mid-budget checkpoints (u = 160) of ptft / scratch / permft / shufft for AUC.

Decision (D6-71 (e)): PASS iff
  (1) ptft - scratch > 15 and (2) ptft - permft > 15 in net chemical energy per agent-episode, each with the
      hierarchical-bootstrap CI95 lower bound > 15 and the Holm-adjusted (over the 2 tests) one-sided p < 0.05;
  (3) >= 4 of the 5 learner seeds individually positive vs SCRATCH (paired by seed: ptft_s - scratch_s > 0);
  (4) every validity check passes (else INVALID).
Pre-declared reading (D6-71 (c)): if shufft - scratch also has its CI95 lower bound > 15, the scope note must say that
the transferred content is not shown to depend on feedback contingency.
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

EXPERIMENT_ID = "L4-T-L0toL1-ppo_rnn-intake-v1"
SOURCE_EXPERIMENT_ID = EXPERIMENT_ID + "/source"
SHUF_EXPERIMENT_ID = EXPERIMENT_ID + "/source-shuf"
PROTOCOL_VERSION = 1
SOURCE_LEVEL, TARGET_LEVEL = 0, 1
SOURCE_CFG, CFG = ladder.level_cfg(SOURCE_LEVEL), ladder.level_cfg(TARGET_LEVEL)
MODE = "intake"
HORIZON = CFG.horizon
LEARNER = "ppo_rnn"
LEARNER_SEEDS = (20, 21, 22, 23, 24)
L1REF_SEEDS = (20, 21)
PPO = dict(C.PPO)
N_WORLDS_PARALLEL = 64
DEVICES = 4
CHUNK = 10
STEPS_PER_UPDATE = PPO["n_steps"] * N_WORLDS_PARALLEL * CFG.n_agents          # 16,384
SOURCE_BUDGET_AGENT_STEPS = 50_000_000                                         # 3,060 updates (L1-C: 50,135,040)
SOURCE_UPDATES = 3060
TARGET_UPDATES = 320                                                            # B_t = 5,242,880 agent-steps
MID_UPDATES = 160
MILESTONES = {"ptft": (MID_UPDATES, TARGET_UPDATES), "scratch": (MID_UPDATES, TARGET_UPDATES),
              "permft": (MID_UPDATES, TARGET_UPDATES), "shufft": (MID_UPDATES, TARGET_UPDATES),
              "l1ref": (TARGET_UPDATES, SOURCE_UPDATES)}
ARMS = tuple(MILESTONES)
N_TRAIN_WORLDS = 1024
SOURCE_POOL_SHA256 = "d2e87943cea9add98adf4092b503d90f149e7f3147ba50df3425ae06a8d74407"   # L1-C's level-0 pool
TARGET_POOL_SHA256 = "e43da3c67331a7f1abede8e58aab6899a3cbd5c0ec8cdb983ea38af015778ce4"
N_SEALED_WORLDS = 128
SEALED_CANDIDATES_FACTOR = 30
EVAL_EPISODES = P.EVAL_EPISODES                  # 2
WAIT_EPISODES = P.WAIT_EPISODES                  # 1
SEALED_DIR = "/root/.crucible6_sealed/l4"
RUNS_ROOT = "/workspace/crucible6-runs/l4"
TRAINING_PATTERNS = ("l1_run.py", "l4_target.py")
EVAL_ARMS = {
    "ptft": "ptft at u = 320", "scratch": "scratch at u = 320", "permft": "permft at u = 320",
    "shufft": "shufft at u = 320", "ptft_mid": "ptft at u = 160", "scratch_mid": "scratch at u = 160",
    "permft_mid": "permft at u = 160", "shufft_mid": "shufft at u = 160",
    "zs_pt": "the source's final parameters (zero-shot)", "zs_perm": "the permuted source parameters (zero-shot)",
    "zs_shuf": "the SHUF source's final parameters (zero-shot)",
    "frozen": "the recorded initial parameters of seed s (zero-shot; never updated)",
    "random": "uniform random over the actions; action-sampling seed s (one run per learner seed)",
    "wait_only": "every agent always WAITs (deterministic; one run)",
    "l1ref_5m": "l1ref at u = 320 (seeds 20, 21)", "l1ref_50m": "l1ref at u = 3,060 (seeds 20, 21)",
}
CANDIDATE = "ptft"
GATING_CONTROLS = ("scratch", "permft")

DECISION = {
    "alpha": 0.05,
    "ci": "two-sided 95% percentile interval of the hierarchical bootstrap distribution of (candidate - control)",
    "bootstrap_resamples": 10_000,
    "bootstrap_stream": "crucible6/L4-T/bootstrap/v1",
    "min_effect": {"ep_net_chem": 15.0},
    "few_shot_threshold": 15.0,
    "tests": [["ep_net_chem", "scratch"], ["ep_net_chem", "permft"]],
    "multiplicity": "Holm-Bonferroni over the 2 gating tests",
    "per_seed": {"metric": "ep_net_chem", "control": "scratch", "min_positive_seeds": 4, "n_seeds": 5,
                 "rule": "learner seed s is positive iff the mean over the sealed worlds of ptft_s minus scratch_s "
                         "(paired by seed: scratch_s starts from the init ptft_s's source started from) is > 0"},
    "reported": {"shufft_vs_scratch": "delta and CI95; READING: CI95 lower bound > 15 -> the scope note says the "
                                      "transferred content is not shown to depend on feedback contingency",
                 "ptft_vs_shufft": "delta and CI95", "zero_shot": "zs_pt vs frozen, random, wait_only and zs_perm "
                 "(delta and CI95, margin 0); zero-shot does not gate (D6-71 (b)) and doubles as the memory-only "
                 "adaptation control", "auc": "mean over budgets 0 / 160 / 320 updates per arm (0 = the arm's "
                 "zero-shot parameters); ptft - scratch AUC delta and CI95",
                 "few_shot": "per arm, the first evaluation point (0, 2,621,440 or 5,242,880 target agent-steps) at "
                             "which the arm's mean ep_net_chem reaches the registered threshold 15 (null if never)",
                 "negative_transfer": "flagged iff the CI95 upper bound of ptft - scratch is < 0",
                 "l1ref": "contract v4 7.4 transfer ratio (ptft - scratch) / (l1ref_50m - scratch) on seeds 20, 21 "
                          "(l1ref_50m: level-1 training from the same init at the source budget) and the "
                          "total-compute comparison ptft (55.4M agent-steps in total) vs l1ref_50m (50.1M on the "
                          "target) and l1ref_5m (5.24M)", "survival": "ep_len of ptft vs every control (CI95)"},
    "verdict": "PASS iff both gating tests pass (Holm p < alpha AND CI95 lower bound - 15 > 0) AND >= 4 of 5 seeds "
               "are positive vs SCRATCH; INVALID if any validity check fails (unrecorded agent-episode, attribution or "
               "credit mismatch, survival bound violated, sealed set or checkpoint verification); otherwise FAIL",
}


def perm_rule(seed: int, leaf_index: int) -> int:
    return 70_000 + 100 * int(seed) + int(leaf_index)


def permuted(params, seed: int):
    """The PERM control's parameters: every leaf's entries permuted with np.random.default_rng(perm_rule(...))."""
    import jax
    leaves, tdef = jax.tree_util.tree_flatten(jax.device_get(params))
    out = []
    for i, x in enumerate(leaves):
        a = np.asarray(x)
        out.append(a.ravel()[np.random.default_rng(perm_rule(seed, i)).permutation(a.size)].reshape(a.shape))
    return jax.tree_util.tree_unflatten(tdef, out)


def params_sha256(params) -> str:
    import jax
    from flax import serialization
    return hashlib.sha256(serialization.to_bytes(jax.device_get(params))).hexdigest()


def protocol() -> dict:
    return {
        "experiment": EXPERIMENT_ID, "protocol_version": PROTOCOL_VERSION, "track": "A",
        "source": {"experiment": SOURCE_EXPERIMENT_ID, "shuf_experiment": SHUF_EXPERIMENT_ID,
                   "recipe": "L1-C exactly: scripts/l1_run.py --train-only --level 0 --mode intake "
                             "--level-train-worlds 1024 --agent-steps 50000000 --devices 4 (SHUF: + "
                             "--shuffle-feedback)", "level": SOURCE_LEVEL, "config": json.loads(SOURCE_CFG.to_json()),
                   "budget_agent_steps": SOURCE_BUDGET_AGENT_STEPS, "updates": SOURCE_UPDATES,
                   "train_pool_content_sha256": SOURCE_POOL_SHA256},
        "target": {"level": TARGET_LEVEL, "config": json.loads(CFG.to_json()), "updates": TARGET_UPDATES,
                   "mid_updates": MID_UPDATES, "agent_steps": TARGET_UPDATES * STEPS_PER_UPDATE,
                   "train_pool_content_sha256": TARGET_POOL_SHA256, "n_train_worlds": N_TRAIN_WORLDS,
                   "train_seed_rule": "the first 1,024 of crucible6.env.ladder.train_seeds(1, 20480) whose worlds "
                                      "match level 1 and are admitted (WorldPool.build_selected)"},
        "ladder_source_sha256": hashlib.sha256((Path(ladder.__file__)).read_bytes()).hexdigest(),
        "horizon": HORIZON, "signal_mode": MODE, "signal_definition": "crucible6.env.signals.intake_energy / 16 (D6-22)",
        "learner": LEARNER, "ppo": PPO, "learner_seeds": list(LEARNER_SEEDS), "l1ref_seeds": list(L1REF_SEEDS),
        "n_worlds_parallel": N_WORLDS_PARALLEL, "devices": DEVICES, "chunk": CHUNK, "milestones": MILESTONES,
        "target_keys": {"env": "PRNGKey(10_000 + s)", "rollout": "PRNGKey(20_000 + s)",
                        "learner": "PPORNN(level-1 config, s) (update RNG fold_in(PRNGKey(s), 1)); fresh Adam"},
        "evaluated_arms": EVAL_ARMS,
        "arms": {"gating": [CANDIDATE] + list(GATING_CONTROLS), "reported": ["shufft", "l1ref", "zs_pt", "zs_perm",
                                                                             "zs_shuf", "frozen", "random",
                                                                             "wait_only"]},
        "perm_rule": "np.random.default_rng(70_000 + 100 * seed + leaf_index).permutation over each leaf, leaves in "
                     "jax.tree_util.tree_flatten order",
        "shuffle_rule": "crucible6.learn.train.shuffle_valid: each rollout batch's rewards permuted among the valid "
                        "(alive) entries across agents and time, key = fold_in(post-rollout key, 0x5F5F)",
        "n_sealed_worlds": N_SEALED_WORLDS, "sealed_candidates": N_SEALED_WORLDS * SEALED_CANDIDATES_FACTOR,
        "sealed_seed_rule": "candidates_i = sha256('crucible6/L4-T-L0toL1-ppo_rnn-intake-v1/sealed/<salt>/<i>')[:4] "
                            "little-endian | 2**31, first 3,840 distinct; the sealed set = the first 128 candidates "
                            "(in order) whose worlds match level 1 and are admitted; refused if any seed meets the "
                            "level-0/level-1 training or validation candidate sets or another sealed set",
        "eval_episodes": EVAL_EPISODES, "wait_episodes": WAIT_EPISODES,
        "policy_key_rule": "L1-A2's (evalx.l1a2.policy_key_int)", "candidate": CANDIDATE,
        "gating_controls": list(GATING_CONTROLS), "primary": ["ep_net_chem"], "decision": DECISION,
        "unit": "an agent's first episode on a sealed world (death or horizon); per-(seed, world) score = mean over "
                "the world's agents and its eval episodes",
    }


def protocol_sha256() -> str:
    return hashlib.sha256(json.dumps(protocol(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _ci(reps_a, reps_b):
    d = np.asarray(reps_a) - np.asarray(reps_b)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return [float(lo), float(hi)]


def decide(scores: dict, seed_order: dict | None = None, decision: dict = DECISION) -> dict:
    """scores: metric -> arm -> [S_arm, W] per-(seed, world) scores (same world order; for ptft and scratch the same
    seed order, given in seed_order[arm] when present). Gating with the L1-A2 statistics code (Holm over the 2
    tests), the paired per-seed rule, and every reported comparison."""
    gate_scores = {"ep_net_chem": {a: scores["ep_net_chem"][a] for a in (CANDIDATE,) + GATING_CONTROLS}}
    d = P.decide(gate_scores, decision, candidate=CANDIDATE)
    chem = scores["ep_net_chem"]
    if seed_order and seed_order.get(CANDIDATE) != seed_order.get("scratch"):
        raise ValueError("ptft and scratch must be scored in the same seed order (paired per-seed rule)")
    per_seed = (np.asarray(chem[CANDIDATE]).mean(axis=1) - np.asarray(chem["scratch"]).mean(axis=1)).tolist()
    n_pos = int(sum(1 for x in per_seed if x > 0))
    need = int(decision["per_seed"]["min_positive_seeds"])
    seed_rule = {"per_seed_delta_vs_scratch": per_seed, "positive_seeds": n_pos, "required": need,
                 "pass": bool(n_pos >= need)}
    n = int(decision["bootstrap_resamples"])
    stream = decision["bootstrap_stream"]
    rep = {}
    arms = [a for a in chem if np.asarray(chem[a]).size]
    reps = P.hierarchical_replicates({a: chem[a] for a in arms}, n, f"{stream}/reported/ep_net_chem")

    def cmp(a, b):
        if a not in reps or b not in reps:
            return None
        return {"delta": float(np.mean(chem[a]) - np.mean(chem[b])), "ci95": _ci(reps[a], reps[b])}
    margin = float(decision["min_effect"]["ep_net_chem"])
    shuf = cmp("shufft", "scratch")
    rep["shufft_vs_scratch"] = shuf
    rep["shufft_reading"] = (None if shuf is None else
                             {"ci95_lower_above_margin": bool(shuf["ci95"][0] > margin),
                              "scope_note_required": bool(shuf["ci95"][0] > margin),
                              "text": "the transferred content is not shown to depend on feedback contingency"
                              if shuf["ci95"][0] > margin else None})
    rep["ptft_vs_shufft"] = cmp(CANDIDATE, "shufft")
    rep["zero_shot"] = {c: cmp("zs_pt", c) for c in ("frozen", "random", "wait_only", "zs_perm")}
    auc = {}
    for arm, zero in (("ptft", "zs_pt"), ("scratch", "frozen"), ("permft", "zs_perm"), ("shufft", "zs_shuf")):
        parts = [zero, f"{arm}_mid", arm]
        if all(p in chem for p in parts):
            auc[arm] = float(np.mean([np.mean(chem[p]) for p in parts]))
    rep["auc_mean_over_budgets"] = auc
    thr = float(decision.get("few_shot_threshold", margin))
    few = {}
    for arm, zero in (("ptft", "zs_pt"), ("scratch", "frozen"), ("permft", "zs_perm"), ("shufft", "zs_shuf")):
        pts = [(0, zero), (MID_UPDATES * STEPS_PER_UPDATE, f"{arm}_mid"), (TARGET_UPDATES * STEPS_PER_UPDATE, arm)]
        if all(p in chem for _, p in pts):
            few[arm] = next((steps for steps, p in pts if float(np.mean(chem[p])) >= thr), None)
    rep["few_shot_steps_to_threshold"] = {"threshold": thr, "agent_steps": few}
    t_sc = d["tests"].get("ep_net_chem_vs_scratch")
    rep["negative_transfer"] = bool(t_sc is not None and t_sc["ci95"][1] < 0)
    if all(p in chem for p in ("zs_pt", "ptft_mid", "ptft", "frozen", "scratch_mid", "scratch")):
        a = (np.asarray(chem["zs_pt"]) + np.asarray(chem["ptft_mid"]) + np.asarray(chem["ptft"])) / 3.0
        b = (np.asarray(chem["frozen"]) + np.asarray(chem["scratch_mid"]) + np.asarray(chem["scratch"])) / 3.0
        r2 = P.hierarchical_replicates({"a": a, "b": b}, n, f"{stream}/reported/auc")
        rep["auc_ptft_vs_scratch"] = {"delta": float(a.mean() - b.mean()), "ci95": _ci(r2["a"], r2["b"])}
    if all(p in chem for p in ("l1ref_50m", "l1ref_5m")):
        so = seed_order or {}
        ref_seeds = so.get("l1ref_50m", list(L1REF_SEEDS))
        idx = [list(so.get(CANDIDATE, LEARNER_SEEDS)).index(s) for s in ref_seeds] if so.get(CANDIDATE) else \
            list(range(len(ref_seeds)))
        pt = np.asarray(chem[CANDIDATE])[idx].mean()
        sc = np.asarray(chem["scratch"])[idx].mean()
        ref50, ref5 = float(np.mean(chem["l1ref_50m"])), float(np.mean(chem["l1ref_5m"]))
        rep["l1ref"] = {"seeds": list(ref_seeds), "ptft": float(pt), "scratch": float(sc), "l1ref_5m": ref5,
                        "l1ref_50m": ref50,
                        "transfer_ratio": (float((pt - sc) / (ref50 - sc)) if abs(ref50 - sc) > 1e-9 else None),
                        "total_agent_steps": {"ptft": (SOURCE_UPDATES + TARGET_UPDATES) * STEPS_PER_UPDATE,
                                              "l1ref_50m": SOURCE_UPDATES * STEPS_PER_UPDATE,
                                              "l1ref_5m": TARGET_UPDATES * STEPS_PER_UPDATE}}
    if "ep_len" in scores:
        lens = scores["ep_len"]
        rl = P.hierarchical_replicates({a: lens[a] for a in lens if np.asarray(lens[a]).size}, n,
                                       f"{stream}/reported/ep_len")
        rep["survival"] = {c: {"delta": float(np.mean(lens[CANDIDATE]) - np.mean(lens[c])),
                               "ci95": _ci(rl[CANDIDATE], rl[c])} for c in lens if c != CANDIDATE and c in rl}
    verdict = "PASS" if (d["verdict"] == "PASS" and seed_rule["pass"]) else "FAIL"
    return {"verdict": verdict, "tests": d["tests"], "per_seed_rule": seed_rule, "reported": rep,
            "alpha": d["alpha"], "bootstrap_resamples": d["bootstrap_resamples"]}
