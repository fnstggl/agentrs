#!/usr/bin/env python
"""Print the proposed preregistration entry of L1-C: Track A elementary control on a DECLARED curriculum level of the
learnability ladder (crucible6.env.ladder), with the L1-A2 metric, decision rule and evaluator-only sealing.
Never writes the registry and never runs anything.

    python crucible6/scripts/l1c_register.py --level L --learner ppo_rnn|ppo_rnd [--budget-agent-steps N]
                                             [--pilot-summary FILE]
"""
from __future__ import annotations

import argparse
import json

import l1_common as C
import l1b_register as B

from crucible6.env import ladder
from crucible6.learn import PPOHParams, PPORND, PPORNN, RNDHParams


def entry(level: int, learner: str, budget_agent_steps: int, cpu_hours_per_seed: float | None, pilot: dict | None,
          mode: str = "viability"):
    e = B.entry(budget_agent_steps, cpu_hours_per_seed, pilot)
    cfg = ladder.level_cfg(level)
    hp = PPOHParams(**C.PPO)
    if learner == "ppo_rnd":
        L = PPORND(cfg, 0, hp=hp, rnd=RNDHParams(**C.RND))
    elif learner == "ppo_count":
        from crucible6.learn import CountHParams, PPOCount
        L = PPOCount(cfg, 0, hp=hp, count=CountHParams(**C.COUNT))
    else:
        L = PPORNN(cfg, 0, hp=hp)
    e["id"] = f"L1-C-L{level}-{learner}-{mode}-v1"
    if mode == "intake":
        e["signal"] = {"mode": "intake", "definition": "per-tick net chemical energy credited to the agent by its own "
                       "successful REACT / 16 (D6-22; crucible6.env.signals.intake_energy, equal bit for bit to the "
                       "L1-A2 metric's per-tick term); a RESOURCE signal, NOT observation-only learning",
                       "intrinsic_rewards": e["signal"].get("intrinsic_rewards")}
    e["relation_to_L1_A"] = ("L1 on a declared curriculum level: same viability signal, learner hyperparameters as "
                             "the L1 pilots, metrics/decision rule/sealing of L1-A2 (net chemical energy + survival "
                             "gated on WAIT-only, hierarchical bootstrap, minimum effects, evaluator-only sealing)")
    e["curriculum_level"] = {
        "level": level, "definition": ladder.describe()["levels"][level],
        "selection": "worlds produced by the normal generator and admitted normally; a world enters the level iff its "
                     "generated params/initial state satisfy the structural predicate crucible6.env.ladder.matches "
                     "(evaluated on the world side; nothing reaches the learner but env.observe and the signal); no "
                     "scripted solutions, no recipe hints",
        "config": json.loads(cfg.to_json()),
        "claim_scope": f"elementary control on ladder level {level} worlds only; says nothing about levels > {level}"}
    e["hypothesis"] = (f"A Track A {learner} learner (random init; no pretrained parts, demonstrations or language; "
                       "intrinsic bonus, if any, computed by the learner) trained from experience of the declared "
                       f"{mode} signal on ladder level {level} worlds acquires elementary control: on SEALED level-"
                       f"{level} evaluation worlds it acquires more NET chemical energy than random and frozen "
                       "controls and survives longer than random, frozen and WAIT-only, by at least the L1-A2 minimum "
                       "effects.")
    e["learner"] = {"name": learner, "declared_priors": L.declared_priors()}
    e["seeds"]["train_world_seeds"] = {"rule": f"first 512 of crucible6.env.ladder.train_seeds({level}, ...) whose "
                                              "worlds match the level and are admitted", "count": 512}
    e["seeds"]["sealed_eval_world_seeds"] = {"count": C.N_EVAL_WORLDS, "derivation": "L1-A2 evaluator procedure with "
                                             "this experiment id, filtered by the same level predicate; commitment "
                                             "published by the evaluator at registration"}
    e.pop("comparisons_secondary", None)
    if learner == "ppo_rnd":
        e["comparisons_secondary"] = {"plain_ppo": "PPO-RNN on the same level, seeds and budget; separate family "
                                                   "(as in L1-B)"}
    arms = 2 if learner == "ppo_rnd" else 1
    e["budget"]["arms"] = "1 trained arm" + (" + plain PPO comparison" if learner == "ppo_rnd" else "") + " x 5 seeds"
    if cpu_hours_per_seed is not None:
        e["budget"]["cpu_hours_total_estimate"] = round(cpu_hours_per_seed * len(C.LEARNER_SEEDS) * arms * 1.15, 1)
    e["procedure"] = (f"python crucible6/scripts/l1_run.py --level {level} --mode {mode} --learner {learner} "
                      "--train-only --seeds "
                      "<s...> --devices 4 --out <run>; then the L1-A2 evaluator on the checkpoints with sealed "
                      f"level-{level} worlds. Pilots used only the level's pilot validation pool.")
    e["status"] = "proposed (not registered until the lead appends it; not run)"
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, choices=ladder.LEVELS)
    ap.add_argument("--learner", choices=("ppo_rnn", "ppo_rnd", "ppo_count"), required=True)
    ap.add_argument("--mode", choices=("viability", "intake"), default="viability")
    ap.add_argument("--budget-agent-steps", type=int, default=C.BUDGET_AGENT_STEPS)
    ap.add_argument("--cpu-hours-per-seed", type=float, default=None)
    ap.add_argument("--pilot-summary", default=None)
    ap.add_argument("--status", default=None, help="override the status line (e.g. a not-recommended note)")
    a = ap.parse_args()
    pilot = json.load(open(a.pilot_summary)) if a.pilot_summary else None
    e = entry(a.level, a.learner, a.budget_agent_steps, a.cpu_hours_per_seed, pilot, a.mode)
    if a.status:
        e["status"] = a.status
    print(json.dumps(e, indent=1))


if __name__ == "__main__":
    main()
