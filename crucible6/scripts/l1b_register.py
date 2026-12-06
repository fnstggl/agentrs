#!/usr/bin/env python
"""Print the proposed preregistration entry of L1-B (Track A, PPO-RNN + RND intrinsic motivation computed by the
learner) for docs/EXPERIMENT_REGISTRY.json. Never writes the registry and never runs anything.

    python crucible6/scripts/l1b_register.py [--budget-agent-steps N] [--pilot-summary FILE]

Same world, signal, metrics, controls and decision rule as the registered L1-A (D6-15: both co-primary metrics,
survival alone is degenerate control); the treatment is the RND learner; plain PPO-RNN (the L1-A learner, trained
inside this experiment on the same seeds and budget) is an additional, separately tested comparison.
"""
from __future__ import annotations

import argparse
import json

import l1_common as C
import l1_register as A

from crucible6.learn import PPOHParams, PPORND, RNDHParams


def entry(budget_agent_steps: int, cpu_hours_per_seed: float | None, pilot: dict | None) -> dict:
    e = A.entry(budget_agent_steps, cpu_hours_per_seed, pilot)
    hp, rnd = PPOHParams(**C.PPO), RNDHParams(**C.RND)
    L = PPORND(C.CFG, 0, hp=hp, rnd=rnd)
    ev = C.eval_seeds(experiment=C.EXPERIMENT_ID_B)
    e["id"] = C.EXPERIMENT_ID_B
    e["relation_to_L1_A"] = ("same world config, viability signal, co-primary metrics, controls and decision rule as "
                             "L1-A-ppo_rnn-viability-v1 (registered 95f6d522f); new treatment; own sealed evaluation set")
    e["hypothesis"] = ("A recurrent PPO learner initialised at random and given a random-network-distillation novelty "
                       "bonus that it computes itself from its own observations (Track A: no pretrained parts, "
                       "demonstrations or language; the environment provides only the declared viability signal) "
                       "acquires elementary control: on SEALED evaluation worlds never used in training it acquires "
                       "more energy per agent-episode AND survives longer than (a) a uniform random policy and (b) "
                       "the same actor-critic frozen at its random initialisation, under a matched experience budget. "
                       "Secondary hypothesis: it acquires more energy than plain PPO-RNN (the L1-A learner) under the "
                       "same budget, i.e. the intrinsic bonus helps escape the inaction trap (D6-15).")
    e["signal"]["intrinsic_rewards"] = ("RND bonus computed by the LEARNER (crucible6.learn.rnd), never by the "
                                        "environment; logged separately from the environment signal; advantage "
                                        f"= A_ext + {rnd.int_coef} * A_int")
    e["learner"] = {"name": "ppo_rnd", "declared_priors": L.declared_priors()}
    e["seeds"]["sealed_eval_world_seeds"].update(
        count=len(ev), sha256_commitment=C.seed_commitment(ev),
        rule="sha256(L1-B experiment id, salt, i) | 2**31 (own sealed set; disjoint from training by construction)",
        salt="PUBLIC DEFAULT (not secret)" if C.salt_is_public() else f"held by the orchestrator in ${C.EVAL_SALT_ENV}")
    e["controls"]["frozen"] = ("the RND learner's actor-critic at its random initialisation, never updated; flax "
                               "initialises submodules by path, so its policy equals Frozen(cfg, s) = PPORNN(cfg, s) "
                               "at init (tested: identical actions and log-probabilities); the frozen evaluator is "
                               "the L1-A one")
    e["comparisons_secondary"] = {
        "plain_ppo": {"learner": "ppo_rnn with the registered L1-A hyperparameters", "seeds": list(C.LEARNER_SEEDS),
                      "budget": "identical to the treatment", "trained": "inside this experiment, same commit, same "
                      "sealed evaluation worlds",
                      "test": "paired bootstrap over evaluation worlds of mean(RND - plain PPO) per co-primary metric, "
                              "Holm over the 2 metrics; claim 'RND acquires more energy than plain PPO' iff the energy "
                              "CI95 lower bound > 0 and Holm p < 0.05. Not part of the L1 pass rule."}}
    e["statistics"]["threshold_preregistered"] = (
        "L1-B PASSES iff, for BOTH controls (random, frozen) and BOTH co-primary metrics (energy acquired, survival "
        "ticks), the paired-bootstrap 95% CI lower bound of (RND learner - control) is > 0 and the Holm-adjusted "
        "p < 0.05 (family of 4). A survival-only gain is reported as degenerate control (D6-15), never as passing. "
        "Plain PPO comparison: separate family, see comparisons_secondary.")
    steps_per_update = hp.n_steps * C.N_WORLDS_PARALLEL * C.CFG.n_agents
    e["budget"].update(arms="2 trained arms (RND treatment, plain PPO comparison) x 5 seeds",
                       updates_per_seed=int(budget_agent_steps // steps_per_update))
    if cpu_hours_per_seed is not None:
        e["budget"]["cpu_hours_total_estimate"] = round(cpu_hours_per_seed * len(C.LEARNER_SEEDS) * 2 * 1.15, 1)
    e["procedure"] = ("CRUCIBLE6_L1_EVAL_SALT=<orchestrator secret> python crucible6/scripts/l1_run.py --experiment "
                      "L1-B --learner ppo_rnd --seeds <s...> --devices 4 --out <rnd run>; the same with --learner "
                      "ppo_rnn --out <ppo run>; then python crucible6/scripts/l1_analyze.py <rnd runs> --comparison "
                      "<ppo runs>. Pilots used the shared L1 pilot validation set only.")
    # ---- L1-A2 metric, decision rule and sealing (review R-L1-1..3; evaluator crucible6.evalx.l1a2 on c6/l1a2)
    e["reuses"] = ("L1-A2 (crucible6/src/crucible6/evalx/l1a2.py, branch c6/l1a2): metric definitions, decision rule, "
                   "minimum effects and evaluator-only sealing are taken from the registered L1-A2 entry verbatim; "
                   "where L1-A2's registered numbers differ from the placeholders below, L1-A2's numbers apply")
    e["metrics"] = {
        "unit": "agent-episode on an evaluation world (first episode after the world's reset; ends at death or horizon)",
        "co_primary": {
            "net_chemical_energy": "signed sum of the energy the agent's own successful REACTs credited (VecEnv "
                                   "info ep_chem_net = agent_last_denergy + basal_cost + react_cost on those ticks); "
                                   "a reaction followed by its reverse nets 0, so REACT cycling cannot inflate it",
            "survival_ticks": "ticks alive, capped at the horizon; gated against WAIT-only (inaction alone survives "
                              "E0 / basal_cost = 300 ticks)"},
        "secondary_reported": {"gross_positive_energy (ep_energy_in, COMPROMISED as a primary metric, R-L1-1)": "",
                               "net energy change": "", "successful REACTs": "", "action histograms": "",
                               "learning curves incl. intrinsic and extrinsic reward logged separately": ""}}
    e["controls"]["wait_only"] = ("Track D scripted WAIT-only policy: GATING control for survival (D6-15, R-L1-2); "
                                  "its net chemical energy is 0 by construction")
    e["controls"].pop("diagnostic_not_evidence", None)
    e["statistics"] = {
        "test": "hierarchical bootstrap over learner seeds x evaluation worlds (seeds and worlds resampled; worlds "
                "paired across policies), 95% percentile CI of mean(treatment - control), as in L1-A2",
        "family": "net chemical energy vs random and frozen; survival vs random, frozen and WAIT-only; Holm",
        "threshold_preregistered": (
            "L1-B PASSES iff every test of the family has CI95 lower bound > the L1-A2 preregistered minimum effect "
            "(placeholders until L1-A2 is registered: net chemical energy >= +10 energy per agent-episode, survival "
            ">= +10 ticks over WAIT-only) and Holm-adjusted p < 0.05, and >= 4 of 5 seeds are individually above "
            "each control's mean. A survival-only gain is degenerate control (D6-15), never a pass."),
        "per_seed": "reported for every seed and metric"}
    e["comparisons_secondary"]["plain_ppo"]["test"] = (
        "hierarchical bootstrap of mean(RND - plain PPO) on net chemical energy and survival, Holm over the 2; the "
        "claim 'the intrinsic bonus helps' requires the net-chemical-energy CI95 lower bound > the L1-A2 minimum "
        "effect. Separate family; not part of the L1 pass rule.")
    e["sealing"] = ("evaluator-only (L1-A2 procedure): training runs use `l1_run.py --train-only` (they never derive "
                    "evaluation seeds, never hold the salt, never build or cache an evaluation pool) and save "
                    "checkpoints; the evaluator role alone derives the sealed set from its private salt, builds it "
                    "in memory (never in the shared pool cache), evaluates the frozen checkpoints and publishes only "
                    "the commitment and the per-world metrics")
    e["seeds"]["sealed_eval_world_seeds"] = {"count": C.N_EVAL_WORLDS, "derivation": "L1-A2 evaluator procedure with "
                                             "the L1-B experiment id; commitment published by the evaluator at "
                                             "registration (not computed by this script)"}
    e["procedure"] = ("python crucible6/scripts/l1_run.py --experiment L1-B --learner ppo_rnd --train-only --seeds "
                      "<s...> --devices 4 --out <rnd run>; the same with --learner ppo_rnn --out <ppo run>; then the "
                      "L1-A2 evaluator on both runs' checkpoints. Pilots used only the shared L1 pilot validation set.")
    e["status"] = "proposed (not registered until the lead appends it; not run)"
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-agent-steps", type=int, default=C.BUDGET_AGENT_STEPS)
    ap.add_argument("--cpu-hours-per-seed", type=float, default=None)
    ap.add_argument("--pilot-summary", default=None)
    a = ap.parse_args()
    pilot = json.load(open(a.pilot_summary)) if a.pilot_summary else None
    print(json.dumps(entry(a.budget_agent_steps, a.cpu_hours_per_seed, pilot), indent=1))


if __name__ == "__main__":
    main()
