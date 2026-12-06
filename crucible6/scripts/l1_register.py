#!/usr/bin/env python
"""Print the preregistration entry of the L1 experiment (MASTER_SPEC Part 19 L1; INTERFACE_CONTRACTS 7).

    python crucible6/scripts/l1_register.py [--budget-agent-steps N] [--cpu-hours-per-seed H]

Prints one JSON object for docs/EXPERIMENT_REGISTRY.json "experiments" (the technical lead appends it; this script
never writes the registry). The sealed evaluation seeds are given as a sha256 commitment; when the orchestrator holds
the salt (env CRUCIBLE6_L1_EVAL_SALT) the list itself is not derivable from the repository.
"""
from __future__ import annotations

import argparse
import json
import subprocess

import l1_common as C

from crucible6 import schema
from crucible6.learn import PPOHParams, PPORNN


def commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def entry(budget_agent_steps: int, cpu_hours_per_seed: float, pilot: dict | None) -> dict:
    hp = PPOHParams(**C.PPO)
    L = PPORNN(C.CFG, 0, hp=hp)
    tr, ev = C.train_seeds(), C.eval_seeds()
    steps_per_update = hp.n_steps * C.N_WORLDS_PARALLEL * C.CFG.n_agents
    return {
        "id": C.EXPERIMENT_ID,
        "acceptance": "L1",
        "track": "A",
        "status": "proposed (not registered until the lead appends it; not run)",
        "hypothesis": ("A recurrent PPO learner initialised at random, with no pretrained parts, demonstrations or "
                       "language, trained only from its own experience of the declared viability signal in generated "
                       "admitted worlds, acquires elementary control: on SEALED evaluation worlds never used in "
                       "training it acquires more energy per agent-episode AND survives longer than (a) a uniform random policy and (b) the same network frozen at its random "
                       "initialisation, under a matched experience budget."),
        "signal": {"mode": C.MODE, "definition": "agent_last_denergy / 16 per tick (environment-provided, D6-7); "
                   "this is NOT an observation-only result", "intrinsic_rewards": None},
        "world": {"config": json.loads(C.CFG.to_json()), "horizon": C.HORIZON,
                  "observation": "crucible6.env.observe v1 (contract 5)", "n_actions": schema.n_actions(C.CFG),
                  "admission": "gen.generate_admitted (contract 2), seed walk recorded per world"},
        "seeds": {
            "train_world_seeds": {"rule": f"{C.TRAIN_SEED_BASE} + i for i < {C.N_TRAIN_WORLDS}", "count": len(tr)},
            "sealed_eval_world_seeds": {"count": len(ev), "rule": "sha256(experiment id, salt, i) | 2**31 "
                                        "(top bit set: disjoint from the training range by construction; seeds "
                                        "actually used after admission seed walks are checked for disjointness)",
                                        "sha256_commitment": C.seed_commitment(ev),
                                        "salt": "PUBLIC DEFAULT (not secret)" if C.salt_is_public() else
                                        f"held by the orchestrator in ${C.EVAL_SALT_ENV}"},
            "learner_seeds": list(C.LEARNER_SEEDS),
            "eval_episodes_per_world": C.EVAL_EPISODES,
        },
        "learner": {"name": "ppo_rnn", "declared_priors": L.declared_priors()},
        "controls": {
            "random": "uniform random over all elementary actions; action-sampling seeds = learner seeds",
            "frozen": "the PPO network at its random initialisation, never updated: Frozen(cfg, s) has exactly the "
                      "initial weights of learner seed s (same architecture, init and hyperparameters); acts by "
                      "sampling its untrained policy",
            "matched_budget": "controls do not learn, so every control has the trained learner's experience budget "
                              "available by construction; their training-world statistics are recorded on the same "
                              "rollout schedule for the curves",
            "diagnostic_not_evidence": "Track D reference: WAIT-only scripted policy (energy-conserving baseline) is "
                                       "evaluated and reported to show what part of any gain is mere inaction; it "
                                       "is not a gating control",
        },
        "metrics": {
            "unit": "agent-episode on an evaluation world: an agent's first episode after the world's reset "
                    "(ends at death or horizon)",
            "co_primary": {
                "ep_energy_in": "energy acquired: sum over the agent's ticks of max(0, agent_last_denergy); only "
                                "agent-catalysed reactions can raise an agent's energy, so this cannot be increased "
                                "by inaction",
                "ep_len": "survival ticks (ticks alive, capped at the horizon)",
            },
            "why_not_net_energy": "net energy change (E_end - E_0) is reported as secondary: with E_0 = 300, upkeep 1 "
                                  "per tick and horizon 512, any agent that does not acquire >= 212 energy dies and "
                                  "scores exactly -E_0, so it does not separate policies that do not acquire energy",
            "per_world_score": "mean over the world's agents and its eval episodes; trained/frozen/random scores per "
                               "world are then averaged over the 5 learner (or control) seeds",
            "secondary_reported": {
                "ep_energy_net": "energy at episode end minus energy at episode start (dead agents end at 0)",
                "ep_react_ok": "successful REACT actions", "ep_return": "viability return",
                "action_histograms": "per policy", "learning_curves": "per seed, training worlds",
                "hierarchical_bootstrap": "resampling learner seeds and worlds (robustness, not gating)",
                "per_seed": "each trained seed vs each control on the primary metric",
            },
        },
        "statistics": {
            "test": f"paired bootstrap over the {C.N_EVAL_WORLDS} evaluation worlds of the mean per-world "
                    f"difference (trained - control), {C.BOOTSTRAP_RESAMPLES} resamples, percentile 95% CI, one-sided "
                    "bootstrap p-value",
            "family": "2 metrics x 2 controls = 4 tests, Holm-Bonferroni at alpha 0.05",
            "threshold_preregistered": ("L1 PASSES iff for BOTH controls and BOTH co-primary metrics the paired-"
                                        "bootstrap 95% CI lower bound of (trained - control) is > 0 and the Holm-"
                                        "adjusted p < 0.05. Anything else is reported as L1 NOT PASSED, with the "
                                        "diagnostics (WAIT-only comparison, energy acquired, action histograms) "
                                        "used to separate learner limitations from environmental defects."),
        },
        "budget": {
            "agent_steps_per_learner_seed": int(budget_agent_steps),
            "world_steps_per_learner_seed": int(budget_agent_steps // C.CFG.n_agents),
            "updates_per_seed": int(budget_agent_steps // steps_per_update),
            "rollout": f"{C.N_WORLDS_PARALLEL} worlds x {C.CFG.n_agents} agents x {hp.n_steps} steps per update",
            "cpu_hours_per_seed_estimate": cpu_hours_per_seed,
            "cpu_hours_total_estimate": round(cpu_hours_per_seed * len(C.LEARNER_SEEDS) * 1.15, 1),
            "hardware": "CPU only, CPUs 24-55 and 80-111 (never 0-23 or their hyperthread siblings 56-79), <= 32 at once: 2 seeds in parallel x 16 CPUs, each with "
                        "--devices 4 (XLA host devices; pilot: ~8.2k agent-steps/s vs ~3.6k with one device)",
        },
        "pilot": pilot,
        "procedure": ("CRUCIBLE6_L1_EVAL_SALT=<orchestrator secret> python crucible6/scripts/l1_run.py --seeds <s...> "
                      "--devices 4 --out /workspace/crucible6-runs/l1/<run_id> (pilots used their own validation set) "
                      "then python crucible6/scripts/l1_analyze.py <run dirs>; raw metrics (per-episode, per-seed "
                      "curves, per-world eval scores, wall time, steps, commit, config, versions, hardware) are "
                      "written as JSON/npz with SHA256SUMS"),
        "code_commit_at_proposal": commit(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-agent-steps", type=int, default=C.BUDGET_AGENT_STEPS)
    ap.add_argument("--cpu-hours-per-seed", type=float, default=None)
    ap.add_argument("--pilot-summary", default=None, help="path to a pilot summary.json to embed")
    a = ap.parse_args()
    pilot = json.load(open(a.pilot_summary)) if a.pilot_summary else None
    cph = a.cpu_hours_per_seed
    if cph is None and pilot and pilot.get("train_agent_steps_per_s"):
        cph = round(a.budget_agent_steps / pilot["train_agent_steps_per_s"] / 3600 * pilot.get("cores", 16), 1)
    print(json.dumps(entry(a.budget_agent_steps, cph, pilot), indent=1))


if __name__ == "__main__":
    main()
