#!/usr/bin/env python
"""Print the proposed preregistration entry of L1-C (lead rulings 2026-12-06) from scripts/l1c_protocol.py.
Never writes the registry and never runs anything.

    python crucible6/scripts/l1c_register.py [--pilot-summary FILE] > entry.json

The entry pins (a) protocol_sha256 (scripts/l1c_protocol.py: decision rule, seeds, budget, config, sealing) and
(b) training_code_trees: the git tree hashes of crucible6/src and crucible6/scripts at the proposal; the scorer
refuses checkpoints whose run manifest records different trees or a dirty worktree. Refuses to print if src/ or
scripts/ have uncommitted changes.
"""
from __future__ import annotations

import argparse
import json
import subprocess

import l1c_protocol as L

from crucible6.learn import PPOHParams, PPORNN


def git(*args) -> str:
    return subprocess.check_output(["git", "-C", str(L.Path(__file__).resolve().parents[1]), *args], text=True).strip()


def entry(pilot: dict | None) -> dict:
    if git("status", "--porcelain", "--", "src", "scripts"):
        raise SystemExit("src/ or scripts/ have uncommitted changes: commit first (the entry pins the code trees)")
    trees = {t: git("rev-parse", f"HEAD:crucible6/{t}") for t in ("src", "scripts")}
    Ln = PPORNN(L.CFG, 0, hp=PPOHParams(**L.PPO))
    proto = L.protocol()
    steps_per_update = PPOHParams(**L.PPO).n_steps * L.N_WORLDS_PARALLEL * L.CFG.n_agents
    return {
        "id": L.EXPERIMENT_ID,
        "acceptance": "L1",
        "track": "A",
        "status": "proposed (the lead registers; not run)",
        "protocol_sha256": L.protocol_sha256(),
        "training_code_trees": trees,
        "proposal_commit": git("rev-parse", "HEAD"),
        "declarations": {
            "track": "A: random initialisation; no pretrained parts, demonstrations or language",
            "curriculum_level": "ladder level 0 (crucible6/src/crucible6/env/ladder.py): structural filter on worlds "
                                "produced by the normal generator and admitted normally; config deposit_fraction "
                                "0.35, deposit_max 24; no scripted solutions or recipe hints reach the learner",
            "signal": "intake (D6-22): per-tick net chemical energy credited to the agent by its own successful "
                      "REACT / 16 (crucible6.env.signals.intake_energy, the single definition also used by the "
                      "metric); a RESOURCE signal - this is NOT observation-only learning",
            "intrinsic_rewards": None,
        },
        "hypothesis": ("A Track A recurrent PPO learner trained from random initialisation, with only its egocentric "
                       "observations and the declared intake signal, on ladder level-0 worlds, acquires elementary "
                       "control: on SEALED level-0 worlds never used in training, its agents acquire more NET "
                       "chemical energy per agent-episode than a uniform random policy, the same network frozen at "
                       "initialisation and WAIT-only, each by at least 25 energy units."),
        "learner": {"name": "ppo_rnn", "declared_priors": Ln.declared_priors()},
        "metrics": {
            "primary": {"ep_net_chem": "signed sum over the agent's successful REACTs of the energy the world "
                                       "credited (rx_delta_e of the applied reaction minus cap spill); single "
                                       "definition env.signals.intake_energy, cross-checked every tick against "
                                       "evalx.l1a2.react_attribution (any mismatch -> INVALID); reaction cycles net "
                                       "<= 0"},
            "reported_not_gating": {"ep_len": L.DECISION["survival"]["reason"]},
            "diagnostics": ["ep_energy_in (gross)", "ep_energy_net", "ep_react_ok", "ep_rx_reversals",
                            "action histograms", "training curves"],
            "unit": proto["unit"],
        },
        "controls": {"random": "uniform random actions, seeds = learner seeds",
                     "frozen": "the PPO network at its random initialisation (Frozen(cfg, s) = PPORNN(cfg, s) at "
                               "init), never updated",
                     "wait_only": "scripted WAIT-only (evalx.l1a2_policies.WaitOnly)"},
        "seeds": {"learner_seeds": list(L.LEARNER_SEEDS),
                  "train_world_seeds": {"rule": proto["train_seed_rule"], "count": L.N_TRAIN_WORLDS},
                  "validation_pool": "the level-0 pilot validation pool (ladder.validation_seeds) is disjoint and is "
                                     "not used by the registered runs",
                  "sealed_eval_world_seeds": {"count": L.N_SEALED_WORLDS, "rule": proto["sealed_seed_rule"],
                                              "sha256_commitment": "to be recorded by the evaluator at sealing "
                                                                   "(after training ends)"}},
        "statistics": {"code": "crucible6.evalx.l1a2.decide / hierarchical_replicates (unchanged) via "
                               "scripts/l1c_protocol.decide", "decision": L.DECISION},
        "budget": {"agent_steps_per_learner_seed": L.BUDGET_AGENT_STEPS,
                   "updates_per_seed": -(-L.BUDGET_AGENT_STEPS // steps_per_update),
                   "rollout": f"{L.N_WORLDS_PARALLEL} worlds x {L.CFG.n_agents} agents x "
                              f"{PPOHParams(**L.PPO).n_steps} steps per update",
                   "cpu": "CPUs 24-55: two processes in parallel at 16 CPUs each (--devices 4), seeds {0,2,4} and "
                          "{1,3}; ~6-7k agent-steps/s per process -> ~2-2.5 h per seed, ~6-7 h wall, ~200 CPU-hours",
                   "checkpoints": "resumable atomic checkpoints every 5 chunks (R-K-4); a crash is resumed, not "
                                  "restarted"},
        "sealing": {"procedure": "exactly as L1-A2: after training has ended, `python crucible6/scripts/l1c_seal.py "
                                 "mint` (evaluator role) mints a NEW salt (secrets.token_hex(32)) and the sealed "
                                 "level-0 pool under /root/.crucible6_sealed/l1c/ (0700/0600, never in the shared "
                                 "cache); it refuses while any l1_run.py process lives or any salt-like environment "
                                 "variable is set. Scoring: `python crucible6/scripts/l1c_score.py --runs <A> <B> "
                                 "--out <dir>` in a separate process that never trains (verifies registry entry, "
                                 "seal, selection by spot checks of selected and skipped candidates, checkpoints "
                                 "older than the seal and their SHA256SUMS, code trees)",
                    "nothing_sealed_during_training": "training runs use l1_run.py --train-only: no salt, no "
                                                      "evaluation pool, no validation pool"},
        "procedure": ("CPUs 24-55, no salt-like environment variable: `bash crucible6/scripts/l1c_launch.sh` "
                      "(two l1_run.py --train-only --level 0 --mode intake --level-train-worlds 1024 --agent-steps "
                      "50000000 --devices 4 processes writing raw outputs, curves, checkpoints and SHA256SUMS to "
                      "/workspace/crucible6-runs/l1c/run-A and run-B); then l1c_seal.py mint; then l1c_score.py"),
        "pilot": pilot,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-summary", default=None)
    a = ap.parse_args()
    pilot = json.load(open(a.pilot_summary)) if a.pilot_summary else None
    print(json.dumps(entry(pilot), indent=1, sort_keys=False))


if __name__ == "__main__":
    main()
