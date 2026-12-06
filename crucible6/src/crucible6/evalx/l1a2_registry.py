"""L1-A2 registry entry (printed by scripts/l1a2_register.py for the lead) and the scorer's registration check."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import l1a2 as P

PENDING = "PENDING: minted by scripts/l1a2_seal.py after registration and after L1-A training has finished; the " \
          "lead records it here (amendment) BEFORE scripts/l1a2_score.py runs"


def registry_entry(commitment: str | None = None, code_commit: str = "unknown",
                   budget: dict | None = None, evidence: dict | None = None) -> dict:
    d = P.DECISION
    me, mn = d["min_effect"]["ep_net_chem"], d["min_effect"]["ep_len"]
    return {
        "id": P.EXPERIMENT_ID,
        "acceptance": "L1",
        "track": "A",
        "status": "PROPOSED (evaluator workstream L1A2) - to be registered by the lead before any sealing or scoring",
        "supersedes_for_acceptance": P.SUPERSEDES,
        "reason": "L1-A COMPROMISED before any sealed result was read (M1_REVIEW R-L1-1 gameable gross energy metric, "
                  "R-L1-3 broken seal, R-L1-2 weak rule). L1-A2 re-scores the SAME trained checkpoints (no retraining) "
                  "and the controls on a FRESH sealed set with corrected metrics and a stricter rule.",
        "hypothesis": "A recurrent PPO learner initialised at random, with no pretrained parts, demonstrations or "
                      "language, trained only from its own experience of the declared viability signal in generated "
                      "admitted worlds (the L1-A training runs, unchanged), acquires elementary control: on FRESH "
                      "sealed evaluation worlds never used in training it acquires more NET chemical energy per "
                      f"agent-episode than each of uniform random, its own frozen initialisation and WAIT-only by at "
                      f"least {me:g} energy units, AND survives longer than WAIT-only (the inaction baseline, exactly "
                      f"E0/basal = {P.WAIT_SURVIVAL} ticks) by at least {mn:g} ticks, with learner-seed variation "
                      "counted.",
        "signal": {"mode": P.MODE, "definition": "agent_last_denergy / 16 per tick (training only; unchanged from "
                                                  "L1-A, not gameable by cycling since cycling costs energy)"},
        "world": {"config": json.loads(P.CFG.to_json()), "horizon": P.HORIZON,
                  "observation": "crucible6.env.observe v1 (contract 5)", "n_actions": P.CFG.n_actions,
                  "admission": "gen.generate_admitted (contract 2), seed walk recorded per world"},
        "learner": {"name": "ppo_rnn", "checkpoints": {
            "run_dirs": list(P.L1A_RUN_DIRS), "files": "seed<s>/learner.msgpack (L.load; header must match the run "
                                                       "manifest hyperparameters)",
            "training_commit": P.L1A_TRAIN_COMMIT,
            "integrity": "sha256 of each checkpoint checked against the run's SHA256SUMS (written when the run "
                         "finished) and recorded; checkpoint mtime must precede the sealed set's creation"},
            "declared_priors": "as registered for L1-A (Track A: no pretrained weights/encoders, demonstrations or "
                               "language)"},
        "seeds": {
            "learner_seeds": list(P.LEARNER_SEEDS),
            "train_world_seeds": {"rule": "1000000 + i for i < 512 (L1-A, unchanged)", "count": 512},
            "sealed_eval_world_seeds": {
                "count": P.N_SEALED_WORLDS,
                "rule": P.protocol()["sealed_seed_rule"],
                "salt": "FRESH secrets.token_hex(32) minted by the evaluator procedure scripts/l1a2_seal.py, stored "
                        f"only in {P.SEALED_DIR}/salt (dir 0700, files 0600); never in any environment variable and "
                        "never present in any training process (sealing refuses while l1_run.py processes are alive "
                        "or when a *SALT* environment variable is set); L1-A's salt and seed rule are not reused",
                "disjointness": "requested and walked seeds checked against the 512 training seeds (rule), the pilot "
                                "validation and public-default sets, and every pool manifest in the shared cache "
                                "/workspace/crucible6-runs/pools (incl. the compromised L1-A sealed set); counts only",
                "storage": f"sealed pool generated with cache_dir=None and stored only in {P.SEALED_DIR}; never in "
                           "/workspace/crucible6-runs/pools or any shared cache",
                "sha256_commitment": commitment or PENDING,
                "commitment_format": "sha256(json.dumps(list of the N sealed seeds in derivation order)) (L1-A format)"},
            "eval_episodes_per_world": P.EVAL_EPISODES,
            "wait_only_episodes_per_world": P.WAIT_EPISODES,
            "policy_key_rule": P.protocol()["policy_key_rule"],
        },
        "controls": dict(P.ARM_DEFS, note="WAIT-only is GATING here (it was a non-gating diagnostic in L1-A); every "
                                          "control is scored on the same sealed worlds by the same harness"),
        "metrics": {
            "unit": P.protocol()["unit"],
            "co_primary": {
                "ep_net_chem": "NET chemical energy acquired per agent-episode: signed sum over the agent's successful "
                               "REACT actions of rx_delta_e[r*] of the reaction r* it catalysed, minus any excess above "
                               "agent_energy_cap released as heat on that REACT. r* is attributed exactly by replaying "
                               "the REACT rule on the pre-tick state (evaluator side, never from learner claims) and is "
                               "verified against the world every tick (energy change, success flag, carry change). "
                               "rx_delta_e = mu(reactants) - mu(products), so a reaction and its reverse (or any cycle "
                               "returning the carry to its composition) nets exactly 0, strictly negative after the "
                               "REACT costs: cycling cannot raise it.",
                "ep_len": f"survival ticks (alive, capped at the horizon {P.HORIZON}); exact bound ep_len <= E0 + "
                          f"ep_net_chem (basal 1, every cost >= 0), so exceeding WAIT-only's {P.WAIT_SURVIVAL} needs "
                          "net acquisition"},
            "diagnostic_only": {
                "ep_energy_in": "the L1-A co-primary (gross sum of positive per-tick energy changes); reported, never "
                                "used for the decision",
                "others": list(P.DIAGNOSTIC[1:]) + ["beyond_wait (fraction of agent-episodes with ep_len > 300)",
                                                     "per-reaction agent counts", "action histograms",
                                                     "per-seed deltas", "L1-A's registered statistics on the new data"]},
        },
        "statistics": {
            "per_seed_world_score": "mean over the world's 4 agents and its eval episodes (first episode of every agent)",
            "test": "hierarchical bootstrap, 10000 replicates: each replicate resamples the sealed worlds with "
                    "replacement (the same draw for every arm: paired by world) and, independently per arm, the 5 "
                    "learner/control seeds with replacement (WAIT-only: 1 deterministic row); statistic = difference of "
                    "the arms' means over the drawn seeds and worlds. Seed variation counts: the CI is about the "
                    "training procedure, not only these 5 runs.",
            "rng": "SplitMix64 counter streams keyed by sha256('crucible6/L1-A2/bootstrap/v1/<metric>/worlds' | "
                   "'/seeds/<arm>'), index = mix64(base + (c+1)*0x9E3779B97F4A7C15) mod n, c = replicate*n + position "
                   "(crucible6.evalx.l1a2.resample_indices; numpy-independent, golden-tested)",
            "tests": [{"metric": m, "control": c, "margin": d["min_effect"][m]} for m, c in d["tests"]],
            "p_value": "one-sided, H0: delta <= margin: (1 + #{replicate delta - margin <= 0}) / (10000 + 1)",
            "ci": d["ci"],
            "multiplicity": d["multiplicity"],
            "alpha": d["alpha"],
        },
        "decision_rule": {
            "min_effect": dict(d["min_effect"]),
            "min_effect_rationale": f"net energy: {me:g} units/agent-episode = {100 * me / P.E0:.1f}% of E0 = 300 "
                                    "(pilot 2b's gross gain over random was 0.8 units; the privileged Track D controller "
                                    "nets ~+335 on training worlds); survival: +10 ticks over WAIT-only's 300, which by "
                                    "the exact bound needs >= 10 net units more than every cost the agent paid",
            "PASS": f"L1 PASSES iff all 4 tests pass: (i) ep_net_chem(trained) - ep_net_chem(c) > {me:g} for c in "
                    f"{{random, frozen, wait_only}} and (ii) ep_len(trained) - ep_len(wait_only) > {mn:g}, each with the "
                    "two-sided 95% hierarchical-bootstrap CI lower bound above the margin and the Holm-adjusted "
                    "one-sided p < 0.05.",
            "FAIL": "anything else (reported with every diagnostic, incl. the per-seed deltas and L1-A's old metric)",
            "INVALID": "(not PASS, not FAIL; nothing is concluded) if any attribution check mismatches, any "
                       "agent-episode is unrecorded, the survival bound is violated, the sealed set fails verification "
                       "(salt -> seeds -> registered commitment, content hashes, regenerated spot checks), a checkpoint "
                       "fails its SHA256SUMS or postdates the sealed set, or this entry's protocol hash differs from "
                       "the scoring code's",
            "rejects_by_construction": "WAIT-only (delta 0 on both metrics) and the reviewer's react-cycling reflex "
                                       "(dies before 300 ticks; net <= 0) - demonstrated on training worlds, see evidence",
        },
        "procedure": [
            "1. lead registers this entry (protocol_sha256 below must match crucible6.evalx.l1a2.protocol_sha256()).",
            "2. after every L1-A training process has exited: evaluator role runs `CUDA_VISIBLE_DEVICES='' taskset -c "
            "<cores> python crucible6/scripts/l1a2_seal.py` in a fresh shell (no *SALT* variable); it mints the salt, "
            f"derives the seeds, generates and stores the pool in {P.SEALED_DIR} and prints only the commitment.",
            "3. lead records the printed sha256_commitment in this entry (amendment) before any scoring.",
            "4. evaluator runs `python crucible6/scripts/l1a2_score.py` (a process that never trains): it checks this "
            "entry, verifies the sealed set and the checkpoints, scores trained/frozen/random (5 seeds x 2 episodes) "
            "and WAIT-only, applies the rule and writes raw per-(arm, seed, episode, world, agent) metrics + SHA256SUMS "
            "to /workspace/crucible6-runs/l1a2/<run_id>/ (world indices only; no seeds).",
        ],
        "sealing_caveat": "Procedural sealing: all processes on this host run as root and could read the sealed "
                          "directory; separation rests on the procedure (fresh salt minted after training ended, "
                          "never in an environment, private 0700 directory, no shared cache, separate scoring "
                          "process, checkpoint mtimes before the seal) until the separate-uid evaluator design D6-13 "
                          "is implemented.",
        "budget": budget or {},
        "evidence_training_worlds": evidence or {},
        "protocol_sha256": P.protocol_sha256(),
        "protocol": P.protocol(),
        "code_commit_at_proposal": code_commit,
    }


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def check_registered(registry_path) -> dict:
    """The registered L1-A2 entry, verified for scoring: present, registered (registered_at, status not PROPOSED),
    protocol hash and decision numbers equal to this code, sealed commitment recorded. Raises ValueError."""
    reg = json.loads(Path(registry_path).read_text())
    hits = [e for e in reg.get("experiments", []) if e.get("id") == P.EXPERIMENT_ID]
    if len(hits) != 1:
        raise ValueError(f"{P.EXPERIMENT_ID} is not registered in {registry_path} (found {len(hits)} entries)")
    e = hits[0]
    if not e.get("registered_at") or str(e.get("status", "")).upper().startswith("PROPOSED"):
        raise ValueError(f"{P.EXPERIMENT_ID} is not registered yet (status {e.get('status')!r})")
    if e.get("protocol_sha256") != P.protocol_sha256():
        raise ValueError("registered protocol_sha256 differs from this code's protocol: refusing to score")
    if e.get("decision_rule", {}).get("min_effect") != P.DECISION["min_effect"]:
        raise ValueError("registered minimum effects differ from this code's")
    com = e.get("seeds", {}).get("sealed_eval_world_seeds", {}).get("sha256_commitment", "")
    if not _HEX64.match(str(com)):
        raise ValueError("the sealed set commitment is not recorded in the registry yet: record it before scoring")
    return e
