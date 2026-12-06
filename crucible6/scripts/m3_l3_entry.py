#!/usr/bin/env python
"""Write the PROPOSED L3 registry entry (docs/status/EL_L3_entry.json) from the protocol module and the pilot report.

    python crucible6/scripts/m3_l3_entry.py --report <pilot report.json> --delta-y D --cic-min C [--out ...]

Thresholds are fixed here from the VALIDATION pilots only (EL_M3_pilots.md); the lead registers the entry (and may
change it) before any sealed run.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import m3_l3_protocol as L

ROOT = Path(__file__).resolve().parents[1]


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--delta-y", type=float, default=None)
    ap.add_argument("--cic-min", type=float, default=None)
    ap.add_argument("--defer", action="store_true", help="the pilots do not support registration: write a DEFERRED "
                                                         "proposal (no thresholds) with the next design")
    ap.add_argument("--pilot-notes", default="")
    ap.add_argument("--out", default=str(ROOT / "docs/status/EL_L3_entry.json"))
    a = ap.parse_args()
    L.DECISION["delta_Y"] = a.delta_y
    L.DECISION["cic_min_bits"] = a.cic_min
    L.DECISION["c_prime_causal_influence_vs_C5"] = (
        f"mean listener CIC of the channel-trained (C0) networks minus the mean CIC of the matched no-channel-trained "
        f"(C5) networks on the same sealed worlds and records design, hierarchical bootstrap over seeds x evaluation "
        f"episodes: CI lower bound > cic_min = {a.cic_min} bits (absolute minimum). C6-COMM-1(a): the template's (c) "
        "is met by ANY network whose action distribution depends on the message input at all, and trained-vs-init "
        "is met by weight drift alone (pilots: no-channel networks that never received a message reach 0.85-5.1e-6 "
        "bits vs 1.5e-9 at initialisation)")
    proto = L.protocol()
    rep = json.loads(Path(a.report).read_text())
    fam = rep["families"].get(L.FAMILY, {})
    entry = {
        "id": L.EXPERIMENT_ID, "acceptance": "L3", "track": "A", "status": "proposed (the lead registers; not run)",
        "protocol_sha256": L.protocol_sha256(),
        "training_code_trees": {"src": git("rev-parse", "HEAD:crucible6/src"),
                                "scripts": git("rev-parse", "HEAD:crucible6/scripts")},
        "proposal_commit": git("rev-parse", "HEAD"),
        "acceptance_meaning": (
            "Operationalises L3 ('two or more learners acquire a useful communication protocol without supplied "
            "semantics') on ONE declared family / level, so a pass is SCOPED (as L1 PASSED-SCOPED): 'two or more "
            "learners' = two INDEPENDENT Track A learners (separate parameters, optimiser state and RNG; shared-policy "
            "runs are report-only, M10); 'useful' = team outcome above the listener-side controls C1-C3 AND above "
            "matched-compute training without a channel (C5) by delta_Y; 'acquire' = trained above initialisation by "
            "delta_Y; 'protocol' = causal influence of received messages on listener actions above the untrained "
            "network's (c'); 'without supplied semantics' = no meaning, script, reward for communicating or message "
            "pre-training reaches a learner (meanings are evaluator-side and only SECONDARY). It does not claim "
            "compositionality, referential content (MI is secondary), generality across families, or language."),
        "declarations": {
            "track": "A: random initialisation; no pretrained parts, demonstrations, language or message priors",
            "family": proto["config"], "base": "v2-off base (D6-30): every v2 layer off; identical worlds to the "
                                               "v1-base contract family per seed (tests/test_m3_families.py)",
            "families_module_sha256": proto["families_module_sha256"],
            "ladder_source_sha256": proto["ladder_source_sha256"],
            "action_space": f"{proto['config']['n_actions']} ids incl. the 14 v2 ids (failing with the layers off); "
                            "no action masking (D6-30); one action head + utter_bandwidth symbol heads over 0..S",
            "observation": f"env.observe v3 {proto['config']['obs_shapes']} (sensing_v3: hidden params never reach a "
                           "learner; the always-zero v2 channels kept)",
            "signal": "team_intake (D6-25): mean over the agent's team of env.signals.intake_energy / 16; a resource "
                      "signal; NO reward for communicating; utterances cost utter_cost energy per non-silent symbol",
            "population": "independent (PopLearner): one FactorisedActorCriticGRU per body, own optimiser and RNG; "
                          "groups of one class are vmapped (contract 6), which never mixes parameters or gradients "
                          "(tests/test_learn_pop.py::test_vmapped_class_update_equals_each_group_alone)",
            "isolation": {
                "registered_run": "IN-PROCESS (not E11-isolated)",
                "why_acceptable": "both learners are trained by the same audited trainer (crucible6.learn.pop."
                                  "make_pop_train) inside one jitted function; neither learner is a program that can "
                                  "read clocks, files or the page cache: each is a parameter set updated only from "
                                  "its own body's observations, actions, utterances and the declared signal (the "
                                  "update is per group; the test above shows vmapped == separate updates bit for bit "
                                  "in parameters), and the only path between the two bodies' observations is the "
                                  "world (env.observe of the shared world state, incl. delivered utterances). The "
                                  "covert channels E11 closes (page-cache timing ~1,000 bit/s between learner "
                                  "PROCESSES, shared trees, CPU co-residence) need learner code that executes "
                                  "arbitrary operations; a PPO network's forward pass cannot probe them.",
                "if_isolated_instead": "E11 v4.1 preconditions (D6-37): learners on DISJOINT cores and SEPARATE "
                                       "learner trees; budget +8% wall clock (isolation throughput cost); the "
                                       "environment then runs in the simulator process and the two learners exchange "
                                       "only observations and actions through crucible6_client"},
            "meanings": "evaluator-side, SECONDARY only: m3_families.fuel_species (world) and fuel_direction (tick); "
                        "registered before any run (evalx.comm.meanings) by the evaluator"},
        "hypothesis": (
            f"Two independent Track A PPO-RNN learners in {L.FAMILY} L{L.LEVEL} (v2-off base) worlds, trained with "
            "team_intake and a free parallel channel, acquire a communication protocol that is useful: on SEALED "
            "worlds their team net chemical energy with intact delivery exceeds (by delta_Y) the same checkpoints "
            "with receivers given silence (C1), shuffled streams (C2) and random draws from the channel marginal "
            "(C3), and exceeds matched-compute learners trained without delivery (C5); and listeners' action "
            "distributions depend causally on the received messages beyond an untrained network's dependence."),
        "learner": {"name": "pop_ppo_rnn", "hp": proto["hp"], "sym_ent_coef": proto["sym_ent_coef"],
                    "n_worlds_parallel": proto["n_worlds_parallel"]},
        "metrics": {"primary": {"Y": L.DECISION["outcome_Y"], "CIC": L.DECISION["c_causal_influence"]},
                    "secondary": L.DECISION["secondary_reported_not_gating"]},
        "controls": {"C1": "evaluation: receivers get silence (same checkpoints)",
                     "C2": "evaluation: each world's sent streams replaced by another evaluation world's (seeded "
                           "derangement over the sealed worlds of the same repeat)",
                     "C3": "evaluation: each non-silent sent frame replaced by an i.i.d. draw from the pooled "
                           "marginal of non-silent frames of the C0 evaluation",
                     "C5": "training: same seeds, worlds and budget, VecEnv deliver='ablated' (receivers always get "
                           "silence; speakers still choose and pay)",
                     "init": "the same networks at initialisation (frozen)", "random": "uniform actions and symbols",
                     "shared": "optional report-only shared-policy arm (M10): never gating"},
        "seeds": {"learner_seeds": proto["learner_seeds"],
                  "train_world_seeds": f"the first {L.N_TRAIN_WORLDS} of m3_families.train_seeds({L.FAMILY!r}, "
                                       f"{L.LEVEL}, {40 * L.N_TRAIN_WORLDS}) matching the level and admitted",
                  "validation_pool": "the pilot validation stream is disjoint and is NOT used by the registered runs",
                  "sealed_eval_world_seeds": {
                      "count": L.N_SEALED_WORLDS,
                      "rule": f"candidates_i = sha256('crucible6/{L.EXPERIMENT_ID}/sealed/<salt>/<i>')[:4] LE | 2**31, "
                              f"first {L.N_SEALED_WORLDS * L.SEALED_CANDIDATES_FACTOR} distinct; the sealed set = the "
                              f"first {L.N_SEALED_WORLDS} candidates (in order) matching the level and admitted",
                      "sha256_commitment": "recorded by the evaluator at sealing (after training ends)"}},
        "statistics": L.DECISION,
        "budget": {"agent_steps_per_seed_and_arm": L.BUDGET_AGENT_STEPS,
                   "updates_per_seed_and_arm": L.BUDGET_AGENT_STEPS // (L.N_WORLDS_PARALLEL * 2 * L.HP["n_steps"]),
                   "runs": f"{len(L.LEARNER_SEEDS)} seeds x 2 arms (C0 channel, C5 no-channel) = "
                           f"{2 * len(L.LEARNER_SEEDS)} runs",
                   "throughput": "pilot: ~1,800 agent-steps/s per 2-CPU process without core-sibling contention "
                                 "(F2 L0, 2 bodies, 64 worlds) -> ~7.7 h per run; 10 runs on 20 CPUs ~8 h wall",
                   "isolation_cost": "+8% wall clock if run E11-isolated instead (D6-37)",
                   "record": "updates actually run per seed are recorded in each run's meta.json and must equal the "
                             "registered count (the scorer refuses otherwise)"},
        "sealing": {"procedure": "as L1-C: after ALL training has ended and the run digests (SHA256SUMS written after "
                                 "each run's final log line) are committed, `python crucible6/scripts/m3_l3_seal.py "
                                 "mint` (evaluator role) mints a NEW salt (secrets.token_hex(32)) and the sealed pool "
                                 f"under {L.SEALED_DIR}/ (0700/0600, never in a shared cache); it refuses while any "
                                 "m3_pilot.py process lives or a salt-like environment variable is set; `verify` "
                                 "regenerates spot-checked selected and skipped candidates",
                    "scoring": "a separate evaluator process that never trains (m3_l3_score.py, to be committed "
                               "and pinned before registration): verifies the seal, the protocol hash, the code trees "
                               "and the checkpoints' SHA256SUMS (older than the seal), evaluates C0-C3, init, random "
                               "and C5 with m3_pilot.make_eval on the sealed pool, CIC with policy_dist + the "
                               "env.intervention hook, and applies DECISION"},
        "procedure": ("train every (seed, arm) with `m3_pilot.py train --family F --level L --arm channel|nochannel "
                      "--seed s --updates U` on the registered training pool (no deadline); write each run's "
                      "SHA256SUMS after its final log line; commit the run digests; then `m3_l3_seal.py mint`; then "
                      "`m3_l3_score.py --runs ... --entry ... --out ...` in a separate process"),
        "pilot": None, "amendments": []}
    entry["pilot"] = {"note": "VALIDATION worlds only (64 per family/level), never evidence; see EL_M3_pilots.md",
                      "report": a.report, "family": fam, "notes": a.pilot_notes}
    if a.defer:
        entry["status"] = "DEFERRED: recommendation NOT to register L3 now (lead decides)"
        entry["recommendation"] = (
            "Do not register: on validation worlds the pilots (F2 / F1 L0, v2-off base, 9-25M agent-steps per run, "
            "default and silence-prior heads) show no listener-side effect (C0 - C1 within +-0.44 team chem; C2 / C3 "
            "often above C0), no channel-vs-no-channel effect (CIs span 0), CIC at weight-drift level matched by "
            "no-channel networks (<= 1e-5 bits), and task outcomes at 0-3 team chem vs random 0.6 / oracle 2,315 "
            "(intake learned on training worlds only: generalisation gap). A registered run is expected to fail.")
        entry["statistics"]["delta_Y"] = None
        entry["statistics"]["cic_min_bits"] = None
        entry["statistics"]["thresholds_note"] = ("not fixed: the pilots contain no communication effect to size "
                                                  "them from; to be fixed from the next validation pilot "
                                                  "(readiness_criteria)")
        entry["power"] = {
            "source": "variance components of per-world differences on validation (F2; report_common.json, "
                      "report_diag_long.json, report_diag_sb4.json), extrapolated to 5 seeds x 128 sealed worlds",
            "C0_minus_C1": {"se": 0.07, "mde80_team_chem": 0.2},
            "C0_minus_C5": {"se": "0.37-1.84", "mde80_team_chem": "1.0-5.2"},
            "trained_minus_init": {"mde80_team_chem": "1.5-1.9"},
            "reading": "the registered design would detect a channel benefit of ~1-5 team net chem per world episode "
                       "(far below the Track D prototype gaps of 68-185); the absent effect is not a power problem"}
        entry["next_design"] = {
            "training_worlds": "1,024 per family/level (as L1-C), against the generalisation gap",
            "level": "F2 'L1i' (information-bearing): family densities; some option needs ONE species present at t = 0; "
                     "NO cell of it within the novice's radius 3 at t = 0 but one within the assay body's radius 5 "
                     "(predicate in m3_families, world side); F1 analogue at L1 densities with the fuel outside the "
                     "forager's window",
            "admission": "a Track D pair with vs without the channel on the generated L1i validation worlds must show a "
                         "gap first (contract 5 family admission; CD / lead)",
            "arms": "independent C0 and C5, each with and without the silence prior (b = 4.0), 2 seeds per cell; "
                    "shared report-only optional",
            "evaluation": "CIC vs C5 networks (C6-COMM-1a); world-level MI nulls (C6-COMM-1b)",
            "budget": "50M agent-steps per run (L1-C budget); ~1,800 agent-steps/s per 2-CPU process -> ~7.7 h per "
                      "run; 8 runs on CPUs 24-39 -> ~8 h wall + ~1 h evaluation (a data-parallel make_pop_train "
                      "over XLA host devices would cut this ~3x)"}
        entry["readiness_criteria"] = [
            "no-channel arm generalises: validation team chem >= 25 per world episode in every seed",
            "channel arm: validation C0 - C1 CI lower bound > 0 in every seed AND C0 - C5 point estimate > 0 in every seed",
            "CIC(channel-trained) - CIC(C5-trained) >= 1e-3 bits per record (mean over seeds)",
            "then: delta_Y = half the smaller pilot C0 - C1 / C0 - C5 effect, never below the registered design's "
            "MDE80; cic_min = half the observed CIC excess; if the first criterion holds but the others fail at 50M, "
            "change family (F4), not budget"]
    Path(a.out).write_text(json.dumps(entry, indent=1, default=float))
    print(a.out)


if __name__ == "__main__":
    main()
