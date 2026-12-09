"""Write and register the REHAB-C manifests BEFORE running. usage: python register.py C0 [C1 C2]"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import ckit
from ckit import EXPERIMENTS, REGISTRY, ROOT

from clr.evalx.registry import register


def deps() -> dict:
    import numpy
    import scipy
    import torch
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "cam_live_copy": "cam_rehab/common/camlive_c8db8c48a (PROVENANCE.json)",
            "labworld_copy": "cam_rehab/C/labworld_c8db8c48a (PROVENANCE.json; blob 946eba5f, byte-identical)",
            "imports_read_only": ["cam_rehab/common/camrehab (REHAB-A)", "cam_rehab/B/rehab_b (REHAB-B)",
                                  "src/clr/mech (RES-E MechLearner)"]}


COMMON_DEV = [
    "PROTOCOL §3 sealed seeds: the evaluator's private streams derive from a fixed formula in the experiment script "
    "(seeds.evaluator_streams); the learner process never receives them or any truth.",
    "Code is not committed at registration (only the coordinator commits); architecture.code_sha256 identifies it.",
    "Coordinator instructions received before registration (after ADV-CAM R4): family label withheld from every "
    "learner (constant public label 'task'); LabWorld (CAM's diagnostics/world.py at c8db8c48a, byte-identical copy) "
    "added as a test bed; stretch-of-zeros / rare-binary condition added (task silent_rare); kNN retrieval and REX-CAM "
    "in every item-10 comparison; >= 20 seeds for the decisive comparisons; mech_gated arm; VMWM write paths in the "
    "operator. All are part of this registered design (not amendments).",
]

TASK_DESC = {
    "markov": "REHAB-A informative task (camrehab.envs), one task family per seed, verification lag 2",
    "recurring": "silent recurring regimes R0 R1 R0 R1 (blocks of 30 episodes): R1 reverses every action's effect; "
                 "same public label; evaluation on both regimes (24 + 24 sealed episodes)",
    "delayed": "action effects delayed by one decision (clr.worlds delay 1), verification lag 4",
    "silent_rare": "60 episodes of unreachable objectives (every verified outcome 0), then 60 episodes of reachable "
                   "distant objectives with a rare binary verified outcome (random policy success 0.06-0.19 on dev "
                   "seeds 0-5); evaluation on the reachable objectives",
    "labworld": "CAM's LabWorld through CAM's contracts (ActionSpec, LabVerifier-signed outcome measurements): typed "
                "count quantities, exponential outcome delays 1 h - 3 days, delayed dependency (unlock), noisy TV, "
                "LabWorld's own mechanism change (change_at_s: w -> -w) for the second half of the learning stream; "
                "10 decisions per episode every 6 h, 6 proposals from LabWorld's tool menu, objective 30 adopters "
                "(LabConfig default) by the deadline; evaluation on both mechanisms (24 + 24 sealed episodes)",
    "sparse": "REHAB-A live-like regime (objective beyond the state clip, success impossible)",
}

MANIFESTS = {
    "C0": {
        "exp_id": "CAM-REHAB-C0",
        "question": "SYN-MECH §7 Stage C0 (pre-registered there): do the typed state fields of the REHAB-C tasks show "
                    "sparse in-degree AND recurring mechanism versions when measured label-free on the public "
                    "transition stream? If not, VMWM degenerates to Stage B on that task and its `mech` arms are not "
                    "run there.",
        "hypothesis": "[HYP] Passes on `recurring` only (the only task with recurring regimes); fails on markov, delayed, "
                      "silent_rare (stationary mechanisms) and on labworld (one non-recurring change; count variables).",
        "refutation": "Decision rule (fixed here): instrument = RES-E MechLearner(6 inputs [obs 4, executed proposal 2] "
                      "-> 4 outputs [observation change], default MechConfig, seed = dev seed), stream = REHAB-A's "
                      "uniform `frozen` policy through each task's 120-episode learning schedule, family label withheld. "
                      "sparse := every output's confirmed (else live) versions have <= 3 non-self parents; recurring := "
                      "MechLearner switch count >= 1 (re-activation of a stored version) AND some output has >= 2 "
                      "confirmed versions. A task PASSES iff sparse AND recurring in >= 2 of the 3 dev seeds. The "
                      "hypothesis is refuted for a task whose outcome differs from the prediction.",
        "architecture": {"instrument": "clr.mech.learner.MechLearner (read-only import)",
                         "statistic": "per output: confirmed versions, parent sets, non-self in-degree, activations; "
                                      "switch / spawn counts; ground truth (true parents, regime schedule) reported "
                                      "alongside from the evaluator"},
        "environment": {"tasks": {k: TASK_DESC[k] for k in ("markov", "recurring", "delayed", "silent_rare", "labworld")},
                        "cpu": "taskset 100-103, 1 thread"},
        "seeds": {"dev": [0, 1, 2], "sealed": 0, "evaluator_streams": "9_100_000 + seed; family offset = seed"},
        "budget": {"cpu": "1 CPU", "estimate": "< 1 min per task and seed"},
        "train_command": "taskset -c 100 python cam_rehab/C/scripts/c0_gate.py",
        "eval_command": "(same script; summary in results/cam_rehab/C/CAM-REHAB-C0/summary.json)",
        "expected_outputs": ["results/cam_rehab/C/CAM-REHAB-C0/<task>/seed<k>/result.json",
                             "results/cam_rehab/C/CAM-REHAB-C0/summary.json"],
    },
    "C1": {
        "exp_id": "CAM-REHAB-C1",
        "question": "Part 6 items 6 and 10, Part 5 §30 Stage F: at matched decision budgets on controlled tasks where "
                    "history / recurrence / delay matter, and on CAM's LabWorld, which learning conditions improve "
                    "verified held-out returns: original frozen CAM, existing learned CAM, the rehabilitated CAM with "
                    "its new learner disabled / enabled, with episodic retrieval disabled, with parametric knowledge "
                    "replaced by its initial state, kNN retrieval, REX-CAM (SYN-SIMPLE §7 six-arm comparison as "
                    "registered there) and, on tasks passing CAM-REHAB-C0, VMWM's mech / mech_gated?",
        "hypothesis": "[HYP] H1 cam_live (learned) > cam_frozen on markov at the full-authority policy (replicates A2). "
                      "H2 rehab_off = cam_live within +-0.10 normalised return (operator, information gate and lineage "
                      "gate change parameters / promotions, not decisions, in informative regimes). H3 rehab - rehab "
                      "with parametric knowledge at its initial state > 0 (CI excluding 0) at the learned policy on "
                      "markov. H4 on recurring and delayed, cam_live's learned policy beats retrieval (the core's history "
                      "integration matters where REHAB-A's tasks did not need it). REX (SYN-SIMPLE §7, verbatim): "
                      "(iii) - (ii) >= 0 held-out decision success; (iii) - (iv) > 0 with CI excluding 0; (v) = (iii) "
                      "and (vi) = (iii) bitwise. VMWM (SYN-MECH §7.5) where C0 passed: mech >= cam_live + 0.25 "
                      "and >= parametric + 0.15 normalised return; mech_reset loses >= 0.20 (REHAB-A's `parametric` is "
                      "not run: cam_live's full-authority learned policy stands in for it, a recorded deviation). "
                      "ADV-CAM §5 criteria reported alongside: mech - max(REX-CAM, retrieval) >= 0.15 with CI > 0 on "
                      "LabWorld and on a REHAB-A world; executed actions changed by mech_gated counted.",
        "refutation": "Paired over seeds (same sealed episodes), mean and 95 % t-interval. H1 refuted if the CI of "
                      "cam_live(learned) - cam_frozen on markov at 120 episodes includes or is below 0; H2 holds if the "
                      "CI of rehab_off - cam_live (ordinary policy) lies inside [-0.10, 0.10], is refuted if the CI "
                      "excludes 0, and is inconclusive otherwise; H3 refuted if the CI of "
                      "rehab(learned) - rehab(param_init) on markov includes or is below 0; H4 refuted per task if "
                      "cam_live(learned) - retrieval has a CI including or below 0. REX refuted (as registered) if "
                      "existing learned CAM (ii) beats REX-CAM (iii) by >= 0.05 held-out success on >= 2 of the 3 "
                      "controlled tasks {markov, recurring, delayed}, or if (iii) - (iv) <= 0 (mean over the 3 tasks); "
                      "evaluated on the ordinary policy (primary; the authority CAM would grant) and reported for the "
                      "learned policy. VMWM refuted where run if mech - cam_live < 0.25 or mech_reset - mech > -0.20.",
        "architecture": {
            "cam_frozen": "REHAB-A CamAgent (cam_live selection: context-proxy prior, LCL tilt, betting authority) with "
                          "every parameter update disabled",
            "cam_live": "REHAB-A CamAgent, faithful schedule (existing learned CAM)",
            "rehab": "rehab_c.rehab: REHAB-A copy + REHAB-B operator (governed, every write path incl. betting state, "
                     "anchors, RNGs, analytic head, trackers, lineage, archive; evaluation = empty write set) + "
                     "information gate (tau 1e-3 nats) + versioned float64 analytic head (progress, verified return G; "
                     "forgetting 1.0; re-versioned with exact backfill at granted promotions iff held-out log-lik does "
                     "not drop) entering U = (2/3)(Q + P_verified + G_hat) + lineage gate added to CAM's gate; "
                     "authority logic unchanged",
            "rehab_off": "rehab with the analytic head maintained but not in U (new learner disabled)",
            "rehab_noretr": "rehab with episodic retrieval disabled (context-proxy prior replaced by uniform)",
            "param_init (evaluation policy)": "ordinary policy with all parametric knowledge at its initial state "
                                              "(network weights; analytic head prior; REX readouts W = 0), "
                                              "non-parametric state as trained",
            "rex": "rehab_c.rex: REX-CAM (frozen 25-d public decision vector incl. last 2 transitions, psi 64 random "
                   "ReLU features, encoder 25-64-64 with gated deployed snapshot, exact ridge readouts lam_x 1e-6 / "
                   "lam_f 1.0, REX-C contexts with CUSUM on observation-change columns, commit gate every 50 events) "
                   "under CAM's betting authority; (iv) = param_init policy; (v) = archive deleted after training; "
                   "(vi) = fresh process after a hard kill + load",
            "retrieval": "REHAB-A RetrievalAgent (kNN k = 16 over all verified decisions, tilt alpha 4)",
            "mech / mech_gated": "rehab_c.mechagent, run on the tasks that passed CAM-REHAB-C0 (recurring, delayed, "
                                 "silent_rare, labworld; known before this registration): RES-E MechLearner world "
                                 "model (VMWM itself is not implemented; SYN-MECH §6 says to reuse RES-E's modules), "
                                 "particle-rollout scorer over the 6 proposals; mech = fixed authority alpha 4 "
                                 "(diagnostic), mech_gated = CAM's betting authority with the identification bonus only "
                                 "in the experiment channel (logged propensities); mech_reset = param_init policy; every "
                                 "write path registered with REHAB-B's operator (governed on seeds 0-4)",
            "code_sha256": "filled at registration"},
        "environment": {"tasks": TASK_DESC, "protocol": "120 learning episodes (blocks of 30; recurring R0 R1 R0 R1; "
                        "silent_rare 0 0 1 1); labworld 80 episodes of 10 decisions (blocks of 20, mechanism change "
                        "after 40); evaluations at 0/30/60/90/120 "
                        "episodes, 48 sealed episodes (two-regime tasks 24 + 24), policies ordinary / learned / "
                        "param_init; matched decision budgets: identical episode streams and objective budgets, "
                        "executed decisions reported", "cpu": "taskset 100-103, 1 thread per process, <= 4 processes"},
        "seeds": {"dev": list(range(20)), "sealed": 0,
                  "evaluator_streams": "9_200_000 + 10_000 * task_index(markov 0, recurring 1, delayed 2, silent_rare 3, "
                                       "labworld 4, sparse 5) + seed; family offset = seed (labworld world seed 1000 + "
                                       "seed); learner seed = seed"},
        "budget": {"cpu": "4 CPUs (100-103)", "estimate": "~25 CPU-h for everything listed; 4 CPUs => groups run in "
                   "priority order and lower-priority groups are reported only if they finish",
                   "priority": "decisive arms {cam_frozen, cam_live, rehab, rehab_off, rex, retrieval} (+ mech, mech_gated "
                               "on C0-passing tasks) x {markov, "
                               "recurring, delayed} seeds 0-9 first, then silent_rare and labworld seeds 0-9, then (after CAM-REHAB-C2) "
                               "seeds 10-19 on the 3 controlled tasks; silent_rare / labworld seeds 10-19 last (optional); rehab_noretr seeds 0-4 on the 3 controlled tasks; sparse seeds 0-4 with "
                               "{cam_frozen, cam_live, rex, retrieval}. Operator: rehab / rehab_off governed on seeds 0-4; "
                               "seeds 5-19 ungoverned after a registered bitwise equivalence check (governed vs "
                               "ungoverned, markov seeds 0-4: identical evaluation results and final weight digests); "
                               "if the check fails, all rehab cells run governed and fewer seeds are reported.",
                   "extra": "A2 cross-check: cam_live on markov with REHAB-A's exact evaluator (sealed 8_000_000 + seed, "
                            "label NOT withheld), seeds 0-4, must reproduce A2's cam_live numbers bitwise"},
        "train_command": "REHABC_CPU=<cpu> taskset -c <cpu> python cam_rehab/C/scripts/c1_usefulness.py --lane <cpu>",
        "eval_command": "python cam_rehab/C/scripts/analyze_c1.py",
        "expected_outputs": ["results/cam_rehab/C/CAM-REHAB-C1/<task>/<arm>/seed<k>/result.json",
                             "results/cam_rehab/C/CAM-REHAB-C1/summary.json"],
    },
    "C2": {
        "exp_id": "CAM-REHAB-C2",
        "question": "Part 6 / REHAB-A open item: does the existing learner's parameter drift across warm starts behave "
                    "like a random walk, and does the rehabilitated variant stop it?",
        "hypothesis": "[HYP] In the sparse (live-like) regime cam_live's across-warm-start increments are diffusive "
                      "(random-walk-like) with no capability gain; rehab (information gate + lineage gate) reduces the "
                      "across-warm-start displacement by >= 50 %. In the informative regime both drift, rehab less.",
        "refutation": "Per seed, theta_k = all trainable parameters at the end of run k (k = 1..8), increments "
                      "D_k = theta_k - theta_{k-1} for k = 2..8 (across warm starts). Statistics: mean cosine of "
                      "successive increments c; diffusion ratio R = |theta_8 - theta_1|^2 / sum_k |D_k|^2; MSD exponent "
                      "b (slope of log mean |theta_{1+m} - theta_1|^2 over m = 1..6); the same on the functional "
                      "output U over a fixed sealed probe set; capability slope of held-out learned-policy normalised "
                      "return over runs. 'Random walk' holds iff (sparse regime, cam_live) the seed-CI of c lies within "
                      "[-0.2, 0.2], the CI of R includes 1 and the CI of b includes 1; refuted otherwise (and the "
                      "observed form is reported: directed if R and b exceed their CIs' upper bounds, bounded if below). "
                      "'Rehab stops it' holds iff the paired CI of rehab / cam_live across-warm-start displacement "
                      "(sum_k |D_k|, k >= 2) lies below 0.5 in the sparse regime; refuted otherwise.",
        "architecture": {"arms": "cam_live (faithful) and rehab (C1's rehab, operator ungoverned after C1's "
                                 "equivalence check, else governed)", "code_sha256": "filled at registration"},
        "environment": {"protocol": "8 warm-started runs, 4 task families cycled (family label withheld), sparse "
                                    "regime 24 episodes per run, informative (markov) 30 episodes per run; after every "
                                    "run: weight snapshot (npz), U on 48 sealed probe states per family, held-out "
                                    "evaluation of all 4 families (16 sealed episodes each, ordinary + learned policy)",
                        "cpu": "taskset 100-103"},
        "seeds": {"dev": [0, 1, 2, 3, 4], "sealed": 0, "evaluator_streams": "9_300_000 + 1000 * regime_index + seed"},
        "budget": {"cpu": "4 CPUs", "estimate": "~3 CPU-h"},
        "train_command": "REHABC_CPU=<cpu> taskset -c <cpu> python cam_rehab/C/scripts/c2_randomwalk.py --lane <cpu>",
        "eval_command": "python cam_rehab/C/scripts/analyze_c2.py",
        "expected_outputs": ["results/cam_rehab/C/CAM-REHAB-C2/<regime>/<arm>/seed<k>/result.json",
                             "results/cam_rehab/C/CAM-REHAB-C2/summary.json"],
    },
}


def main(which):
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for k in which:
        m = dict(MANIFESTS[k])
        m.update(version=1, git_commit=commit, dependencies=deps(), status="registered", deviations=list(COMMON_DEV))
        m["architecture"] = {**m["architecture"], "code_sha256": ckit.code_digest()}
        d = os.path.join(EXPERIMENTS, m["exp_id"])
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "manifest.json")
        if not os.path.exists(path):
            with open(path + ".tmp", "w") as f:
                json.dump(m, f, indent=1, sort_keys=True)
            os.replace(path + ".tmp", path)
        os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
        print(k, register(path, registry=REGISTRY, actor=ckit.ACTOR))


if __name__ == "__main__":
    main(sys.argv[1:])
