# Crucible Superlearning Observatory: summary

Generated 2026-12-09T02:47:02+00:00 from records only (source commit `61dfac4cb694`).

* **Verified discoveries (D1-D5): 0**
* Unverified candidates: 25
* Verified registry: absent; candidate registry: present
* Runs with run records: 13 (2 IN PROGRESS, 11 ended); under the D0-D5 discovery protocol: 13
* Historical entries: 7 (labelled HISTORICAL; none is a verified discovery)

## Runs

| run | experiment | architecture | seed | status | transitions | verified |
|---|---|---|---|---|---|---|
| cam-s0 | c6-phase2-dev-pilot-1 | CAM-baseline (cam) | 0 | IN PROGRESS | 1,001,842 | 0 |
| cam-s2 | c6-phase2-dev-pilot-1 | CAM-baseline (cam) | 2 | IN PROGRESS | 167,199 | 0 |
| frozen-s0 | c6-phase2-dev-pilot-1 | frozen (frozen) | 0 | COMPLETED | 1,001,245 | 0 |
| frozen-s1 | c6-phase2-dev-pilot-1 | frozen (frozen) | 1 | COMPLETED | 1,001,117 | 0 |
| frozen-s2 | c6-phase2-dev-pilot-1 | frozen (frozen) | 2 | COMPLETED | 1,002,002 | 0 |
| ppo-s0 | c6-phase2-dev-pilot-1 | recurrent_ppo (ppo_rnn) | 0 | COMPLETED | 10,003,279 | 0 |
| ppo-s1 | c6-phase2-dev-pilot-1 | recurrent_ppo (ppo_rnn) | 1 | COMPLETED | 10,002,636 | 0 |
| ppo-s2 | c6-phase2-dev-pilot-1 | recurrent_ppo (ppo_rnn) | 2 | COMPLETED | 10,003,656 | 0 |
| random-s0 | c6-phase2-dev-pilot-1 | random (random) | 0 | COMPLETED | 1,001,781 | 0 |
| random-s1 | c6-phase2-dev-pilot-1 | random (random) | 1 | COMPLETED | 1,001,154 | 0 |
| random-s2 | c6-phase2-dev-pilot-1 | random (random) | 2 | COMPLETED | 1,001,937 | 0 |
| wm_dreamer-s0 | c6-phase2-dev-pilot-1 | wm_dreamer (dreamer) | 0 | COMPLETED | 1,002,399 | 0 |
| wm_dreamer-s1 | c6-phase2-dev-pilot-1 | wm_dreamer (dreamer) | 1 | COMPLETED | 1,003,055 | 0 |

## Figures

| figure | status | file |
|---|---|---|
| G01 Cumulative verified discoveries vs real agent-environment transitions | IN PROGRESS | figures/discovery_vs_steps.png |
| G02 Discovery probability vs experience (right-censored) | IN PROGRESS | figures/discovery_probability.png |
| G03 Discovery acquisition cost across successive mechanism families | NOT MEASURED | figures/acquisition_cost.png |
| G04 Forward-transfer efficiency (fresh / continual acquisition cost) | HISTORICAL | figures/forward_transfer.png |
| G05 Verified discovery dependency depth | IN PROGRESS | figures/discovery_complexity.png |
| G06 Retention and catastrophic forgetting | NOT MEASURED | figures/retention_curves.png |
| G07 Capability retention heatmap | NOT MEASURED | figures/retention_heatmap.png |
| G08 Verified discoveries vs computational expenditure | IN PROGRESS | figures/discovery_vs_compute.png |
| G09 Architecture and ablation comparison | IN PROGRESS | figures/architecture_ablations.png |
| G10 Learned skill repertoire | NOT MEASURED | figures/learned_skills.png |
| G11 Learned skill hierarchy | NOT MEASURED | figures/skill_hierarchy.svg |
| G12 Causal prediction and active experimentation | IN PROGRESS | figures/causal_prediction.png |
| G13 Generalization: zero-shot and after controlled adaptation | HISTORICAL | figures/generalization.png |
| G14 Exploration and failure diagnostics | IN PROGRESS | figures/failure_diagnostics.png |
| G15 Open-ended learning progress | IN PROGRESS | figures/open_ended_progress.png |
| S01 Simulator and learner throughput | IN PROGRESS | figures/throughput.png |
| S02 Training loss components | IN PROGRESS | figures/training_losses.png |
| S03 Parameter-update magnitudes and model size | IN PROGRESS | figures/update_magnitudes.png |
| S04 Compute vs sample-efficiency Pareto frontier | IN PROGRESS | figures/compute_sample_pareto.png |
| S05 Discovery efficiency per parameter | IN PROGRESS | figures/discovery_per_parameter.png |
| ENG-G03 Discovery acquisition cost across successive mechanism families [ENGINEERING EVIDENCE (mechanics only; not learning evidence)] | ENGINEERING EVIDENCE | figures/engineering_acquisition_cost.png |
| ENG-G04 Forward-transfer efficiency (fresh / continual acquisition cost) [ENGINEERING EVIDENCE (mechanics only; not learning evidence)] | NOT MEASURED | figures/engineering_forward_transfer.png |
| ENG-G06 Retention and catastrophic forgetting [ENGINEERING EVIDENCE (mechanics only; not learning evidence)] | ENGINEERING EVIDENCE | figures/engineering_retention_curves.png |
| ENG-G07 Capability retention heatmap [ENGINEERING EVIDENCE (mechanics only; not learning evidence)] | ENGINEERING EVIDENCE | figures/engineering_retention_heatmap.png |
| ENG-G15 Open-ended learning progress [ENGINEERING EVIDENCE (mechanics only; not learning evidence)] | ENGINEERING EVIDENCE | figures/engineering_open_ended_progress.png |

## Historical evidence (HISTORICAL)

* **L1-C** (confirmatory (registered in EXPERIMENT_REGISTRY)): L1-C: elementary intake control on level-0 worlds. Verdict PASS. Not a discovery under D0-D5: a registered intake-competence test with a declared reward. DECISION_LOG D6-29, D6-33.
* **L4-T** (confirmatory (registered in EXPERIMENT_REGISTRY)): L4-T: transfer of intake control from level-0 to level-1 worlds. Verdict PASS. Not a discovery under D0-D5: a registered transfer test of intake competence with a declared reward. DECISION_LOG D6-73, D6-86, D6-88, D6-89.
* **L1-A2** (confirmatory (registered)): L1-A2: viability-signal PPO does not acquire net chemical energy. Verdict FAIL. A failed competence test; no discovery claim. DECISION_LOG D6-29.
* **L2-dev** (development (never evidence for L2)): L2 development gate: prediction and intervention on hidden mechanisms. Verdict FAIL. A failed attempt at measured causal prediction and intervention (D1/D2-like); no discovery. DECISION_LOG D6-83, D6-84.
* **L2v2-stage0** (development): L2 v2 stage 0: no reward event in 6M agent-steps. Verdict STOP. A failed learnability screen; no discovery. DECISION_LOG D6-85, D6-87.
* **L3** (development and diagnostic): L3: DEFERRED with a documented negative feasibility result. Verdict DEFERRED. A failed and deferred attempt; no discovery. DECISION_LOG D6-39, D6-49, D6-53, D6-56, D6-63.
* **L1-V-phaseA** (development (pilot validation pool; never sealed)): L1-V Phase A: priced intake collapses to WAIT. Verdict FAIL (development gate). A failed development attempt; no discovery. DECISION_LOG D6-68, D6-69.

Every unmeasured value is NOT MEASURED; running experiments are IN PROGRESS. Data: metrics.json, benchmark_curves.csv, architecture_comparison.csv, retention_matrix.csv, discovery_registry.jsonl. Integrity: MANIFEST.sha256.
