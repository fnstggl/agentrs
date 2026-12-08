# Crucible Superlearning Observatory: summary

Generated 2026-12-08T12:05:48+00:00 from records only (source commit `4ec99ec7ee66`).

* **Verified discoveries (D1-D5): 0**
* Unverified candidates: 0
* Verified registry: absent; candidate registry: absent
* Runs with run records: 3 (0 IN PROGRESS, 3 ended); under the D0-D5 discovery protocol: 0
* Historical entries: 7 (labelled HISTORICAL; none is a verified discovery)

## Runs

| run | experiment | architecture | seed | status | transitions | verified |
|---|---|---|---|---|---|---|
| throughput-frozen-L0-20261208T112045 | UNSPECIFIED:throughput | frozen (frozen) | 0 | COMPLETED | 1,575,471 | NOT MEASURED (not a discovery-protocol run) |
| throughput-ppo-L0-20261208T112332 | UNSPECIFIED:throughput | recurrent_ppo (ppo_rnn) | 0 | COMPLETED | 459,613 | NOT MEASURED (not a discovery-protocol run) |
| throughput-random-L0-20261208T111801 | UNSPECIFIED:throughput | random (random) | 0 | COMPLETED | 2,779,329 | NOT MEASURED (not a discovery-protocol run) |

## Figures

| figure | status | file |
|---|---|---|
| G01 Cumulative verified discoveries vs real agent-environment transitions | ZERO VERIFIED DISCOVERIES | figures/discovery_vs_steps.png |
| G02 Discovery probability vs experience (right-censored) | NOT MEASURED | figures/discovery_probability.png |
| G03 Discovery acquisition cost across successive mechanism families | NOT MEASURED | figures/acquisition_cost.png |
| G04 Forward-transfer efficiency (fresh / continual acquisition cost) | HISTORICAL | figures/forward_transfer.png |
| G05 Verified discovery dependency depth | ZERO VERIFIED DISCOVERIES | figures/discovery_complexity.png |
| G06 Retention and catastrophic forgetting | NOT MEASURED | figures/retention_curves.png |
| G07 Capability retention heatmap | NOT MEASURED | figures/retention_heatmap.png |
| G08 Verified discoveries vs computational expenditure | ZERO VERIFIED DISCOVERIES | figures/discovery_vs_compute.png |
| G09 Architecture and ablation comparison | HISTORICAL | figures/architecture_ablations.png |
| G10 Learned skill repertoire | NOT MEASURED | figures/learned_skills.png |
| G11 Learned skill hierarchy | NOT MEASURED | figures/skill_hierarchy.svg |
| G12 Causal prediction and active experimentation | HISTORICAL | figures/causal_prediction.png |
| G13 Generalization: zero-shot and after controlled adaptation | HISTORICAL | figures/generalization.png |
| G14 Exploration and failure diagnostics | HISTORICAL | figures/failure_diagnostics.png |
| G15 Open-ended learning progress | ZERO VERIFIED DISCOVERIES | figures/open_ended_progress.png |

## Historical evidence (HISTORICAL)

* **L1-C** (confirmatory (registered in EXPERIMENT_REGISTRY)): L1-C: elementary intake control on level-0 worlds. Verdict PASS. Not a discovery under D0-D5: a registered intake-competence test with a declared reward. DECISION_LOG D6-29, D6-33.
* **L4-T** (confirmatory (registered in EXPERIMENT_REGISTRY)): L4-T: transfer of intake control from level-0 to level-1 worlds. Verdict PASS. Not a discovery under D0-D5: a registered transfer test of intake competence with a declared reward. DECISION_LOG D6-73, D6-86, D6-88, D6-89.
* **L1-A2** (confirmatory (registered)): L1-A2: viability-signal PPO does not acquire net chemical energy. Verdict FAIL. A failed competence test; no discovery claim. DECISION_LOG D6-29.
* **L2-dev** (development (never evidence for L2)): L2 development gate: prediction and intervention on hidden mechanisms. Verdict FAIL. A failed attempt at measured causal prediction and intervention (D1/D2-like); no discovery. DECISION_LOG D6-83, D6-84.
* **L2v2-stage0** (development): L2 v2 stage 0: no reward event in 6M agent-steps. Verdict STOP. A failed learnability screen; no discovery. DECISION_LOG D6-85, D6-87.
* **L3** (development and diagnostic): L3: DEFERRED with a documented negative feasibility result. Verdict DEFERRED. A failed and deferred attempt; no discovery. DECISION_LOG D6-39, D6-49, D6-53, D6-56, D6-63.
* **L1-V-phaseA** (development (pilot validation pool; never sealed)): L1-V Phase A: priced intake collapses to WAIT. Verdict FAIL (development gate). A failed development attempt; no discovery. DECISION_LOG D6-68, D6-69.

Every unmeasured value is NOT MEASURED; running experiments are IN PROGRESS. Data: metrics.json, benchmark_curves.csv, architecture_comparison.csv, retention_matrix.csv, discovery_registry.jsonl. Integrity: MANIFEST.sha256.
