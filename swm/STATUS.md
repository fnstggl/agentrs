# Status

Last updated 2026-12-09 21:12 UTC. Legend: **done** = implemented and verified by a run; **partial**; **blocked**
(reason); **not started**. "Done" never means a unit test only.

## Deliverables (from the brief, §16)
| # | deliverable | status | where |
|---|---|---|---|
| 1 | research report on NeoCognition / OSU-NLP lineage | done: team reports (A–J, L) plus the synthesis in REPORT §1 and spec §1–2 | `archaeology/*.md`, `report/` |
| 2 | verified inventory of reusable repos and components | done (commits, licences, what ran) | `third_party.lock`, `archaeology/*.md`, spec §2 |
| 3 | evidence-backed SWM architecture reconstruction | done as spec v0.5, revised by the held-out result | `report/ARCHITECTURE_SPEC.md` |
| 4 | verified vs hypothesised distinction | done (V/S/I/O on every row) | same |
| 5 | working symbolic continual learner | done for ServeLearnBench (map + rules + agenda; full streams, two scenarios, two builders). AutomationBench (map + rules + skills): 12 + 12-task feasibility pilot; 6 skills were stored *without* the admission gate (it was off; corrected after the P2 audit), none validated, so the skills path is not yet working | `src/swm/` |
| 6 | upstream integration + licence attribution | done: official SLB runner/agent/verifier used unchanged; AB tools + rubric imported; fetch script | `src/swm/adapters/`, `scripts/fetch_upstream.sh` |
| 7 | adapters to public benchmarks | done: ServeLearnBench, AutomationBench, CAM2 environments. Infeasible here: OSWorld, WebArena (no KVM / disk); ApprenticeBench unreleased; SkillWeaver / AppWorld not run (budget, see TODO) | `src/swm/adapters/` |
| 8 | reproducible baselines | done on SLB: Blind, Oracle, RAG (official methods); consolidated notes (scoped and unscoped); transplants | `experiments/suite_*.txt`, `EXPERIMENTS.md` |
| 9 | actual experimental runs | done: banking_l1 (GLM and DS builders), banking_l2 held out (DS; first test confounded by learner budget exhaustion), the pre-registered equal-budget banking_l2 replication (valid; SWM = notes on accuracy, SWM cheaper; third seed per arm added as a robustness check, same result), the pre-registered equal-budget banking_l1 rerun (3 + 3; SWM more accurate on the development scenario, +10.7 [3.6, 17.9]), retention chains (DS), swm_v2, DS-Pro builder, AB feasibility pilot | `EXPERIMENTS.md`, `results/` |
| 10 | learning curves and comparative graphs | partial: 17 figures from real runs (4 sets of 4 plus the learner no-update chart) with CSVs. Fewer than the 24 the brief asks for | `figures/` |
| 11 | retention / forgetting evaluations | partial: DS chains done, no forgetting for either method (SWM 100 → 100, notes 89.6 → 89.6); one seed each; GLM chains stopped for budget | `results/slb_chain/` |
| 12 | generalisation and counterfactual prediction evaluations | partial: world-model exam on 7 banking_l1 memories, on the first (budget-confounded) banking_l2 memories and, pre-registered, on the six equal-budget banking_l2 memories (F11 fails: +0.2 [−12.2, 12.0]); held-out scenario test done. Unseen-mechanism split (F4) not built | `results/exam/`, `src/swm/eval/slb_exam.py` |
| 13 | cross-model transfer evaluations | partial: 3 transplants GLM-built → DS executor. DS-built → GLM not run (OpenRouter budget) | `results/slb/slb_b1_tx_*` |
| 14 | ablations | partial: swm_v2 (verified change claims) on banking_l2, 2 seeds, confounded (§4.0/§4.6). No-agenda and map-only ablations not run (budget) | |
| 15 | cost and compute analysis | done for SLB: per-call ledger, per-run metering, learning cost per block, F3/F6 tables | `results/cost_ledger.jsonl`, `scripts/slb_learning_cost.py`, REPORT §4.8 |
| 16 | inspectable learned knowledge and skills | done: every run saves the SWM, changelog, per-block snapshots and exact injected text; browsable per run in the site | `results/slb/*/memory/`, `report/site/memories/` |
| 17 | CAM integration interface | partial: bridge code tested on CAM2's fixture; no CAM training run uses SWM data | `report/CAM_INTERFACE.md`, `src/swm/adapters/cam2.py` |
| 18 | install / run commands | done | `README.md`, `scripts/fetch_upstream.sh`, REPORT §7 |
| 19 | persistent ledger and checkpoints | done (kept current) | `LEDGER.md`, `TODO.md`, `EXPERIMENTS.md`, `BUDGET.md`, this file |
| 20 | final report | partial: draft with all results (main, held-out, equal-budget replication, retention, AB pilot) and the F1–F12 table; open items in TODO | `report/REPORT.md`, `report/site/` |
