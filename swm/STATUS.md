# Status

Last updated 2026-12-09 06:25 UTC. Legend: **done** = implemented and verified by a run; **partial**; **blocked**
(reason); **not started**. "Done" never means a unit test only.

## Deliverables (from the brief, §16)
| # | deliverable | status | where |
|---|---|---|---|
| 1 | research report on NeoCognition / OSU-NLP lineage | done: team reports (A–J, L) plus the synthesis in REPORT §1 and spec §1–2 | `archaeology/*.md`, `report/` |
| 2 | verified inventory of reusable repos and components | done (commits, licences, what ran) | `third_party.lock`, `archaeology/*.md`, spec §2 |
| 3 | evidence-backed SWM architecture reconstruction | done as spec v0.5, revised by the held-out result | `report/ARCHITECTURE_SPEC.md` |
| 4 | verified vs hypothesised distinction | done (V/S/I/O on every row) | same |
| 5 | working symbolic continual learner | done for ServeLearnBench (map + rules + agenda; full streams, two scenarios, two builders). AutomationBench (map + rules + skills): smoke only; feasibility pilot scheduled 10:00 UTC | `src/swm/` |
| 6 | upstream integration + licence attribution | done: official SLB runner/agent/verifier used unchanged; AB tools + rubric imported; fetch script | `src/swm/adapters/`, `scripts/fetch_upstream.sh` |
| 7 | adapters to public benchmarks | done: ServeLearnBench, AutomationBench, CAM2 environments. Infeasible here: OSWorld, WebArena (no KVM / disk); ApprenticeBench unreleased; SkillWeaver / AppWorld not run (budget, see TODO) | `src/swm/adapters/` |
| 8 | reproducible baselines | done on SLB: Blind, Oracle, RAG (official methods); consolidated notes (scoped and unscoped); transplants | `experiments/suite_*.txt`, `EXPERIMENTS.md` |
| 9 | actual experimental runs | done: banking_l1 (GLM and DS builders), banking_l2 held out (DS, pre-registered; GLM truncated by budget). Pending 10:00 UTC: retention chains, swm_v2, pro builder, AB pilot | `EXPERIMENTS.md`, `results/` |
| 10 | learning curves and comparative graphs | partial: 12 figures from real runs (3 sets of 4: test per window, serving curve, memory and learning cost, Hidden vs cost) with CSVs. Fewer than the 24 the brief asks for | `figures/` |
| 11 | retention / forgetting evaluations | partial: within-stream drift covered by SLB windows; cross-scenario chains in phase 2, resume 10:00 UTC | `results/slb_chain/` |
| 12 | generalisation and counterfactual prediction evaluations | partial: world-model exam on 7 banking_l1 memories (banking_l2 exam running); held-out scenario test done. Unseen-mechanism split (F4) not built | `results/exam/`, `src/swm/eval/slb_exam.py` |
| 13 | cross-model transfer evaluations | partial: 3 transplants GLM-built → DS executor. DS-built → GLM not run (OpenRouter budget) | `results/slb/slb_b1_tx_*` |
| 14 | ablations | partial: swm_v2 (verified change claims) on banking_l2, resumes 10:00 UTC. No-agenda and map-only ablations not run (budget) | |
| 15 | cost and compute analysis | done for SLB: per-call ledger, per-run metering, learning cost per block, F3/F6 tables | `results/cost_ledger.jsonl`, `scripts/slb_learning_cost.py`, REPORT §4.8 |
| 16 | inspectable learned knowledge and skills | done: every run saves the SWM, changelog, per-block snapshots and exact injected text; browsable per run in the site | `results/slb/*/memory/`, `report/site/memories/` |
| 17 | CAM integration interface | partial: bridge code tested on CAM2's fixture; no CAM training run uses SWM data | `report/CAM_INTERFACE.md`, `src/swm/adapters/cam2.py` |
| 18 | install / run commands | done | `README.md`, `scripts/fetch_upstream.sh`, REPORT §7 |
| 19 | persistent ledger and checkpoints | done (kept current) | `LEDGER.md`, `TODO.md`, `EXPERIMENTS.md`, `BUDGET.md`, this file |
| 20 | final report | partial: draft with main and held-out results and the F1–F12 table; retention, variants and AB pending | `report/REPORT.md`, `report/site/` |
