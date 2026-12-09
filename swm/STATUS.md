# Status

Last updated 2026-12-09 ~03:00 UTC. Legend: **done** = implemented and verified by a run; **partial**; **blocked**
(reason); **not started**. "Done" never means a unit test only.

## Deliverables (from the brief, §16)
| # | deliverable | status | where |
|---|---|---|---|
| 1 | research report on NeoCognition / OSU-NLP lineage | partial: team reports done (A–J, L); synthesis into the final report pending | `archaeology/*.md` |
| 2 | verified inventory of reusable repos and components | done (commits, licences, what ran) | `third_party.lock`, `archaeology/*.md`, `report/ARCHITECTURE_SPEC.md` §2 |
| 3 | evidence-backed SWM architecture reconstruction | partial: spec v0.3 | `report/ARCHITECTURE_SPEC.md` |
| 4 | verified vs hypothesised distinction | done in spec v0.3 (V/S/I/O on every row) | same |
| 5 | working symbolic continual learner | done for ServeLearnBench (map + rules + experiment agenda; pilot run) and AutomationBench (map + rules + skills; smoke run). Skill replay gate implemented, not yet run on AB | `src/swm/` |
| 6 | upstream integration + licence attribution | partial: official SLB runner/agent/verifier used unchanged; AB tools + rubric imported; fetch script | `src/swm/adapters/`, `scripts/fetch_upstream.sh` |
| 7 | adapters to public benchmarks | done: ServeLearnBench, AutomationBench. Infeasible here: OSWorld, WebArena (no KVM / disk); ApprenticeBench unreleased | `src/swm/adapters/` |
| 8 | reproducible baselines | in progress: SLB Blind/Oracle/RAG (official) + notes + consolidated notes, DeepSeek and GLM executors | `experiments/suite_*.txt` |
| 9 | actual experimental runs | in progress: banking_l1 GLM wave running; DeepSeek wave queued for 04:00 UTC (off-peak) | `EXPERIMENTS.md`, `results/slb/` |
| 10 | learning curves and comparative graphs | partial: scripts ready (`scripts/slb_figures.py`, `scripts/make_figures.py`); no full-run figures yet | `figures/` |
| 11 | retention / forgetting evaluations | not started (SLB windows give drift/reversion; cross-scenario retention planned) | |
| 12 | generalisation and counterfactual prediction evaluations | not started | |
| 13 | cross-model transfer evaluations | partial: frozen-memory transplant method implemented (`TransplantMethod`); runs pending | |
| 14 | ablations | queued: SWM without experiment agenda (banking_l1 wave 1) | |
| 15 | cost and compute analysis | partial: per-call ledger, metered per run; figures pending | `results/cost_ledger.jsonl` |
| 16 | inspectable learned knowledge and skills | partial: every run saves `memory/swm/swm.json`, changelog, snapshots, `learning_log.jsonl` with injected text | `results/slb/*/memory/` |
| 17 | CAM integration interface | not started | |
| 18 | install / run commands | partial | `README.md`, `scripts/fetch_upstream.sh` |
| 19 | persistent ledger and checkpoints | done (kept current) | `LEDGER.md`, `TODO.md`, `EXPERIMENTS.md`, `BUDGET.md`, this file |
| 20 | final report | not started | |
