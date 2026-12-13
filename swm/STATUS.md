# Status

Last updated 2026-12-11 00:32 UTC (Phase III launch). Legend: **done** = implemented and verified by a run; **partial**; **blocked** (reason); **not started**. "Done" never means a unit test only. Phase II corrections are marked **(P2)**.

## Deliverables (from the brief, §16) — Phase I items

| # | deliverable | status | where |
|---|---|---|---|
| 1 | research report on NeoCognition / OSU-NLP lineage | done: team reports (A–J, L) plus the synthesis in REPORT §1 and spec §1–2 | `archaeology/*.md`, `report/` |
| 2 | verified inventory of reusable repos and components | done (commits, licences, what ran) | `third_party.lock`, `archaeology/*.md`, spec §2 |
| 3 | evidence-backed SWM architecture reconstruction | done as spec v0.5; v2 architecture in ARCHITECTURE_V2.md (draft 0.5) | `report/ARCHITECTURE_SPEC.md`, `report/ARCHITECTURE_V2.md` |
| 4 | verified vs hypothesised distinction | done (V/S/I/O on every row) | same |
| 5 | working symbolic continual learner | partial **(P2)**: SLB learner (map + rules + agenda) works on two scenarios, two builders; AB: Phase I pilot had admission gate OFF (corrected P2 audit); Phase II SWMv2 (swm2/) implements full admission ladder but no production-admissible skill has reached execute yet | `src/swm/` (v1, frozen), `src/swm2/` (v2, active) |
| 6 | upstream integration + licence attribution | done: official SLB runner/agent/verifier used unchanged; AB tools + rubric imported; fetch script | `src/swm/adapters/`, `scripts/fetch_upstream.sh` |
| 7 | adapters to public benchmarks | done: ServeLearnBench, AutomationBench, CAM2 environments. Infeasible here: OSWorld, WebArena (no KVM / disk); ApprenticeBench unreleased; SkillWeaver / AppWorld not run (budget, see TODO) | `src/swm/adapters/` |
| 8 | reproducible baselines | done on SLB: Blind, Oracle, RAG (official methods); consolidated notes (scoped and unscoped); transplants | `experiments/suite_*.txt`, `EXPERIMENTS_REGISTRY.md` |
| 9 | actual experimental runs | done Phase I SLB; Phase II NEO main builds (100 tasks each), practice pilot, A task ablation, round-2 acceptance runs | `EXPERIMENTS_REGISTRY.md`, `results/` |
| 10 | learning curves and comparative graphs | partial: 17 figures from Phase I SLB runs with CSVs; NEO learning curves pending (need test results) | `figures/` |
| 11 | retention / forgetting evaluations | partial: DS chains done, no forgetting for either method (SWM 100 → 100, notes 89.6 → 89.6); one seed each; GLM chains stopped for budget | `results/slb_chain/` |
| 12 | generalisation and counterfactual prediction evaluations | partial: world-model exam on 7 banking_l1 memories plus six equal-budget banking_l2 memories (F11 fails: +0.2 [−12.2, 12.0]); held-out scenario test done. Unseen-mechanism split (F4) not built | `results/exam/`, `src/swm/eval/slb_exam.py` |
| 13 | cross-model transfer evaluations | partial: 3 transplants GLM-built → DS executor. DS-built → GLM not run (OpenRouter budget) | `results/slb/slb_b1_tx_*` |
| 14 | ablations | partial: swm_v2 (verified change claims) on banking_l2 exploratory; A task ablation (pre-registered): +0.1748 [+0.0813, +0.2736], CONFIRMED. No-agenda and map-only ablations not run (budget) | `results/p2_dev/acceptance/RESULTS_live_A_taskablation.md` |
| 15 | cost and compute analysis | done for SLB: per-call ledger, per-run metering, learning cost per block, F3/F6 tables | `results/cost_ledger.jsonl`, `scripts/slb_learning_cost.py`, REPORT §4.8 |
| 16 | inspectable learned knowledge and skills | done for SLB v1; Phase II: every AB round-2 run saves a system/ archive; NEO builds have knowledge/ at `results/p2_dev/neo_ab/builds/` | `results/slb/*/memory/`, `results/p2_dev/neo_ab/builds/` |
| 17 | CAM integration interface | partial: bridge code tested on CAM2's fixture; no CAM training run uses SWM data | `report/CAM_INTERFACE.md`, `src/swm/adapters/cam2.py` |
| 18 | install / run commands | done | `README.md`, `scripts/fetch_upstream.sh`, REPORT §7 |
| 19 | persistent ledger and checkpoints | done (kept current through Phase II) | `LEDGER.md`, `TODO.md`, `EXPERIMENTS_REGISTRY.md`, `BUDGET.md`, this file |
| 20 | final report | partial: Phase I draft complete; Phase II results and acceptance reconciliation in `report/P3_ACCEPTANCE_RECONCILIATION.md`; Phase I F1–F12 table in REPORT §5 | `report/REPORT.md`, `report/P3_ACCEPTANCE_RECONCILIATION.md` |

## Phase II deliverables (new in Phase II)

| item | status | where |
|---|---|---|
| SWMv2 architecture (knowledge repo, WM, skills, sandbox, L0–L3) | done: 217 tests pass on AB venv | `src/swm2/`, `report/ARCHITECTURE_V2.md` |
| AB reservation and held-out guard | done: 79 HO-ID + 77 HO-APPS tasks reserved (sha a33aabc5, amendment 1) | `archaeology/raw/P2_env/ab_reservation*.json` |
| NEO AB main builds swm_pro_1x and swm_flash_1x | done: 100/100 learning tasks complete | `results/p2_dev/neo_ab/builds/` |
| NEO practice pilot 20261210r | done: GO — 10/10 tasks, 1 L2 skill, 26 natural pool episodes, $0.058/task | `results/p2_dev/neo_ab_practice_pilot2/go_no_go.md` |
| A task ablation (pre-registered) | CONFIRMED: +0.1748 CI95 [+0.081, +0.274] learned−fresh score | `results/p2_dev/acceptance/RESULTS_live_A_taskablation.md` |
| Item-A skill re-synthesis (pre-registered) | done: 9 admitted_L1, 0 L2 — criterion (≥3 L2) NOT MET | `results/p2_dev/acceptance/` |
| Round-2 acceptance (A, B, E, G, H2, I) | A FAIL, B FAIL, E PASS, G INCOMPLETE, H2 PENDING, I PASS | `results/p2_dev/acceptance/round2/`, `report/P3_ACCEPTANCE_RECONCILIATION.md` |
| Independent skills reviews (four rounds) | done: ladder converged to no production-admissible execute skill; R2.8b (effect contracts) in progress | `archaeology/P2_review*.md` |

## Current live evidence (Phase II, as at 2026-12-11 00:32 UTC)

| evidence | value | notes |
|---|---|---|
| SWM vs notes, banking_l2 held-out, equal budget (pre-registered 2+2) | H −4.3 [−10.2, 1.6] | **no difference** (F1 fails on held-out) |
| SWM vs notes, banking_l2 held-out, robustness 3+3 | H −3.4 [−9.1, 2.3] | confirms no difference |
| SWM vs notes, banking_l1 dev, equal budget (pre-registered 2+2) | H +9.5 [1.2, 18.5] | development scenario only; not held-out |
| SWM vs notes, banking_l1 dev, robustness 3+3 | H +10.7 [3.6, 17.9] | development scenario only |
| SWM cheaper to learn on banking_l2 | 32–37% less per block | metered off-peak |
| A task ablation: learned − fresh on 35 dev tasks × 3 reps | +0.1748 [+0.0813, +0.2736] score | CONFIRMED pre-registered |
| Criterion E: ON−OFF cluster CI95 | [−0.0287, −0.0968, +0.0379] lower bound −0.0968 > −0.10 | PASS |
| Criterion I: restart robustness | 7/7 digests equal, 2/39 write refusals | PASS |
| NEO builds: 100/100 learning tasks each | swm_pro_1x and swm_flash_1x | test phase pending |
| Practice pilot: 1 L2 skill in 10 tasks | s-mark-gmail-message-read-v2 | GO for full practice build |
| Skills re-synthesis: 9 admitted_L1, 0 L2 | criterion requires ≥3 L2 | NOT MET |
