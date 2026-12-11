# Outstanding tasks (keep current; top = next)

Last updated: 2026-12-11 00:32 UTC (Phase III launch). Budget: DeepSeek $44.45 of $87.35; OpenRouter $5.90 of $6.

## Completed (Phase I, 2026-12-09)
- Equal-budget banking_l2 replication (pre-registered): SWM − notes H −4.3 [−10.2, 1.6], no difference (F1 fails)
- Equal-budget banking_l1 rerun (pre-registered): +9.5 [1.2, 18.5] 2+2; 3+3 +10.7 [3.6, 17.9] (dev scenario only)
- F11 exam on equal-budget banking_l2 memories: +0.2 [−12.2, 12.0], F11 fails
- DS retention chains: SWM 100→100, notes 89.6→89.6 (1 seed; notes chain confounded 57% no-update)
- SLB Blind/Oracle/RAG/transplant baselines; all GLM and DS banking_l1/l2 controlled runs

## Completed (Phase II, 2026-12-10)
- SWMv2 architecture: knowledge, WM, skills, sandbox, L0–L3 (217 tests, 0 failures on AB venv)
- Independent skills reviews 1–4; ladder converged to effect contracts (R2.8b)
- A task ablation (pre-registered): CONFIRMED +0.1748 [+0.081, +0.274]
- Item-A skill re-synthesis: 9 admitted_L1, 0 L2 — criterion NOT MET
- NEO main builds swm_pro_1x and swm_flash_1x: 100/100 learning tasks complete
- Practice pilot 20261210r: GO (1 L2 skill in 10 tasks)
- Round-2 acceptance: I PASS; E PASS; A FAIL; B FAIL
- I-R2 live pass (04:33 12-10, $0.1011)
- MAP team: swm2/map/ (11 services, 93 routes)

## Pending experiments (needs container; off-peak only)

### HIGH priority
1. **NEO test phase** (~$10–14, cap $25): pre-registered commands in `results/p2_dev/neo_ab/logs/main_test_cmd.sh`
   - base arm: 81 tasks × 2 reps ($2.30); prim arm: swm_pro_1x:all × 2 reps ($2.90); 4 variants × 1 rep ($5.80)
   - Snapshot neo_a1/r2_806963498841, SHA c4f916b3; NEVER open test_dev tasks
2. **NEO practice full build** (cap $8.00): `results/p2_dev/neo_ab/logs/practice_full_cmd.sh`
   - swm_flash_1x_practice (100 learning tasks + practice episodes); snapshot neo_a3/r2_5c9586a49701

### MEDIUM priority
3. **G-R2 restart** (cap $1.45, run id GR2_20261210): full restart of interrupted G criterion (53/105 done, $0.4429)
   - Off-peak only, --date 20261210. NEVER relaunch if it fails again (report incomplete)
4. **H2-measure** (cap $2.51): run AFTER G-R2 or G is marked done; gold sha256 `fe5a64ed…df4` already committed
   - Off-peak, --date 20261210

## Phase III engineering priorities ($0, macOS-compatible)

### Team A: Knowledge acquisition (CRITICAL)
- 20/37 Phase I failures: knowledge never learned
- Root causes: budget exhaustion, single-episode support 93%, 55% entries contain record IDs, poor credit assignment
- Implement 6 recommendations from `archaeology/P2_diagnosis_live_AE.md` §5
- Path: `src/swm2/learner/`, `experiments/p3/acquisition/`

### Team B: Knowledge-to-action utilization (HIGH)
- 16/37 Phase I failures: knowledge retrieved but not used
- Five mechanisms (action-conditioned retrieval, precondition checking, predictive action evaluation, etc.)
- Path: `src/swm2/runtime/utilization/`

### Team C: Executable skills (HIGH)
- Practice pilot showed 1 L2 skill in 10 tasks; full 100-task build needed
- Primary goal: ≥3 L2 admitted skills from the practice build
- Path: `src/swm2/skills/`, practice loop `src/swm2/skills/sw_port/practice.py`

### Team D: Predictive world model (MEDIUM)
- Round-2 B FAIL: prequential accuracy 95.75% but criterion not fully met (LLM without WM baseline not beaten)
- Path: `src/swm2/wm/`

## Known issues / constraints
- DeepSeek learner budget exhaustion: every DS SWM-vs-notes comparison from Phase I is confounded (noted in LEDGER 09:10 2026-12-09)
- SLB v1 learner code frozen at `bcfaed8` (before banking_l2 hidden rules read)
- AB held-out reserved: 79 HO-ID + 77 HO-APPS tasks; NEVER open test_dev or reserved tasks
- Skill execute: fourth independent review says do not release; effect contracts (R2.8b) needed first
- Never `git stash`/checkout while runs are live (03:19 incident)
