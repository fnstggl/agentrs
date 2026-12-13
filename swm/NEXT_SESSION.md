# NEXT_SESSION.md — SWM Phase III continuation

Written 2026-12-11 by the Phase III coordinator after recovering state.
Successor to the 00:32 UTC 12-11 session that launched Phase III.

> **Container status 2026-12-13 00:50 UTC (container coordinator session).** The container died ~00:40 UTC 12-11;
> nothing ran there until 12-13 00:44. Now running in the container: NEO main test phase (launched 00:46:50, 12 shards,
> caps $2.30 + $2.90 + $5.80, expected ≈ $6.7) and the practice build `swm_flash_1x_practice` (resumed at task 3,
> cap $8, ~18 h). Merged DeepSeek ledger: **$70.39 of $87.35 (≈ $17 left)**, so these two runs use most of what
> remains. Please do not start new DeepSeek runs from another machine without re-reconciling the ledger first
> (each machine's `llm.py` cap only sees its own ledger copy). G-R2 and H2-measure wait for budget.

## 0. Orientation

Branch: `claude/laughing-fermat-i2q85b`  
Repo: `/home/user/agentrs` (Linux container)  
SWM track: `swm/`  
Venv: `/home/user/swm_ext/venvs/automationbench/bin/python` with `PYTHONPATH=swm/src`  
Latest commit on this branch: `a1e1174a8` — "Phase III: running logs, ledger, team progress files"

## 1. Budget

| resource | cap | ledger at session start | remaining |
|---|---|---|---|
| DeepSeek | $87.35 | $44.45 (at 00:28 12-11) | ≈$42.90 |
| OpenRouter | $6.00 | $5.90 | $0.10 |
| Vast.ai | $8.00 | $0 | $8.00 |

**Rule**: every new paid run needs coordinator approval. Estimate + hard cap + scientific question first.  
Off-peak only (never 01:00–04:00 UTC or 06:00–10:00 UTC weekday).

## 2. What ran and completed

### NEO main builds (Phase II, completed 2026-12-10)
- `swm_pro_1x`: 100 learning tasks (DS Pro builder), complete 100/100, ended ~12:20 UTC 12-10, $7.49 (of $25 cap)
- `swm_flash_1x`: 100 learning tasks (DS Flash builder), complete 100/100, ended ~10:52 UTC 12-10
- Builds at: `/home/user/swm_ext/p2_snapshots/neo_a1/r2_806963498841/` (snapshot used for test)
- Learned knowledge at: `results/p2_dev/neo_ab/builds/swm_pro_1x/system/knowledge` and `swm_flash_1x/system/knowledge`

### Practice pilot rerun 20261210r (Phase II, completed 2026-12-10)
- 10/10 tasks, 26 natural pool episodes, 1 L2 skill (`s-mark-gmail-message-read-v2`), 6 admitted, 143 candidates, 30 retired
- Decision: **GO** for full practice build (see `results/p2_dev/neo_ab_practice_pilot2/go_no_go.md`)
- Snapshot for practice build: `neo_a3/r2_5c9586a49701`

### Round 2 acceptance (Phase II, completed 2026-12-10/11)
| Criterion | Result | Detail |
|---|---|---|
| A (knowledge quality) | **FAIL** | missing "mechanism" kind; skill kind blocked |
| B (prediction accuracy) | **FAIL** | prequential accuracy 95.75% but criterion not fully met |
| E (skill retrieval & use) | **PASS** | ON−OFF cluster CI95 [−0.097, +0.038], lower bound > −0.10 |
| G (consolidation) | **INCOMPLETE** | interrupted at 53/105, $0.44 of $1.45 cap; needs full restart |
| H2 (recall probe) | learn+label done; **measure PENDING** | gold sha256 `fe5a64ed…df4` committed; run H2-measure at 04:00:30 |
| I (restart robustness) | **PASS** (live, 04:33 12-10) | $0.1011, 2/39 write refusals |

### A task ablation (pre-registered, confirmed)
- Same-model learned − fresh: score +0.1748 CI95 [+0.081, +0.274]; success +0.152 [+0.038, +0.286]
- 35 dev tasks × 3 reps, 20-turn protocol, $1.30

## 3. Experiments pending in the container

### NEO test phase (priority: HIGH, ~$10–14 of the $25 cap)
Pre-registered commands in `results/p2_dev/neo_ab/logs/main_test_cmd.sh`:
```
bash main_test_cmd.sh base   <shard>   # baseline (81 tasks × 2 reps, $2.30)
bash main_test_cmd.sh prim   <shard>   # swm_pro_1x:all × 2 reps ($2.90)
bash main_test_cmd.sh other  <shard>   # 4 variants × 1 rep ($5.80)
```
- Snapshot: `neo_a1/r2_806963498841`, SHA `c4f916b3…`
- Off-peak, window_runner controls. NEVER open test_dev tasks' content or reserved tasks.

### NEO practice full build (priority: HIGH, cap $8.00)
Command in `results/p2_dev/neo_ab/logs/practice_full_cmd.sh`:
```
bash practice_full_cmd.sh
```
- Snapshot: `neo_a3/r2_5c9586a49701`, SHA `c4f916b3…`, practice PREREG hash `3a64b90d…`
- This is `swm_flash_1x_practice` build (100 learning tasks + practice episodes per task)
- window_runner.py manages off-peak scheduling and resume

### G-R2 restart (priority: MEDIUM, cap $1.45 on run id GR2_20261210)
- Full restart (interrupted partial deleted → `round2/G_interrupted_20261210/`)
- Off-peak, --date 20261210. NEVER relaunch after this attempt (report incomplete if it fails again).

### H2-measure (priority: MEDIUM, cap $2.51)
- After G-R2 completes or is marked done, run H2-measure: --date 20261210, off-peak
- Gold sha256 `fe5a64ed03d825f5f422b3bf5b3cbd0b17697b3b7434eed3f19947a17ade4df4` committed at `results/p2_dev/acceptance/round2/H2/ab_live/gold.json`

## 4. Phase III engineering work (all $0, macOS-compatible)

Teams were spawned at 00:32 12-11. Progress so far minimal. Continue:

### Team A: Knowledge acquisition (priority: CRITICAL)
Core findings from `archaeology/P2_diagnosis_live_AE.md`:
- 20/37 failures: knowledge never learned
- Root causes: (1) budget exhaustion (B-class: 22/58); (2) single-episode support 93%; (3) 55% entries contain record IDs; (4) poor credit assignment from scalar scores; (5) semantic duplicates undetected
- Implement 6 recommendations from §5 of the diagnosis:
  1. Budget as first-class observation + L1 trigger on burn-without-progress
  2. Abstraction/dedup gate at L2 write time (reject IDs, require applicability conditions, semantic dedup)
  3. Evidence discipline (promote on ≥2 distinct episodes, scope single-episode observations)
  4. Credit assignment from scalar feedback (procedure only from score-1.0 or contrastive episodes)
  5. L1 gate (no fire on shape/count surprises of successful reads; no prescriptive writes without outcome)
  6. Briefing as checklist with usage measured
- Progress: `archaeology/raw/P3_A/PROGRESS.md` — M1 (audit), M2 (variants), M3 (mechanism nudge) DONE
- Key new fix (2026-12-10 session 2): `build_material` now shows (a) unpointed hypothesis IDs and
  (b) mechanism entries whose hypothesis was surprised — directly addresses criterion A "mechanism kind absent"
  and criterion F "supersession never triggered". Tests added, 220 tests pass.
- Path: `src/swm2/learner/` (variants), `experiments/p3/acquisition/`

### Team B: Knowledge-to-action utilization (priority: HIGH)
Core finding: 16/37 failures: knowledge retrieved but not used. Architecture weakness.
- Traces extracted to `archaeology/raw/P3_B/out/taskabl/traces/{fresh,learned}/` (2+2 reps × 35 tasks)
- Implement utilization tracking: `src/swm2/runtime/utilization/`
- Five mechanisms (all additive flags): (a) action-conditioned retrieval; (b) precondition checking; (c) predictive action evaluation; (d) workflow progress tracking; (e) checklist briefing
- Progress: `archaeology/raw/P3_B/PROGRESS.md` — M1-M4 DONE; M5+ needs live run
- Path: `src/swm2/runtime/utilization/`, `experiments/p3/utilization/`
- NOTE: add `archaeology/raw/P3_B/out/` to `swm/.gitignore`

### Team C: Executable skills (priority: HIGH)
- Practice pilot showed 1 L2 skill in 10 tasks — promising, needs 100-task build
- Skill CHANGES.md documents full admission ladder
- Path: `src/swm2/skills/`, practice loop `src/swm2/skills/sw_port/practice.py`
- Primary goal: reach ≥3 L2 admitted skills from the 100-task practice build
- After practice build completes: measure skill ON vs OFF on `test_dev`
- Progress: unknown (check archaeology/raw/P3_C/ if exists)

### Team D: Predictive world model (priority: MEDIUM)
- Round 2 B criterion FAIL: predictions not meeting threshold
- Prequential scoring: predict before observing, persist prediction, score mechanically
- Path: `src/swm2/wm/`
- Progress: `archaeology/raw/P3_D/PROGRESS.md` — only M0

### Team G: Learning curve (priority: HIGH, container-dependent)
- Requires NEO test results to exist first
- Design: at each of 0, 10, 25, 50, 100 learning-task checkpoints, freeze snapshot and evaluate
- NEO builds have 100-task snapshots; need to run more intermediate evaluations
- Pre-register before any paid call

## 5. Research priorities (Phase III order)

1. **Knowledge acquisition** — implement learner variants from diagnosis recommendations (Team A, $0)
2. **Knowledge-to-action** — utilization tracking and mechanisms (Team B, $0 code)  
3. **NEO test phase** — complete the pre-registered evaluation (needs container, ~$12)
4. **Practice build** — complete `swm_flash_1x_practice` 100-task build (needs container, $8)
5. **Skill ON/OFF evaluation** — after practice build (Team C + G)
6. **G-R2 + H2-measure** — complete round 2 acceptance (needs container)
7. **Predictive WM** — implement prequential scoring (Team D, $0)
8. **Learning curve** — once NEO test results available (Team G, $0 analysis)

## 6. Key accepted scientific evidence (do not re-derive)

| Finding | Source | Verdict |
|---|---|---|
| Same-model learning: +0.175 score, +0.152 success, CI bounds > 0 | A task ablation (pre-registered) | **CONFIRMED** |
| banking_l1 (dev): SWM − notes +10.7 pp | slb_b1eq | Development result only |
| banking_l2 (held-out): SWM − notes −3.4 pp, CI spans 0 | slb_b2eq | No difference |
| banking_l2: SWM ≫ Blind | slb_b2eq | CONFIRMED |
| Skill L2: 0 from resynth, 1 from practice pilot | resynth + pilot 20261210r | Below goal of ≥3 |
| Failure causes: 20 never learned, 16 retrieved-not-used | P2_diagnosis_live_AE | Strong diagnosis |
| E mechanism: ON−OFF −0.071, CI spans 0 | round 2 E | No difference (expected) |

## 7. Held-out data (never open in Phase III)

- SLB: banking_l3, retail_l2, retail_l3, pitch_*
- AB: `AB_HO_ID` (79 tasks), `AB_HO_APPS` (77 tasks)
- AppWorld: test_normal / test_challenge
- ARC-AGI-3: 15 reserved games
- Never print AB task files; use `swm2.envs.ab.dev_task_names()` for the 444 dev universe

## 8. Quick reference — commands

```bash
# Activate venv (container only)
source /home/user/swm_ext/venvs/automationbench/bin/activate
export PYTHONPATH=/home/user/agentrs/swm/src

# Tests
cd /home/user/agentrs/swm
python -m pytest tests/swm2/ -x -q

# Cost check
python -m swm.cost_report results/cost_ledger.jsonl

# NEO test phase (after both builds complete; off-peak only)
bash results/p2_dev/neo_ab/logs/main_test_cmd.sh prim  0  # primary variant

# Practice full build (off-peak, window_runner manages resume)
bash results/p2_dev/neo_ab/logs/practice_full_cmd.sh
```

## 9. Files to read on startup

1. This file
2. `LEDGER.md` last 30 entries (append-only; truth)
3. `swm/archaeology/raw/P3_*/PROGRESS.md` (team state)
4. `results/p2_dev/neo_ab/logs/window_runner.log` (experiment status)
5. `results/p2_dev/acceptance/round2/logs/` (round 2 completion status)

## 10. What to do first

1. Check `ps aux | grep python` for live experiments (window_runner, neo launcher)
2. Check `results/p2_dev/neo_ab/logs/window_runner.log` and `launch.log`
3. If NEO test is complete: analyze results and update EXPERIMENTS.md
4. If not: start window_runner for off-peak scheduling
5. Continue Phase III engineering (Team A and B code, $0)

---
*This file replaces STATUS.md/TODO.md as the authoritative resume point.*
