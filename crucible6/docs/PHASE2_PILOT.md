# Phase 2 development pilot: results (WS-EXP, R1)

**DEVELOPMENT DATA. Not confirmatory, not registered.** Protocol: `experiments/discovery/phase2/PROTOCOL.md`
(committed and pushed before any training run, 3f26aec7f; amendment A = CAM defect C6-CAM-1, amendment B = arms 5-6,
amendment C = CAM adapter 6.0; none changes a criterion). Experiment id `c6-phase2-dev-pilot-1`. Branches: `c6/exp-1`
(arms 1-4) and `c6/exp-wm` (= c6/exp-1 + feat 8e8905095 + c6/wm-1 72bead1bc + c6/cam-4 18c430878; arms 5-6, CAM 6.0,
this document). Compact results: `experiments/discovery/phase2/results/` (`summary.json`, `tables.md`, `scores/`,
`pools.json`); raw data under `/workspace/crucible6-runs/exp/phase2/`.

**Revision 2026-12-09 (after the independent review `docs/reviews/REV_PHASE2_PILOT.md`, c6/rev-1 cb9716e43:
"supported in substance, not as written").** Wording and records corrected per its required fixes (wm_dreamer
transfer claim removed; ppo_icm thermal = passive per the ablation; PPO memorisation stated as "consistent with" and
WS-DIAG's start-cell test cited; power and frozen-evaluation upper bounds added; single passes flagged; CAM FLOPs per
seed; sample-efficiency claim removed; CAM 5.0 labels incl. a registry annotation; deleted smoke runs recorded). No
number, criterion or run changed.

**Revision note (second revision, 2026-12-09; wording only, after `docs/reviews/REV_PHASE2_CAM60.md`, c6/rev-3
af7dc133c).** Required: R1 (section 5 "Reading" rewritten: no change to any declared outcome, but not evidence that
C6-CAM-1 was harmless), R2 (section 0: "on every declared criterion", plus cam60's +18.1-tick survival change), R3
(the 0.04 bound is nominal at 3 seeds; a seed-level interval allows 0.063 for thermal), R4 (thermal, ignition, mixing
and catalysis marked "not reward-driven under the declared intake signal" next to the per-type results in sections 0,
3, 4, 5 and 7). Nice-to-have applied: N1 (cam60-s2 on CPUs 44 and 45, two physical cores), N2 (evaluation 8-14 min),
N3 (cam60's prediction error equals the zero predictor's), N4 (cam's 7,015 gradient updates in section 2), N5 (dropped
transitions are not a random sample), N6 (149 registered outcomes; the integrated scorer's 4 cam D1 / D2 verdicts are
in the score files only), N7 (0.081), N8 (`verified.jsonl` does not exist). No other number changed.

**State at writing (2026-12-09 19:45Z): COMPLETE.** All 8 arms (random, frozen, recurrent PPO, CAM-baseline adapter
5.0 `cam`, wm_dreamer, its frozen control, ppo_icm, CAM-baseline adapter 6.0 `cam60`), 3 seeds each, frozen evaluation
at every checkpoint, D3 / D1 / D2 scoring at the declared budgets (arms 1-4 by the integrated verifier and, arms 1-4
and 5-6 and cam60, by feat's). Nothing is running.

## 0. Answers in brief

| question (RECOVERY_DIRECTIVE 6) | answer from this pilot (development data, 3 seeds per arm) |
|---|---|
| Does CAM learn at all? | **No measurable learning on held-out worlds** (adapter 5.0, 1e6 transitions, 3 seeds): held-out return 0.045 [0.011, 0.089] vs its initial weights +0.008 [-0.029, 0.045] (seeds +0.021, -0.013, +0.015); no type's caused rate above random by the margin at any checkpoint; D3 REJECTED for all five types at 1e5 and at 1e6; first-observation D1 / D2 REJECTED at 1e5 and 1e6. CAM's numbers carry defect C6-CAM-1 (adapter 5.0: partly off-policy updates after deaths). **The adapter 6.0 arm (C6-CAM-1 fixed; a separate arm, never pooled) gives the same answer on every declared criterion:** held-out return vs initial weights -0.006 [-0.054, 0.043] (seeds -0.018, -0.030, +0.031); every caused-minus-random upper bound <= 0.036 (nominal, 3 seeds; thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1)); no screen pass; D3 REJECTED for all five types at 1e5 and 1e6; D1 / D2 REJECTED (section 5). Not a criterion: its agents live 18.1 ticks longer than at initialisation (+18.1 [15.6, 20.5], every seed +15 to +21; adapter 5.0: +6.9 [-3.8, 13.5]); this pilot cannot show that the defect was harmless (section 5) |
| Does any learner deliberately reproduce mechanisms beyond chance? | **No.** 0 verified discoveries: all 149 registered verification outcomes (105 D3, 22 D1, 22 D2; 8 arms; 5 types; 1e5, 1e6, 1e7; D3 for arms 1-4 by both verifiers) are REJECTED (the integrated scorer's 4 cam D1 / D2 verdicts, all REJECTED, are in the score files only: 153 verdicts in all); the per-type screen (caused rate minus random, CI95 lower bound > 0.05) passes for no arm, type or checkpoint (thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1), so for them this says that no arm was pushed toward them, not that none could discover them). The verifier rejected the random and frozen controls on every type (known negatives). **Power:** "0 discoveries" excludes only large effects. At this design (W = 32 fresh worlds per type, S = 3 seeds, E = 4) the D3 verdict detects effects of roughly 0.15-0.20 or more above chance (WS-DX: MDE 0.15 at S = 5, DISCOVERY_PROTOCOL 8.7; WS-STAT P5: a 0.10 effect VERIFIED in only 5.8-8.2% of cases at S = 3). The main negative evidence is the frozen evaluation: at every arm's final checkpoint the CI95 upper bound of held-out caused minus random is <= 0.081 for every type, except ppo_icm thermal (0.24; its firings are passive per the verifier's ablation, section 4); table in section 7 |
| Do prediction models become more accurate? | **Marginally, and not usefully.** CAM's reward predictions on A-intake lab queries improve by +0.044 [-0.012, 0.098] in negative MSE at 1e6 (+0.052 [0.002, 0.112] at 3e5) but stay worse than the action-marginal predictor (-2.64 vs -1.94) and discriminate fuel from distractor at chance (0.505); cam60 (adapter 6.0) is the same: -2.641 at 1e6 (+0.039 [-0.012, 0.094] vs init), equal to the zero predictor's -2.64, discrimination 0.542 (+0.039 [-0.109, 0.193]); the intermediate gains (+0.073 [0.047, 0.097] at 1e4, +0.052 at 3e5) are single passes at S = 3 among about 6 looks per arm, not robust. wm_dreamer: +0.087 [0.043, 0.144] at 1e6, same picture; its in-context D1 AUC for intake reaches 0.74 (initial weights 0.50) but only equals the action-marginal (0.75). CAM's world-model loss is an optimisation signal, never evidence of prediction |
| Generalisation beyond familiar layouts? | **No transfer was shown; PPO's gain is consistent with memorisation.** Recurrent PPO at 1e7: return on its TRAINING layouts 0.438 [0.004, 1.181] (vs initial weights +0.433, CI lower bound 0.000; every seed positive: +0.67, +0.40, +0.23; mostly REACTs of carried fuel in ignition worlds), on held-out layouts 0.043; held-out minus familiar -0.395 [-1.141, 0.033]: the CI includes 0, so this pilot alone shows a pattern consistent with memorisation, not memorisation. The direct evidence is WS-DIAG's start-cell test (docs/DIAGNOSIS_PHASE2.md 4.3, c6/diag-1 b3612b6fa, on feat): PPO's training-pool return over random, +0.249 [+0.065, +0.473] at 1e7, drops to +0.005 [-0.033, +0.035] when the agents start from another cell of the same worlds. No arm's held-out minus novel-mechanism gap differs from 0. wm_dreamer carries no held-out-competence claim (amendment B: tuned on this family); its held-out and familiar numbers are in section 4 side by side |
| Transitions to measurable competence? | **Not reached within the budgets** (right-censored): 1e6 for every arm, 1e7 for PPO. wm_dreamer's held-out return vs its initial weights was +0.059 [0.004, 0.133] at 3e5 (all seeds positive) but +0.065 [-0.020, 0.201] at its final 1e6, which fails the declared criterion; the 3e5 pass is a single pass at S = 3 among about 6 looks, not robust (and amendment B rules out a held-out-competence claim for this arm) |
| Computation consumed | 101.0 CPU-h in training + in-process evaluation across 24 runs (51.0 million real transitions), plus at most about 136 CPU-h of D3 / D1 / D2 scoring (wall x CPUs, an upper estimate; section 6). CAM-baseline, adapter 5.0 (C6-CAM-1): 17 CPU-h, 4.7 h wall and 1.1e15 training FLOPs per 1e6 transitions per seed (3.4e15 for the 3 seeds; CPU and wall include its in-process evaluation, about 16% of its wall); recurrent PPO: 0.25 CPU-h and 1.3e13 training FLOPs per 1e6 |
| Does the discovery engine recognise genuine competence? | **Not testable here: no arm showed competence to recognise.** It rejected every known negative (random, frozen, untrained WS-WM model) and every chance-level learner; its sensitivity to a real learner remains NOT MEASURED in this pilot (WS-DX's calibration measures it with scripted weak positives). At this pilot's design it can only detect effects of roughly 0.15-0.20 or more above chance |
| Do results reach the Observatory? | **Yes.** 24 hash-chained crucible6.run_record v2 files under `/workspace/crucible6-runs/exp/phase2/runs/`, all read by `telemetry.loader` with no chain errors; the registry at `/workspace/crucible6-runs/exp/phase2/registry/` (section 8) |

## 1. Design (PROTOCOL.md)

* **Worlds.** Family A, `A-mixed` (one hidden law per world; type intake / thermal / ignition / mixing / catalysis
  drawn per world), WS-FAM's v1 profile (12 x 12, 2 agents, view 7, horizon 256). Training pool: 200 development
  worlds (train split). Frozen evaluation at every checkpoint on three disjoint sets: `heldout` (80 unseen test-same
  worlds, 16 per type, 4 episodes each; the primary set), `novel` (40 test-novel worlds whose mechanisms lie in the
  other structural region, 2 episodes each) and `familiar` (40 of the training worlds, 8 per type, 2 episodes each).
  D3 verification uses separate per-type val (fresh) and test-novel sets of 32 worlds each. Every requested and used
  seed is pairwise disjoint across all sets (checked at build and at every scoring).
* **One declared signal for every arm:** `intake` (credited chemistry of the agent's own successful REACT / 16). It
  rewards the intake type's primary manifestation and three secondary REACT manifestations (ignition: delta_e >= 4;
  mixing / catalysis: >= 0); the cell-firing primary manifestations of thermal, ignition, mixing and catalysis are
  never rewarded (thermal REACT is <= 0).
* **Same inputs, actions and actors** for every arm: the v5 observation (grid 7 x 7 x 17, vec 33), 22 action ids,
  32 world slots x 2 agents = 64 actors.
* **Metric** (evaluator side, `disc_metric.attributed_detector`): `caused` = the agent itself caused its world's
  primary manifestation at least once in the episode; `return` = declared intake return; `ep_len` = ticks alive;
  per type and overall; per world, then over worlds. Chance comparator: the random arm on the same worlds.
* **Statistics:** per (seed, world) cells, hierarchical bootstrap (worlds shared, seeds per arm), 2,000 resamples.
  Three seeds per arm: intervals are wide.

## 2. What ran (actual budgets)

| arm | seeds | budget reached (active transitions) | gradient updates (3-seed total) | imagined transitions (3-seed total) | status |
|---|---|---|---|---|---|
| random | 0, 1, 2 | 1,001,781 / 1,001,154 / 1,001,937 | 0 | 0 | complete |
| frozen (PPO-RNN init) | 0, 1, 2 | 1,001,245 / 1,001,117 / 1,002,002 | 0 | 0 | complete |
| ppo (recurrent PPO) | 0, 1, 2 | 10,003,279 / 10,002,636 / 10,003,656 | 121,872 | 0 | complete |
| cam (CAM-baseline, adapter 5.0) | 0, 1, 2 | 1,001,842 / 1,000,546 / 1,000,109 | 7,015 (2,289 / 2,342 / 2,384) | 0 | complete |
| wm_dreamer | 0, 1, 2 | 1,002,399 / 1,003,055 / 1,002,946 | 18,216 | 93,265,920 (separate counter) | complete |
| wm_dreamer_frozen | 0, 1, 2 | about 1.0e6 each | 0 | 0 | complete |
| ppo_icm | 0, 1, 2 | 1,000,645 / 1,002,302 / 1,001,100 | see summary.json | 0 | complete |
| cam60 (CAM-baseline, adapter 6.0) | 0, 1, 2 | 1,000,009 / 1,000,047 / 1,000,026 (of which 9.1-9.4% dropped from segments, counted) | 5,916 | 0 | complete |

Checkpoints at 0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6 (PPO also 3e6, 1e7); exact counts per checkpoint in the run
records and `results/summary.json`. On the fused path PPO's 1e3 and 3e3 targets share one checkpoint at about 4,096
transitions (after its first update). Evaluation transitions (about 0.9 million per run) are counted separately.

## 3. Arms 1-4: random, frozen, recurrent PPO, CAM-baseline (adapter 5.0)

Held-out (`heldout`, 80 unseen layouts) unless stated. Mean over 3 seeds [CI95, seeds x worlds]. "vs init": paired
difference to the same seeds' initial checkpoint. Random comparator = the random arm on the same worlds.

| arm @ budget | return | vs init | caused intake / thermal / ignition / mixing / catalysis | ep_len (vs init) | familiar return | novel return |
|---|---|---|---|---|---|---|
| random @1e6 | 0.024 [0.001, 0.062] | 0 | 0.010 / 0.117 / 0.070 / 0.000 / 0.003 | 132.4 | 0.032 | 0.069 |
| frozen @1e6 | 0.022 [0.003, 0.052] | 0 | 0.021 / 0.104 / 0.065 / 0.000 / 0.003 | 132.4 | 0.036 | 0.026 |
| ppo @1e6 | 0.015 [0.002, 0.032] | -0.009 [-0.045, 0.018] | 0.013 / 0.104 / 0.055 / 0.003 / 0.003 | 139.4 (+6.7 [1.9, 9.6]) | 0.060 | 0.014 |
| ppo @1e7 | 0.043 [0.012, 0.086] | +0.019 [-0.011, 0.053] | 0.031 / 0.120 / 0.065 / 0.000 / 0.005 | 140.7 (+8.0 [3.1, 11.5]) | **0.438 [0.004, 1.181]** | 0.077 |
| cam (5.0) @1e6 | 0.045 [0.011, 0.089] | +0.008 [-0.029, 0.045] | 0.047 / 0.091 / 0.070 / 0.000 / 0.013 | 139.6 (+6.9 [-3.8, 13.5]) | 0.073 | 0.100 |

In every "caused" column, only intake is rewarded; thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1).

* **Learns at all** (PROTOCOL 8: paired held-out return gain, CI95 lower bound > 0 and every seed > 0): random no,
  frozen no (identical by construction), **ppo no** (at 1e7: +0.019 [-0.011, 0.053]; seeds +0.043, +0.004, +0.009),
  **cam no** (+0.008 [-0.029, 0.045]; seeds +0.021, -0.013, +0.015). Reported, not the criterion: PPO lives about 8
  ticks longer (+8.0 [3.1, 11.5] at 1e7) and raises its return on familiar layouts (below). All these intervals are
  hierarchical bootstraps over only 3 seeds, which see about 2/3 of the between-seed variance (REV_PHASE2_PILOT 3):
  they are somewhat too narrow.
* **Reproduction beyond chance:** no arm's caused rate exceeds random's by the margin for any type at any checkpoint
  (the screen never passes; for thermal, ignition, mixing and catalysis, which are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1), this says that the arm was not pushed toward them). The D3 verifier REJECTED every claim: random and frozen at 1e6, ppo at 1e5, 1e6 and 1e7,
  cam at 1e5 and 1e6 (all five types), each failing reproducibility, generalisation and attribution
  (tables.md). Mixing and catalysis are almost never produced by any
  arm (caused <= 0.013), as WS-FAM's random null rates predicted (q about 0.004 per world-episode).
* **PPO's gain is on its training layouts only, consistent with memorisation.** On the familiar set (training
  worlds), PPO's return rose with budget (0.060 at 1e6, 0.15 at 3e6, 0.438 [0.004, 1.181] at 1e7; vs init every seed
  up: +0.67, +0.40, +0.23, CI lower bound 0.000), mostly in ignition worlds (familiar return 1.92 per agent-episode
  there at 1e7: REACT of carried fuel, the ignition type's credited secondary manifestation). The same policy earns
  0.091 in held-out ignition worlds and 0.043 overall: held-out minus familiar = -0.395 [-1.141, 0.033], every seed
  negative (-0.61, -0.36, -0.22) but the CI includes 0. Its caused rate (the primary, cell-firing manifestation) did
  not move. This pilot's numbers are consistent with memorisation; the direct test is WS-DIAG's (DIAGNOSIS_PHASE2.md
  4.3): the training-pool gain over random, +0.249 [+0.065, +0.473] at 1e7, vanishes (+0.005 [-0.033, +0.035]) when
  the agents start from another cell of the same worlds. The familiar gain is a single pass at S = 3 (CI lower bound
  exactly 0.000) and is not robust on its own.
* **Chance floor of the attribution metric.** A WAIT-only agent "causes" thermal / ignition firings in 9-13% of
  agent-episodes on the D3 sets (its own basal heat warms adjacent deposits; the rule credits the agent's own, front
  and 4-neighbour cells). The verifier's WAIT-only control absorbs it; per-type caused rates for those two types are
  not pure deliberate-action rates.
* **CAM's prediction capability** (first-observation A-intake reward queries; D1 = negative MSE, D2 = fuel vs
  distractor discrimination; zero predictor -2.64 / 0.50, action-marginal -1.94 / 0.50): -2.68 at init, -2.64 at 1e6
  (+0.044 [-0.012, 0.098]), discrimination 0.503 -> 0.505. The CI-excluding-0 gains at 1e4 (+0.073 [0.047, 0.097])
  and 3e5 (+0.052 [0.002, 0.112]) are single passes at S = 3 among about 6 looks: not robust. It never reaches the
  marginal predictor. D1 and D2 REJECTED at 1e5 and 1e6 (integrated scorer).
* **CAM adapter 5.0 caveat (C6-CAM-1).** Every `cam` number is from adapter 5.0, whose per-actor chunks go stale after
  agent deaths (replay mismatch 0.07-0.13 from about update 5 on; partly off-policy PPO updates). They are labelled
  "CAM-baseline, adapter 5.0 (C6-CAM-1: stale chunks after deaths)" and never pooled with adapter 6.0 (section 5).

## 4. Arms 5-6 (added after the pilot started; amendment B): wm_dreamer (+ its frozen control) and ppo_icm

Added after the pilot started (amendment B), development arms with no confirmatory weight. `wm_dreamer`'s
hyperparameters (PHASE2_HP) were selected by WS-WM on development intake worlds of this family, so its numbers carry
no held-out-competence claim; tuning differs across arms (PPO: L1 worlds; ppo_icm: the same PPO settings + ICM
defaults; CAM untuned by design). Imagined transitions are separate counters (wm_dreamer: 31.1 million per 1e6 real
transitions), never experience. These arms ran on feat's harness from c6/exp-wm with the same evaluator code, sets
and keys, and were scored by feat's verifiers (`feat-d694`).

| arm @1e6 | return | vs init | caused intake / thermal / ignition / mixing / catalysis | ep_len (vs init) | familiar return | novel return |
|---|---|---|---|---|---|---|
| wm_dreamer_frozen | 0.025 [0.004, 0.052] | 0 | 0.036 / 0.117 / 0.060 / 0.005 / 0.003 | 132.4 | 0.026 | 0.055 |
| wm_dreamer | 0.101 [0.011, 0.264] | +0.065 [-0.020, 0.201] | 0.039 / 0.086 / 0.062 / 0.000 / 0.008 | 138.0 (+5.4 [4.0, 6.9]) | 0.128 | 0.099 |
| ppo_icm | 0.003 [-0.001, 0.009] | -0.034 [-0.076, -0.001] | 0.005 / 0.214 / 0.039 / 0.003 / 0.000 | 146.4 (+13.5 [9.3, 16.8]) | 0.003 | -0.001 |

In the "caused" column, thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1).

* **wm_dreamer** (tuned on this family; amendment B: no held-out-competence claim). Numbers only, side by side, at
  1e6 (3 seeds): held-out return 0.101 [0.011, 0.264] (vs random +0.078 [-0.014, 0.238]; vs its initial weights
  +0.065 [-0.020, 0.201], seeds +0.063, +0.111, +0.020); familiar-layout return 0.128 [0.014, 0.297] (vs init +0.084
  [-0.032, 0.242]); novel-mechanism return 0.099 [-0.002, 0.261]; held-out minus familiar -0.027 [-0.221, 0.168];
  novel minus held-out -0.003 [-0.194, 0.181]. Held-out return per type: intake 0.335, ignition 0.233, others <= 0.
  None of the 1e6 gains is significant. It does not pass "learns at all" at its final checkpoint; at 3e5 the paired
  gain was +0.059 [0.004, 0.133] with all seeds positive, a single pass at S = 3 among about 6 looks, not robust. Its
  caused rates stay at chance (thermal, ignition, mixing and catalysis: not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1)); D3 REJECTED at 1e5 and 1e6 for all five types; first-observation D1 / D2 REJECTED;
  in-context D1 / D2 (WS-DX `predictive.py`) REJECTED for all five types at 1e5 and 1e6 (intake D1 AUC 0.74 vs initial
  weights 0.50 and action-marginal 0.75: a type-level regularity, not the hidden law). Reward-prediction negative MSE
  improved +0.087 [0.043, 0.144] at 1e6, still far from the marginal predictor (-2.55 vs -1.94).
* **ppo_icm.** Held-out return 0.003, below its initial weights (-0.034 [-0.076, -0.001]; every seed negative; a
  single pass at S = 3 with the CI upper bound at -0.001, not robust). It was not compared with ppo at the same budget
  (ppo@1e6 vs init -0.009 [-0.045, 0.018]), so nothing is attributed to curiosity. Held-out thermal caused rate
  0.214 vs random 0.117: +0.096 [-0.036, 0.242], about 2x the margin as a point estimate, not significant (seeds 0.22 /
  0.26 / 0.16). **These thermal firings are passive, not the agent's own heating:** on the D3 fresh thermal worlds its
  caused rate is 0.128 (chance 0.108) and stays at 0.117 under do(trigger actions := WAIT) (drop 0.010, CI95 lower
  bound 0.0; the verifier's `trigger_actions_to_wait` check FAILED, intervened excess upper bound 0.079 > 0.05), while
  knocking out the cause species removes them (0.0). They are consistent with passive body heat from agents that live
  13.5 ticks longer (+13.5 [9.3, 16.8]) near deposits, which DISC_D3 v1's proximity attribution (used here) credits to
  the agent; under DISC_D3 v2 (D6-102) such firings are credited to nobody. D3 REJECTED (reproducibility,
  intervention, generalisation, attribution).
* **wm_dreamer_frozen** behaves as a chance control (every claim REJECTED).

## 5. CAM-baseline on adapter 6.0 (`cam60`, amendment C) - a separate arm, never pooled with adapter 5.0

Adapter 6.0 (c6/cam-4 18c430878: epoch-aligned segments, C6-CAM-1 fixed), `impl="fast"`, torch threads 2,
MKL_DYNAMIC=FALSE, two CPUs per run (seeds 0 / 1 on 36+92 / 37+93, each one physical core + its hyperthread, from
08:20Z; seed 2 on CPUs 44 and 45, two physical cores, from 06:28Z), same pools, signal, targets, evaluator and scoring as `cam`. Label "CAM-baseline, adapter 6.0
(C6-CAM-1 fixed: epoch-aligned segments; c6/cam-4)" in every run_start, `annotations.json`, score row and registry
annotation. Never pooled with `cam` (adapter 5.0): the two are separate arms, and the comparison below is
side-by-side only. Both are untuned by design.

**Runs.** All three seeds completed 1e6 active transitions (1,000,009 / 1,000,047 / 1,000,026). Adapter 6.0 dropped
94,126 / 91,983 / 91,392 transitions (9.1-9.4% of those observed) from its segments; they are real experience and are
counted in the budget (its `observed_transitions` equals the harness's active count exactly). Active + inactive
slot-steps = 2 x environment ticks in all three runs. Learner updates 256 / 256 / 254 (gradient updates 1,950 / 1,990
/ 1,976), against 482 updates for a 5.0 run: 6.0 updates once per aligned epoch. The dropped transitions are not a random
thinning: they are the open partial chunks of actors put out of phase by deaths, so they cluster around deaths and
respawns; their effect on learning was not measured.

Held-out unless stated; mean over 3 seeds [CI95, seeds x worlds]; same bootstrap as section 3.

| arm @1e6 | return | vs init (per seed) | caused intake / thermal / ignition / mixing / catalysis | ep_len (vs init) | familiar return | novel return |
|---|---|---|---|---|---|---|
| cam60 (adapter 6.0) | 0.032 [0.000, 0.074] | -0.006 [-0.054, 0.043] (-0.018, -0.030, +0.031) | 0.021 / 0.089 / 0.049 / 0.003 / 0.000 | 150.7 (+18.1 [15.6, 20.5]) | 0.078 [-0.000, 0.191] | 0.061 [-0.006, 0.177] |
| cam (adapter 5.0), for reference | 0.045 [0.011, 0.089] | +0.008 [-0.029, 0.045] (+0.021, -0.013, +0.015) | 0.047 / 0.091 / 0.070 / 0.000 / 0.013 | 139.6 (+6.9 [-3.8, 13.5]) | 0.073 | 0.100 |

In the "caused" column, thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1).

* **Learns at all:** no (held-out return vs initial weights -0.006 [-0.054, 0.043], two seeds negative), at 1e5
  (-0.014 [-0.052, 0.021]), 3e5 (-0.002 [-0.028, 0.024]) and 1e6. Reported, not the criterion: its agents live
  18.1 ticks longer [15.6, 20.5] at 1e6 (S = 3; a single look at the final checkpoint, but every interval at 1e6 is a
  3-seed bootstrap and somewhat too narrow).
* **Reproduction beyond chance:** the screen passes for no type at any checkpoint. Frozen-evaluation upper bounds of
  held-out caused minus random at 1e6: intake +0.010 [-0.013, +0.036], thermal -0.029 [-0.083, +0.016], ignition
  -0.021 [-0.081, +0.023], mixing +0.003 [+0.000, +0.010], catalysis -0.003 [-0.013, +0.000]: every upper bound
  <= 0.036, so effects above about 0.04 are excluded nominally (3-seed bootstrap, somewhat too narrow; a seed-level t
  interval allows up to 0.063 for thermal). Thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1): for them a small
  bound says that CAM was not pushed toward these mechanisms, not that it could not discover them.
* **Generalisation:** held-out minus familiar -0.046 [-0.162, 0.032]; novel minus held-out +0.029 [-0.049, 0.144]; no
  difference established.
* **Prediction capability** (first-observation A-intake reward queries): negative MSE -2.641 at 1e6 (equal to the zero predictor's -2.64), +0.039
  [-0.012, 0.094] vs init; discrimination 0.542 (+0.039 [-0.109, 0.193]). The CI-excluding-0 gains at 1e4 (+0.046
  [0.021, 0.066]) and 1e5 (+0.038 [0.007, 0.073]) are single passes at S = 3, not robust; it never approaches the
  action-marginal predictor (-1.94).
* **Verifier (feat-d694; thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1)):** at 1e5, D3 REJECTED for all five types (reproducibility, generalisation, attribution) and
  first-observation D1 / D2 REJECTED. At 1e6, D3 REJECTED for all five types (reproducibility, generalisation, attribution; candidate caused rates 0.018 / 0.089 / 0.133 / 0.000 / 0.001 against random 0.030 / 0.108 / 0.129 / 0.001 / 0.003 on the fresh worlds) and D1 / D2 REJECTED. Power as in section 7: at S = 3, W = 32 the D3 verdict detects
  only effects of roughly 0.15-0.20 or more; the frozen upper bounds above are the stronger negative evidence.
* **Compute** (3 runs; CPU and wall include 2-thread in-process evaluation of 8-14 min per checkpoint): 36.8
  CPU-h, 18.7 h wall in all; per seed 1e6: 9.0-14.0 CPU-h, 4.6-7.0 h wall, 1.0e15 training FLOPs; steady 53-85
  transitions/s per run; peak RSS 6.2 GB.
* **Reading.** Adapter 6.0 did not change any declared outcome at 1e6: neither CAM arm passes learns-at-all, the
  screen or any D3 / D1 / D2 claim. This does not show that C6-CAM-1 was harmless:
  * the two arms' held-out return gains differ by -0.013 [-0.070, +0.041] (cam60 minus cam; 3-seed bootstrap), so this
    pilot cannot detect a moderate difference between the adapters;
  * cam60's agents live 11.2 ticks longer than cam's at 1e6 ([3.7, 21.9]; a single look at S = 3, not a criterion);
  * adapter 6.0 changes more than the defect: it learns from about 91% of observed transitions, with about half as
    many, larger updates, 16% fewer Adam steps (5,916 vs 7,015) and 2 torch threads instead of 8.

  This describes this design (untuned CAM-baseline, intake signal, 3 seeds, 1e6 transitions), not CAM at larger
  budgets.

## 6. Compute

From the run records (process CPU-s of training + in-process evaluation; wall; the learners' exact counters; FLOPs: XLA
cost analysis for JAX learners, the CAM adapter's calibrated dispatch counter):

| arm | runs | real transitions | CPU-h | wall-h (sum) | training FLOPs | inference FLOPs | parameters | peak RSS | steady transitions/s per run |
|---|---|---|---|---|---|---|---|---|---|
| random | 3 | 3.0e6 | 0.11 | 0.04 | 0 | 3.1e8 | 0 | 0.6 GB | 61-71 k |
| frozen | 3 | 3.0e6 | 0.33 | 0.15 | 0 | 3.1e12 | 266,951 | 0.8 GB | 14-15 k |
| ppo | 3 | 3.0e7 | 7.55 | 2.91 | 3.8e14 | 3.1e13 | 266,951 | 1.1 GB | 2.8-3.2 k |
| cam (5.0) | 3 | 3.0e6 | 51.2 | 14.3 | 3.4e15 | 5.8e14 | 25,521,102 | 6.1 GB | 67-75 |
| wm_dreamer | 3 | 3.0e6 | 3.18 | 1.24 | 2.2e14 | 3.8e12 | 804,347 | 2.0 GB | 770-800 |
| wm_dreamer_frozen | 3 | 3.0e6 | 0.51 | 0.24 | 0 | 3.9e12 | 804,347 | 1.1 GB | - |
| ppo_icm | 3 | 3.0e6 | 1.29 | 0.50 | 8.1e13 | 3.1e12 | 582,878 | 1.4 GB | 2.0-2.2 k |
| cam60 (6.0, 2 threads) | 3 | 3.0e6 | 36.8 | 18.7 | 3.1e15 | 5.8e14 | 25,521,102 | 6.2 GB | 53-85 |

* Per 1e6 real transitions and seed: CAM 17 CPU-h, 4.7 h wall, 1.1e15 training FLOPs; PPO 0.25 CPU-h, 0.10 h,
  1.3e13; wm_dreamer 1.06 CPU-h, 0.41 h, 7.2e13 (plus 31 million imagined transitions); ppo_icm 0.43 CPU-h. CAM (adapter 5.0,
  untuned, 1e6) costs about 68x PPO's CPU and about 90x its training FLOPs per real transition (CAM's CPU includes its
  in-process evaluation, about 16% of its wall). This is a cost statement only: no arm reached competence, so no
  arm's sample efficiency is defined.
* CAM's frozen evaluation (246k decisions per checkpoint on the object path) took 5.3-8.4 min per checkpoint, about 16%
  of its wall; the fused arms' 10-36 s.
* Scoring (not in the run records): integrated verifier on random, frozen, ppo (5 arm-budgets) about 1 h of compute on 3
  CPUs; feat's verifier on arms 5-6 and the re-scoring of arms 1-3 about 4.3 h on 4 CPUs (the in-context D1/D2 was the
  slowest part); CAM D3 on the object path 36-56 min per type (integrated: 3 CPUs; feat: 5-7 CPUs). In wall x CPUs (an
  upper estimate, not measured process time): integrated arms 1-3 about 2 CPU-h, integrated `cam` about 16, feat arms
  5-6 + re-score of arms 1-3 about 17, feat `cam` about 56, feat `cam60` about 45: at most about 136 CPU-h.

## 7. Does the discovery engine recognise competence?

* **Known negatives.** The random arm, the frozen PPO-RNN, wm_dreamer_frozen and every learner whose behaviour stayed at
  chance were REJECTED on every type, by both verifiers (integrated and feat-d694), mostly on reproducibility (the
  candidate never beats random, its frozen initial weights, WAIT-only and the contingency-shuffled replay of its own
  actions by the 0.05 margin). 0 verified records; no false positive among 149 registered verification outcomes (the integrated scorer's 4 cam D1 / D2 verdicts, REJECTED, are in the score files only).
* **Sensitivity of a real-learner verdict.** Not measured on a genuine learner here (none reproduced a mechanism).
  WS-DX's calibration VERIFIES scripted weak positives at caused rates 0.25-0.33 (DISCOVERY_PROTOCOL 8.6).
* **Power at this design** (W = 32 fresh worlds per type, S = 3 seeds, E = 4 episodes per world, also for CAM's
  ObjectArm): the D3 verdict reliably detects only effects of roughly 0.15-0.20 or more above the strongest chance
  control. WS-DX's minimum detectable effect is 0.15 at S = 5 (power 0.8; DISCOVERY_PROTOCOL 8.7); WS-STAT's P5
  (learner-like candidates with seed heterogeneity at S = 3) VERIFIES an effect of 0.10 in only 5.8-8.2% of cases.
  So "0 discoveries" excludes large effects only, and the D3 verdicts add little beyond the screen.
* **The main negative evidence is the frozen evaluation.** Held-out caused rate minus random's on the same worlds, per
  arm and type at the final checkpoint, mean [CI95] (16 worlds x 4 episodes x 3 seeds per cell). The upper bounds are
  <= 0.081 for every arm and type except ppo_icm thermal:

| arm @ final checkpoint | intake | thermal | ignition | mixing | catalysis | max upper bound |
|---|---|---|---|---|---|---|
| frozen @1e6 | +0.010 [-0.013, +0.036] | -0.013 [-0.057, +0.036] | -0.005 [-0.060, +0.034] | +0.000 [+0.000, +0.000] | +0.000 [-0.010, +0.010] | 0.036 |
| ppo @1e6 | +0.003 [-0.018, +0.021] | -0.013 [-0.055, +0.023] | -0.016 [-0.062, +0.029] | +0.003 [+0.000, +0.010] | +0.000 [-0.010, +0.008] | 0.029 |
| ppo @1e7 | +0.021 [-0.003, +0.049] | +0.003 [-0.055, +0.060] | -0.005 [-0.047, +0.034] | +0.000 [+0.000, +0.000] | +0.003 [-0.005, +0.016] | 0.060 |
| cam (adapter 5.0) @1e6 | +0.036 [+0.000, +0.081] | -0.026 [-0.073, +0.013] | +0.000 [-0.034, +0.031] | +0.000 [+0.000, +0.000] | +0.010 [+0.000, +0.039] | 0.081 |
| wm_dreamer_frozen @1e6 | +0.026 [+0.000, +0.062] | +0.000 [-0.047, +0.047] | -0.010 [-0.044, +0.018] | +0.005 [+0.000, +0.021] | +0.000 [-0.010, +0.010] | 0.062 |
| wm_dreamer @1e6 | +0.029 [-0.005, +0.076] | -0.031 [-0.070, +0.016] | -0.008 [-0.057, +0.039] | +0.000 [+0.000, +0.000] | +0.005 [+0.000, +0.021] | 0.076 |
| ppo_icm @1e6 | -0.005 [-0.023, +0.010] | +0.096 [-0.036, +0.242] | -0.031 [-0.120, +0.044] | +0.003 [+0.000, +0.013] | -0.003 [-0.016, +0.000] | 0.242 (thermal: passive, section 4) |
| cam60 (adapter 6.0) @1e6 | +0.010 [-0.013, +0.036] | -0.029 [-0.083, +0.016] | -0.021 [-0.081, +0.023] | +0.003 [+0.000, +0.010] | -0.003 [-0.013, +0.000] | 0.036 |

  Only intake is rewarded: thermal, ignition, mixing and catalysis are not reward-driven under the declared intake signal (objective-limited; D6-101 ruling 1). The bounds are nominal (3-seed
  bootstrap; for cam60 thermal a seed-level t interval allows 0.063).

  So "no learner learned to reproduce a mechanism" is supported for effects above about 0.08 (except ppo_icm
  thermal, whose firings are passive per the verifier's ablation; section 4). Effects of 0.05-0.08 are not excluded.
* **The behaviour that did change was outside the verifier's targets**: PPO's gain on its training layouts
  (consistent with memorisation; WS-DIAG's start-cell test, section 3) and ppo_icm's held-out thermal caused rate (a
  point estimate of +0.096, about 2x the margin, not significant, and passive per the ablation). Both are visible in
  the per-checkpoint frozen evaluation and the Observatory records, not as discoveries.
* **Multiplicity at S = 3.** About 6 checkpoint looks per arm and 8 arms; the few CI-excluding-0 results at
  intermediate checkpoints (wm_dreamer learns-at-all at 3e5, CAM's D1 gains at 1e4 and 3e5) and the borderline ones
  (ppo_icm's return fall, PPO's familiar gain with CI lower bound 0.000) are single passes and not robust.
* **Registry**: `/workspace/crucible6-runs/exp/phase2/registry/candidates.jsonl` holds one candidate and one
  verification outcome per targeted claim (pre-declared in PROTOCOL.md: arm x type x budget for D3; arm x level x
  budget (x type) for D1 / D2); `verified.jsonl` does not exist (no record was verified). Hash chains check. The registry is append-only and is
  never rewritten; the CAM adapter of every CAM record (the integrated scorer wrote them without a label) is given by
  the committed annotation `experiments/discovery/phase2/results/registry_cam_adapter_annotations.json` (record
  sha256 and line -> adapter label), regenerated by `summarize`.

## 8. Records and the Observatory

* Run records (crucible6.run_record v2, hash-chained, append-only): `/workspace/crucible6-runs/exp/phase2/runs/<run>/run_record.jsonl`,
  24 runs (`random|frozen|ppo|cam|wm_dreamer|wm_dreamer_frozen|ppo_icm|cam60-s<seed>`). run_start: experiment_id
  `c6-phase2-dev-pilot-1`, phase development, condition = arm, track A, discovery_protocol true, world_distribution,
  source commit, learner version (CAM: adapter label / version / impl / threads; also `annotations.json`); arms 5-6 and
  cam60 also carry feat's `identity` block and `evaluation_protocol`. Every checkpoint has an evaluation record (kind
  competence) whose metrics are NESTED: `metrics.sets.<heldout|novel|familiar>.{overall, by_mtype.<type>}`,
  `metrics.headline`, `metrics.capability_d1_d2`; `per_world` entries are `<set>|<world alias>` with the world's
  mechanism type. The Observatory's G09 reads only top-level numeric metrics, so it needs this mapping (WS-OBS).
* Discovery registry: `/workspace/crucible6-runs/exp/phase2/registry/{candidates,verified}.jsonl` (evaluator-private,
  0700); verified records, when there are any, carry `learner_id = <run id>` per seed. Verifier evidence:
  `/workspace/crucible6-runs/exp/phase2/scores/` (integrated) and `scores/feat-d694/` (feat).
* Checked: `telemetry.loader.load_tree(["/workspace/crucible6-runs/exp"])` reads every run with no chain error and the
  right family (architecture.family declared: random, frozen, ppo_rnn, cam, dreamer, curiosity).
* **Deleted smoke runs.** Before the protocol, four smoke runs and one smoke scoring test (8,127-43,417 transitions;
  under `/workspace/crucible6-runs/exp/smoke/phase2/`) validated the driver and sized the budgets. They carried the
  pilot's experiment id, so they were deleted (2026-12-08 about 22:10-22:25Z) to keep them out of the Observatory's
  tree. The sha256 of three of their run records and of the smoke registry were kept at 22:25:12Z and are now
  committed with paths, times and reason in `experiments/discovery/phase2/results/deleted_smoke_runs.json`. The killed
  CAM smoke run (`smoke/.../cam-s0`, 1,024 transitions, deleted about 22:10Z) and every smoke checkpoint, state file
  and log were deleted WITHOUT any hash record: no hash of them exists anywhere. No number here depends on them
  (REV_PHASE2_PILOT item 8). The Observatory's live snapshots of this experiment id taken 21:59-22:12Z show those smoke
  runs; they predate the protocol and are not pilot data (WS-OBS's store, not edited here).

## 9. Caveats, verified versus assumed

**Verified (by the code and the records).** Pools disjoint (seeds, requested and used); learners received only v5
observations and the intake signal (tests); frozen evaluation left every knowledge state byte-identical (checked per
set per checkpoint); accounting counts active transitions only, evaluation separately, imagined separately; every run
record's hash chain; checkpoint hashes; the numbers in this document are from `results/summary.json` and the score
files.

**Caveats and open issues.**
1. Development data, 3 seeds per arm: the intervals are wide; nothing here is confirmatory.
2. CAM adapter 5.0 (C6-CAM-1): the `cam` arm's updates are partly off-policy after deaths; its negative result may
   understate CAM. The adapter 6.0 arm (`cam60`, section 5) fixes it and gives the same negative result at 1e6 on every declared criterion (it does not show the defect harmless, section 5);
   the two are never pooled. cam60 ran with torch threads 2 (amendment C), `cam` with 8.
3. Hyperparameter disparity (amendment B): wm_dreamer's PHASE2_HP was chosen on development A-intake worlds of this
   family; PPO's on L1; CAM untuned by design. PPO's 1e7 budget is 10x the others'.
4. The intake signal rewards only one primary manifestation (intake); four of five types are non-reward-driven here,
   so "no reproduction" of those types says little about a learner's ability to discover them.
5. The D3 fresh sets are the val blocks 0-31 of each type, which WS-DX also used in its development and calibration
   (no learner ever saw them; the verifier was developed on them). Phase 2 should use another block (WS-DX suggests
   6000+) or sealed worlds next.
6. Two verifier versions: arms 1-4 by integ-d692's (whose Family A calibration had not run), arms 5-6 and the
   re-scoring of arms 1-3 by feat's (D6-94, calibrated: false positives 0/55). Both rejected every claim.
7. Driver code changed during the pilot only in scoring / summary / metadata paths (training and evaluation paths are
   those of 3f26aec7f on c6/exp-1 and 2c08cfec3 on c6/exp-wm); runs record their source commit.
8. MKL_DYNAMIC=FALSE: set for cam-s1, arms 5-6 and cam60; not for cam-s0 / cam-s2 (started before the instruction).
9. Survival is uninformative as "alive at tick 256" (no agent of any arm survives the horizon); `ep_len` is reported.
10. Power (section 7): at S = 3 and W = 32 the D3 verdict detects only effects of roughly 0.15-0.20 or more; the
    frozen-evaluation upper bounds (<= 0.081 except ppo_icm thermal) carry the negative result. 3-seed bootstraps
    see about 2/3 of the seed variance, and about 6 looks per arm were taken: single passes are not robust.
11. The heat-type "caused" metric (DISC_D3 v1 proximity attribution, used throughout this pilot) credits passive
    firings near a living agent; this decides ppo_icm's thermal reading (passive per the ablation). DISC_D3 v2
    (adopted D6-102) credits such firings to nobody; the kept checkpoints can be re-scored under it.
12. The learner-input spy test covers the object path (CAM) only; fused arms receive `env.observe` arrays inside the
    jitted rollout by construction (no fused-path spy test).
13. cam-s1's MKL_DYNAMIC=FALSE is documented in `logs/lane-L1.log`, not in its run_start (exp-1 code).

**Assumed, not verified here.** That WS-CAM's adapter 5.0 under c6/cam-4 is byte-identical to the pilot's adapter
(used only for feat-verifier scoring of `cam` checkpoints; tested by WS-CAM); the WS-WM and WS-DX components' own
validations; that the Observatory renders these records (WS-OBS).

**Reproduce the summary** (from `/workspace/agentrs-wt-c6-exp-wm/crucible6`): `CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
PYTHONPATH=src MKL_DYNAMIC=FALSE taskset -c <lane> /workspace/venvs/crucible/bin/python
experiments/discovery/phase2/phase2_pilot.py summarize` (reads the run records, score files and registry under
`/workspace/crucible6-runs/exp/phase2/`; writes `results/summary.json`, `summary_full.json.gz`, `tables.md` and
`registry_cam_adapter_annotations.json`).
