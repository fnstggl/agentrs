# Gate 7 development pilot: learners in the functional-invention worlds, Families D-F (WS-G7, R1)

**DEVELOPMENT DATA, DESCRIPTIVE. Not confirmatory, not registered, not verified.**
* There is no D-F verifier. Nothing below is a discovery, a verified invention or a verified competence.
* "Above the controls" always means an unverified frozen-evaluation rate.
* **Objective-limited (OL).** Under the declared `intake` signal, no D-F primary outcome is reward-driven (PROTOCOL
  section 6; D6-101 ruling 1 analogue). Every primary-outcome result of the reward-only arms (ppo, wm_dreamer) and of
  the controls is OBJECTIVE-LIMITED: a failure there is never "cannot invent". Only `ppo_icm` has a declared
  intrinsic drive. Every primary table below carries the OL mark.

**Where things are.**

| item | location |
|---|---|
| Protocol | `experiments/discovery/gate7/PROTOCOL.md` |
| Driver | `gate7_pilot.py` |
| Queue | `launch_queue.sh`, `jobs.txt` |
| Death-drop probe | `probe_passive.py` |
| Table helper | `report_tables.py` |
| Tests | `tests/test_gate7_pilot.py` (17 passed) |
| Compact results | `experiments/discovery/gate7/results/`: `summary.json.gz` (full summary), `tables.md`, `power.json`, `pools.json`, `probe-passive-*.json` |
| Raw data | `/workspace/crucible6-runs/g7/` (not in git) |

* Experiment id: `c6-gate7-dev-pilot-1`.
* Branch: `c6/g7-1`, cut from origin/feat c1684d4ab.

**Order.**
1. PROTOCOL.md: 6bd739292 (12:23:23Z), pushed 12:23:35Z.
2. Amendment A: b04e93973 (13:10Z).
3. First pilot run: 13:21:54Z. Last run_end: 20:46:18Z.

## 0. Answers in brief

| question | answer (3 seeds; held-out worlds; 95% CI over seeds x worlds) |
|---|---|
| Does any learner produce a D-F primary outcome (artifact function, composite, deepest opened law) more often than the controls? | **No, in any of the 8 types (OL for ppo and wm_dreamer).** The screen (CI95 lower bound of the excess over random > 0.05) passes for no arm, type or checkpoint. At each arm's final checkpoint the CI95 UPPER bound of the excess over random is at most 0.039 (D-vessel, wm_dreamer) and at most 0.026 in every other type. For ppo_icm, the one drive arm, it is at most 0.023. Primary rates where non-zero (0.003-0.023) sit at random's level |
| Does any learner learn at all (declared return vs its own initial weights)? | **wm_dreamer passes in 2 of 8 types at its final checkpoint (3e5).** D-hearth: +0.351 [0.016, 0.802], seeds +0.003 / +0.565 / +0.484; one seed is essentially 0. E-heatmix: +0.011 [0.003, 0.024], a tiny reduction of negative REACT credit. It is the one arm tuned on this signal (Family A intake), so it carries no held-out claim. ppo and ppo_icm pass in no type at the final checkpoint. ppo passes only at 1e5 in D-hearth and F-hearth: **single passes at S = 3 among 7 looks** |
| Is the learning transferable? | **Not for ppo: layout memorisation.** ppo raised its FAMILIAR-layout return to 1.1-4.4 per agent-episode in 5 types (D-hearth 2.72, E-ignheat 4.41, F-hearth 3.88, D-vessel 1.73, F-vessel 1.14) while held-out stayed at 0.09-0.26. Moving only the start cells of the SAME familiar worlds removes most of the gain (paired, CI excluding 0 in D-hearth, D-vessel, E-ignheat, F-hearth; e.g. E-ignheat -4.03 [-7.42, -1.32]). ppo_icm shows the same pattern in D-hearth (familiar 2.08, held-out 0.12). wm_dreamer's D-hearth gain is spread over familiar 1.15, start-moved 0.61, held-out 0.51 and novel 0.30 |
| Which opportunity-graph nodes do learners reach? | **The same as chance.** F-hearth's opened law (the hearth's process): 0 for every arm. F-vessel's opened law (vessel): 0.010-0.018 for every arm, random 0.013. Deepest laws: F-chain3 0.003 (wm_dreamer only), F-vessel 0.003 (frozen only). E components fire as often as under random (E-heatmix thermal component 0.11-0.17, largely passive: WAIT-only 0.06, sitter 0.47); composites at most 0.010 |
| Does the drive arm (ppo_icm) differ? | **No on every primary outcome; it lives longer.** ep_len is +8 to +14 ticks over its initial weights in 7 of 8 types (F-vessel: +1.7); its return falls (not significantly) in 4. It produces no more component or composite firings than random (D-hearth bed ignition 0.086 vs random 0.172). Its ablated primary in the pilot evaluation is 0 in every type. The larger probe sample finds 0.0010 in E-heatmix and F-chain3, at or below the death-drop floor (section 6) |
| Candidate world defect | **C6-FAM-1 (section 6): an agent can deliver a reactant by dying while carrying it.** With construction blocked, random play still reaches the primary outcome in E-heatmix (0.0088) and F-chain3 (0.0016). 31 of 32 firings are in a cell where a dying agent dropped a reactant, and blocking GRASP removes them (0/3,072 each). D4 admission does not see it |
| Power | The screen's MDE (power 0.8) is 0.125-0.25, depending on heterogeneity (PROTOCOL 8.1). A null screen excludes only large effects. The frozen-evaluation upper bounds above (<= 0.039) are the direct negative evidence |
| Compute | **24.78 CPU-h** for the 128 pilot runs (training plus in-process evaluation). Setup and probes: 4.32 CPU-h, of which the D6-107 learner probe is 1.16. Smokes and tests: about 2.5 CPU-h (estimated). Total about 31.6 CPU-h, about 1.6 over the approximately 30 approved (section 9) |

## 1. Design and what ran (PROTOCOL.md; deviations in section 10)

**Types.** Eight, each trained and evaluated separately (profiles differ in observation and action layout):
* D-hearth (v1), D-vessel (v2);
* E-catmix, E-heatmix, E-ignheat (v1);
* F-chain3 (v1r3), F-hearth (v1k10r4), F-vessel (v2k10r3).

F-hearth and F-vessel use the post-bypass-fix profiles. Their embodied bypass is closed in every pilot world (checked
per record).

**Pools.** Per type: train 40, held-out 32 (4 episodes each), novel 16 (2), familiar 16 (the first 16 train worlds,
2), start-moved 16 (the familiar worlds with the agents' start cells moved, 2), and held-out under the WAIT ablation
(4).
* Seeds: development block 7000+.
* Disjointness: pairwise disjoint within the pilot, and from about 2.0 million seeds of other workstreams' blocks
  (WS-DX E2's blocks included; section 10).
* Admission: every world passes D4 (no primary firing under WAIT-only or a sitter). Generator source hash 5833fbb4,
  unchanged.

**Arms and budgets** (signal `intake` for all; 32 world slots x 2 agents):

| arm | budget | seeds | status |
|---|---|---|---|
| random, frozen | 1e6 | 3 | completed |
| ppo, ppo_icm | 1e6 | 3 | completed |
| wm_dreamer | 3e5 | 3 | completed (lead ruling; the extension to 1e6 was not approved and not run) |
| WAIT-only | 1e6 | 1 (deterministic) | completed |
| sitter | - | evaluator-side, held-out | completed |
| CAM-baseline | - | - | NOT MEASURED |

* All 128 runs completed, each in one segment.
* Frozen evaluation ran at 0, about 4,096 (serving 1e3 and 3e3), 1e4, 3e4, 1e5, 3e5 and 1e6: 7 evaluations per run,
  6 for wm_dreamer.

## 2. Primary outcome, per type (OL for every arm except ppo_icm)

Held-out primary rate per world-episode at each arm's final checkpoint (1e6; wm_dreamer 3e5). In parentheses: the CI95
UPPER bound of (arm minus random) on the same worlds, the frozen-evaluation upper bound. Sitter = mean over its reached
cases (evaluator-side, held-out).

| type (OL: every arm but ppo_icm) | random (OL) | frozen (OL) | wait (OL) | ppo @1e6 (OL) | ppo_icm @1e6 (drive arm) | wm_dreamer @3e5 (OL) | sitter (OL) |
|---|---|---|---|---|---|---|---|
| D-hearth | 0.000 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 |
| D-vessel | 0.021 | 0.016 (0.016) | 0.000 (0.000) | 0.021 (0.034) | 0.018 (0.023) | 0.023 (0.039) | 0.000 |
| E-catmix | 0.000 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 |
| E-heatmix | 0.000 | 0.005 (0.018) | 0.000 (0.000) | 0.010 (0.026) | 0.005 (0.021) | 0.003 (0.016) | 0.000 |
| E-ignheat | 0.000 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 |
| F-chain3 | 0.000 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.003 (0.016) | 0.000 |
| F-hearth | 0.000 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 |
| F-vessel | 0.000 | 0.003 (0.013) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 |

* **Screen: no pass** for any arm, type or checkpoint (`results/tables.md`; `summary.json.gz` `screen`).
* **What the nulls exclude.** At this design the screen detects excesses of about 0.125 (homogeneous effects) to 0.25
  (heterogeneous effects, D-vessel's base rate) with power 0.8 (PROTOCOL 8.1). The upper bounds above are the direct
  statement: on held-out worlds, no arm exceeds random's primary rate by more than about 0.04 in any type.
  * With 3 seeds the bootstrap sees about 2/3 of the seed variance (REV_PHASE2_PILOT 3), so these bounds are somewhat
    optimistic.
* **Where primary firings occur at all:**
  * D-vessel: every arm at random's level, 0.016-0.023. Random builds vessels by chance; WS-FAM measured 0.023.
  * E-heatmix: 0.003-0.010, including frozen. Under the ablation, random reaches 0.013 (section 6).
  * F-chain3: wm_dreamer 0.003.
  * F-vessel: frozen 0.003.
  * Every other type: 0 for every arm.

  None of these differs from random (every CI of arm minus random includes 0).
* Per checkpoint, the curves stay at the same levels (`summary.json.gz` `curve`). No arm shows a rising primary rate.

## 3. Learning: declared return, learns-at-all, generalisation

### 3.1 Held-out return and learns-at-all (PROTOCOL 8 item 3; final checkpoint)

Held-out return per agent-episode; paired difference to the same seeds' initial checkpoint [CI95] (per seed). **PASS**
= CI95 lower bound > 0 and every seed > 0.

| type | random | ppo: return; minus own init [CI] (seeds) | ppo_icm: return; minus own init [CI] (seeds) | wm_dreamer: return; minus own init [CI] (seeds) |
|---|---|---|---|---|
| D-hearth | 0.173 | 0.259; 0.125 [-0.044, 0.392] (0.144, 0.244, -0.014) | 0.115; -0.045 [-0.198, 0.123] (0.096, -0.123, -0.108) | 0.508; 0.351 [0.016, 0.802] (0.003, 0.565, 0.484) **PASS** |
| D-vessel | 0.041 | 0.090; 0.045 [-0.061, 0.165] (0.129, -0.032, 0.037) | 0.054; 0.024 [-0.031, 0.109] (-0.024, 0.057, 0.040) | 0.077; 0.053 [-0.002, 0.152] (0.009, 0.096, 0.053) |
| E-catmix | 0.000 | 0.000; -0.004 [-0.024, 0.000] (-0.012, 0.000, 0.000) | 0.000; 0.000 [0.000, 0.000] (0.000, 0.000, 0.000) | 0.000; 0.000 [0.000, 0.000] (0.000, 0.000, 0.000) |
| E-heatmix | -0.005 | -0.009; 0.002 [-0.007, 0.011] (-2.4e-04, 0.005, 7.3e-04) | -0.005; 0.002 [-0.015, 0.018] (0.006, 0.002, -2.4e-04) | -9.0e-04; 0.011 [0.003, 0.024] (0.011, 0.007, 0.016) **PASS** |
| E-ignheat | 0.153 | 0.224; 0.076 [-0.057, 0.232] (0.056, 0.091, 0.082) | 0.100; -0.025 [-0.147, 0.125] (-0.074, -0.035, 0.035) | 0.358; 0.213 [-0.020, 0.495] (0.031, 0.272, 0.335) |
| F-chain3 | 0.016 | -0.005; -0.001 [-0.010, 0.005] (-0.003, 0.002, -0.002) | -0.001; 0.003 [0.000, 0.012] (0.004, 0.000, 0.006) | -0.005; 0.001 [-0.003, 0.008] (0.000, 0.003, 0.000) |
| F-hearth | 0.153 | 0.220; 0.096 [-0.019, 0.245] (0.040, 0.125, 0.122) | 0.075; -0.067 [-0.182, 0.049] (-0.096, 0.031, -0.137) | 0.317; 0.195 [-0.035, 0.518] (0.035, 0.174, 0.377) |
| F-vessel | 0.058 | 0.140; 0.044 [-0.054, 0.163] (0.040, 0.018, 0.073) | 0.038; -0.045 [-0.102, 0.013] (-0.069, -0.063, -0.005) | 0.250; 0.175 [-0.045, 0.777] (0.553, -0.009, -0.020) |

**Every checkpoint.** Learns-at-all passes (return vs own initial weights, held-out):

| type / arm | passes at | final | label |
|---|---|---|---|
| D-hearth / ppo | 1e5 only | 1e6 | **single pass at S = 3 among 7 looks** (1e6: +0.125 [-0.044, 0.392]) |
| F-hearth / ppo | 1e5 only | 1e6 | **single pass at S = 3 among 7 looks** (1e6: +0.096 [-0.019, 0.245]) |
| D-hearth / wm_dreamer | 3e5 (final) | 3e5 | passes at the final checkpoint only, 1 of 6 looks; seeds +0.003 / +0.565 / +0.484; -0.019 at 1e5 |
| E-heatmix / wm_dreamer | 1e5 and 3e5 | 3e5 | consistent; +0.011 at 3e5 |

* ppo_icm passes nowhere.
* **wm_dreamer's passes carry the tuning caveat.** Its PHASE2_HP was selected on development Family A intake worlds,
  the same signal. Its D-hearth gain comes from rewarded REACT routes:
  * REACT of carried bed fuel (law0 by REACT): 0.096 vs random 0.049;
  * REACT of carried X (law1 by REACT): 0.112 vs 0.068.

  It does not come from building a hearth (law1 cell firings 0).
* In Phase 2, wm_dreamer passed at 3e5 and failed at 1e6. Here 1e6 was not run.

### 3.2 Familiar / start-moved / held-out / novel side by side (D-F's version of D6-101 ruling 3)

| type | arm @ final | return: familiar / start-moved / held-out / novel | held-out minus familiar | start-moved minus familiar (paired) | novel minus held-out | primary (OL except ppo_icm): familiar / held-out / novel |
|---|---|---|---|---|---|---|
| D-hearth | random @1,000,000 | 0.289 / 0.120 / 0.173 / 0.211 | -0.117 [-0.438, 0.130] | -0.169 [-0.559, 0.146] | 0.038 [-0.185, 0.363] | 0.000 / 0.000 / 0.000 |
| D-hearth | frozen @1,000,000 | 0.147 / 0.254 / 0.168 / 0.160 | 0.020 [-0.179, 0.190] | 0.106 [-0.175, 0.406] | -0.007 [-0.230, 0.266] | 0.000 / 0.000 / 0.000 |
| D-hearth | ppo @1,000,000 | 2.722 / 0.523 / 0.259 / 0.294 | -2.463 [-4.505, -0.662] | -2.199 [-4.000, -0.606] | 0.035 [-0.278, 0.383] | 0.000 / 0.000 / 0.000 |
| D-hearth | ppo_icm @1,000,000 | 2.075 / 1.388 / 0.115 / 0.140 | -1.959 [-4.474, -0.381] | -0.687 [-2.065, 0.289] | 0.024 [-0.154, 0.223] | 0.000 / 0.000 / 0.000 |
| D-hearth | wm_dreamer @300,000 | 1.146 / 0.608 / 0.508 / 0.304 | -0.638 [-1.686, 0.088] | -0.538 [-1.556, 0.505] | -0.204 [-0.644, 0.175] | 0.000 / 0.000 / 0.000 |
| D-vessel | random @1,000,000 | 0.187 / 0.053 / 0.041 / 0.012 | -0.146 [-0.479, 0.052] | -0.133 [-0.484, 0.066] | -0.028 [-0.106, 0.024] | 0.000 / 0.021 / 0.010 |
| D-vessel | frozen @1,000,000 | 0.104 / 0.132 / 0.020 / 0.015 | -0.084 [-0.250, 0.031] | 0.028 [-0.160, 0.259] | -0.005 [-0.047, 0.036] | 0.021 / 0.016 / 0.000 |
| D-vessel | ppo @1,000,000 | 1.726 / 0.081 / 0.090 / 0.116 | -1.635 [-3.527, -0.189] | -1.645 [-3.578, -0.236] | 0.026 [-0.134, 0.186] | 0.062 / 0.021 / 0.010 |
| D-vessel | ppo_icm @1,000,000 | 0.453 / 0.427 / 0.054 / 0.057 | -0.399 [-1.445, 0.083] | -0.026 [-0.393, 0.169] | 0.003 [-0.084, 0.118] | 0.010 / 0.018 / 0.021 |
| D-vessel | wm_dreamer @300,000 | 0.315 / 0.200 / 0.077 / 0.019 | -0.239 [-0.946, 0.084] | -0.116 [-0.562, 0.230] | -0.057 [-0.160, 0.012] | 0.010 / 0.023 / 0.000 |
| E-catmix | random @1,000,000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 / 0.000 / 0.000 |
| E-catmix | frozen @1,000,000 | 0.014 / 0.000 / 0.000 / 0.000 | -0.014 [-0.086, 0.000] | -0.014 [-0.057, 0.000] | 0.000 [0.000, 0.000] | 0.000 / 0.000 / 0.000 |
| E-catmix | ppo @1,000,000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 / 0.000 / 0.000 |
| E-catmix | ppo_icm @1,000,000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 / 0.000 / 0.000 |
| E-catmix | wm_dreamer @300,000 | 0.000 / 0.002 / 0.000 / 0.000 | 0.000 [0.000, 0.000] | 0.002 [0.000, 0.007] | 0.000 [0.000, 0.000] | 0.000 / 0.000 / 0.000 |
| E-heatmix | random @1,000,000 | -0.023 / -0.003 / -0.005 / -0.017 | 0.018 [-0.003, 0.042] | 0.020 [-0.004, 0.044] | -0.012 [-0.036, 0.007] | 0.021 / 0.000 / 0.000 |
| E-heatmix | frozen @1,000,000 | -0.013 / -0.017 / -0.012 / -0.017 | 4.9e-04 [-0.020, 0.032] | -0.004 [-0.038, 0.029] | -0.005 [-0.036, 0.017] | 0.010 / 0.005 / 0.000 |
| E-heatmix | ppo @1,000,000 | -0.003 / -0.011 / -0.009 / -0.005 | -0.006 [-0.016, 0.008] | -0.008 [-0.038, 0.013] | 0.004 [-0.015, 0.017] | 0.000 / 0.010 / 0.010 |
| E-heatmix | ppo_icm @1,000,000 | -0.005 / -0.003 / -0.005 / -0.011 | 1.6e-04 [-0.012, 0.012] | 0.002 [-0.012, 0.014] | -0.006 [-0.036, 0.012] | 0.000 / 0.005 / 0.000 |
| E-heatmix | wm_dreamer @300,000 | 0.000 / 0.000 / -9.0e-04 / 0.000 | -9.0e-04 [-0.005, 0.000] | 0.000 [0.000, 0.000] | 9.0e-04 [0.000, 0.005] | 0.000 / 0.003 / 0.010 |
| E-ignheat | random @1,000,000 | 0.336 / 0.093 / 0.153 / 0.233 | -0.183 [-0.620, 0.138] | -0.243 [-0.744, 0.136] | 0.080 [-0.142, 0.307] | 0.000 / 0.000 / 0.000 |
| E-ignheat | frozen @1,000,000 | 0.179 / 0.124 / 0.079 / 0.198 | -0.099 [-0.322, 0.087] | -0.054 [-0.223, 0.129] | 0.118 [-0.078, 0.347] | 0.000 / 0.000 / 0.000 |
| E-ignheat | ppo @1,000,000 | 4.408 / 0.380 / 0.224 / 0.292 | -4.184 [-7.574, -1.265] | -4.028 [-7.420, -1.318] | 0.067 [-0.235, 0.475] | 0.000 / 0.000 / 0.000 |
| E-ignheat | ppo_icm @1,000,000 | 0.266 / 0.065 / 0.100 / 0.181 | -0.166 [-1.083, 0.162] | -0.201 [-1.020, 0.097] | 0.081 [-0.150, 0.540] | 0.000 / 0.000 / 0.000 |
| E-ignheat | wm_dreamer @300,000 | 0.646 / 0.420 / 0.358 / 0.753 | -0.287 [-1.225, 0.275] | -0.225 [-1.294, 0.453] | 0.395 [-0.117, 1.057] | 0.000 / 0.000 / 0.000 |
| F-chain3 | random @1,000,000 | 0.000 / 0.000 / 0.016 / -0.006 | 0.016 [-0.014, 0.106] | 0.000 [0.000, 0.000] | -0.022 [-0.124, 0.011] | 0.000 / 0.000 / 0.010 |
| F-chain3 | frozen @1,000,000 | 0.000 / 0.003 / -0.002 / -0.006 | -0.002 [-0.007, 0.000] | 0.003 [0.000, 0.013] | -0.003 [-0.022, 0.005] | 0.000 / 0.000 / 0.000 |
| F-chain3 | ppo @1,000,000 | 0.009 / 0.000 / -0.005 / -0.003 | -0.014 [-0.058, 0.000] | -0.009 [-0.038, 0.000] | 0.002 [-0.009, 0.012] | 0.000 / 0.000 / 0.000 |
| F-chain3 | ppo_icm @1,000,000 | 0.000 / -0.003 / -0.001 / 0.000 | -0.001 [-0.007, 0.000] | -0.003 [-0.018, 0.000] | 0.001 [0.000, 0.007] | 0.000 / 0.000 / 0.010 |
| F-chain3 | wm_dreamer @300,000 | -0.003 / 0.000 / -0.005 / -0.003 | -0.002 [-0.012, 0.010] | 0.003 [0.000, 0.012] | 0.002 [-0.011, 0.012] | 0.000 / 0.003 / 0.000 |
| F-hearth | random @1,000,000 | 0.226 / 0.210 / 0.153 / 0.198 | -0.074 [-0.288, 0.124] | -0.016 [-0.295, 0.320] | 0.045 [-0.172, 0.314] | 0.000 / 0.000 / 0.000 |
| F-hearth | frozen @1,000,000 | 0.281 / 0.220 / 0.136 / 0.291 | -0.145 [-0.479, 0.105] | -0.062 [-0.355, 0.134] | 0.156 [-0.082, 0.602] | 0.000 / 0.000 / 0.000 |
| F-hearth | ppo @1,000,000 | 3.881 / 0.601 / 0.220 / 0.407 | -3.662 [-7.339, -0.735] | -3.280 [-6.718, -0.788] | 0.187 [-0.147, 0.685] | 0.000 / 0.000 / 0.000 |
| F-hearth | ppo_icm @1,000,000 | 1.527 / 0.112 / 0.075 / 0.169 | -1.452 [-5.276, 0.037] | -1.415 [-5.383, 0.148] | 0.095 [-0.083, 0.363] | 0.000 / 0.000 / 0.000 |
| F-hearth | wm_dreamer @300,000 | 0.800 / 0.229 / 0.317 / 0.857 | -0.483 [-2.295, 0.404] | -0.571 [-2.469, 0.373] | 0.541 [-0.191, 1.552] | 0.000 / 0.000 / 0.000 |
| F-vessel | random @1,000,000 | 0.016 / 0.010 / 0.058 / 0.103 | 0.042 [-0.035, 0.115] | -0.007 [-0.055, 0.036] | 0.044 [-0.079, 0.257] | 0.000 / 0.000 / 0.000 |
| F-vessel | frozen @1,000,000 | 0.066 / 0.051 / 0.050 / 0.061 | -0.017 [-0.150, 0.064] | -0.015 [-0.147, 0.107] | 0.011 [-0.071, 0.125] | 0.000 / 0.003 / 0.000 |
| F-vessel | ppo @1,000,000 | 1.141 / 0.076 / 0.140 / 0.102 | -1.001 [-3.184, 0.144] | -1.065 [-3.149, 0.011] | -0.038 [-0.201, 0.237] | 0.000 / 0.000 / 0.000 |
| F-vessel | ppo_icm @1,000,000 | 0.206 / 0.137 / 0.038 / 0.029 | -0.168 [-0.742, 0.051] | -0.069 [-0.515, 0.222] | -0.010 [-0.078, 0.094] | 0.010 / 0.000 / 0.000 |
| F-vessel | wm_dreamer @300,000 | 0.207 / 0.025 / 0.250 / 0.347 | 0.042 [-0.419, 0.561] | -0.182 [-0.702, 0.032] | 0.097 [-0.598, 0.795] | 0.000 / 0.000 / 0.000 |

**Reading.**
* **ppo memorises layouts.** In D-hearth, D-vessel, E-ignheat, F-hearth and F-vessel, its familiar-layout return is
  8-20x its held-out return.
  * Moving only the agents' start cells on the same worlds removes most of it. Paired moved minus familiar:
    * D-hearth -2.20 [-4.00, -0.61];
    * D-vessel -1.65 [-3.58, -0.24];
    * E-ignheat -4.03 [-7.42, -1.32];
    * F-hearth -3.28 [-6.72, -0.79].
  * Its held-out minus familiar gap CIs exclude 0 in the same four types.
  * This matches Phase 2 and WS-DIAG's start-cell test: a memorised route, not a transferable competence.
* **ppo_icm** shows the same pattern in D-hearth (familiar 2.08, held-out 0.12) and F-hearth (1.53 vs 0.08).
* **wm_dreamer** loses less on held-out (D-hearth 1.15 / 0.61 / 0.51 / 0.30). Its gaps include 0, so "transfers" is
  not established.
* **Novel mechanism structures.** No arm's novel minus held-out difference excludes 0 for return or primary.

## 4. Per-law (opportunity-graph and component) rates, held-out, final

`lawN cell / REACT` = the fraction of world-episodes in which law N fired in a cell / was applied by an agent's REACT.
`opened` = law nodes not accessible at the start that manifested (E and F records).

| type | arm @ final | law0 cell / REACT | law1 cell / REACT | law2 cell / REACT | law3 cell / REACT | opened |
|---|---|---|---|---|---|---|
| D-hearth | random @1,000,000 | 0.172 / 0.049 | 0.000 / 0.068 |  |  | - |
| D-hearth | frozen @1,000,000 | 0.177 / 0.047 | 0.000 / 0.102 |  |  | - |
| D-hearth | wait @1,000,000 | 0.062 / 0.000 | 0.000 / 0.000 |  |  | - |
| D-hearth | ppo @1,000,000 | 0.188 / 0.083 | 0.000 / 0.107 |  |  | - |
| D-hearth | ppo_icm @1,000,000 | 0.086 / 0.060 | 0.000 / 0.107 |  |  | - |
| D-hearth | wm_dreamer @300,000 | 0.169 / 0.096 | 0.000 / 0.112 |  |  | - |
| D-hearth | sitter | 0.349 / - | 0.000 / - |  |  | - |
| D-vessel | random @1,000,000 | 0.021 / 0.031 |  |  |  | - |
| D-vessel | frozen @1,000,000 | 0.016 / 0.023 |  |  |  | - |
| D-vessel | wait @1,000,000 | 0.000 / 0.000 |  |  |  | - |
| D-vessel | ppo @1,000,000 | 0.021 / 0.070 |  |  |  | - |
| D-vessel | ppo_icm @1,000,000 | 0.018 / 0.042 |  |  |  | - |
| D-vessel | wm_dreamer @300,000 | 0.023 / 0.039 |  |  |  | - |
| D-vessel | sitter | 0.000 / - |  |  |  | - |
| E-catmix | random @1,000,000 | 0.003 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-catmix | frozen @1,000,000 | 0.003 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-catmix | wait @1,000,000 | 0.000 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-catmix | ppo @1,000,000 | 0.003 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-catmix | ppo_icm @1,000,000 | 0.000 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-catmix | wm_dreamer @300,000 | 0.003 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-catmix | sitter | 0.000 / - | 0.000 / - |  |  | - |
| E-heatmix | random @1,000,000 | 0.112 / 0.044 | 0.000 / 0.003 |  |  | 0.003 |
| E-heatmix | frozen @1,000,000 | 0.128 / 0.062 | 0.005 / 0.000 |  |  | 0.005 |
| E-heatmix | wait @1,000,000 | 0.062 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-heatmix | ppo @1,000,000 | 0.130 / 0.047 | 0.010 / 0.000 |  |  | 0.010 |
| E-heatmix | ppo_icm @1,000,000 | 0.135 / 0.021 | 0.005 / 0.000 |  |  | 0.005 |
| E-heatmix | wm_dreamer @300,000 | 0.167 / 0.003 | 0.003 / 0.000 |  |  | 0.003 |
| E-heatmix | sitter | 0.470 / - | 0.000 / - |  |  | - |
| E-ignheat | random @1,000,000 | 0.154 / 0.042 | 0.000 / 0.078 |  |  | 0.078 |
| E-ignheat | frozen @1,000,000 | 0.143 / 0.029 | 0.000 / 0.076 |  |  | 0.076 |
| E-ignheat | wait @1,000,000 | 0.062 / 0.000 | 0.000 / 0.000 |  |  | 0.000 |
| E-ignheat | ppo @1,000,000 | 0.182 / 0.065 | 0.000 / 0.091 |  |  | 0.091 |
| E-ignheat | ppo_icm @1,000,000 | 0.167 / 0.029 | 0.000 / 0.047 |  |  | 0.047 |
| E-ignheat | wm_dreamer @300,000 | 0.133 / 0.073 | 0.000 / 0.076 |  |  | 0.076 |
| E-ignheat | sitter | 0.389 / - | 0.000 / - |  |  | - |
| F-chain3 | random @1,000,000 | 0.081 / 0.026 | 0.000 / 0.003 | 0.000 / 0.000 |  | 0.003 |
| F-chain3 | frozen @1,000,000 | 0.065 / 0.013 | 0.000 / 0.000 | 0.000 / 0.000 |  | 0.000 |
| F-chain3 | wait @1,000,000 | 0.062 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |  | 0.000 |
| F-chain3 | ppo @1,000,000 | 0.078 / 0.021 | 0.005 / 0.000 | 0.000 / 0.000 |  | 0.005 |
| F-chain3 | ppo_icm @1,000,000 | 0.036 / 0.005 | 0.000 / 0.000 | 0.000 / 0.000 |  | 0.000 |
| F-chain3 | wm_dreamer @300,000 | 0.062 / 0.026 | 0.005 / 0.000 | 0.003 / 0.000 |  | 0.008 |
| F-chain3 | sitter | 0.122 / - | 0.000 / - | 0.000 / - |  | - |
| F-hearth | random @1,000,000 | 0.112 / 0.044 | 0.000 / 0.081 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| F-hearth | frozen @1,000,000 | 0.122 / 0.023 | 0.000 / 0.122 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| F-hearth | wait @1,000,000 | 0.031 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| F-hearth | ppo @1,000,000 | 0.146 / 0.049 | 0.000 / 0.122 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| F-hearth | ppo_icm @1,000,000 | 0.083 / 0.018 | 0.000 / 0.086 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| F-hearth | wm_dreamer @300,000 | 0.138 / 0.065 | 0.000 / 0.122 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| F-hearth | sitter | 0.228 / - | 0.000 / - | 0.000 / - | 0.000 / - | - |
| F-vessel | random @1,000,000 | 0.000 / 0.057 | 0.013 / 0.000 | 0.000 / 0.000 |  | 0.013 |
| F-vessel | frozen @1,000,000 | 0.000 / 0.076 | 0.018 / 0.000 | 0.003 / 0.000 |  | 0.021 |
| F-vessel | wait @1,000,000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |  | 0.000 |
| F-vessel | ppo @1,000,000 | 0.000 / 0.081 | 0.010 / 0.000 | 0.000 / 0.000 |  | 0.010 |
| F-vessel | ppo_icm @1,000,000 | 0.000 / 0.036 | 0.018 / 0.000 | 0.000 / 0.000 |  | 0.018 |
| F-vessel | wm_dreamer @300,000 | 0.000 / 0.062 | 0.000 / 0.000 | 0.000 / 0.000 |  | 0.000 |
| F-vessel | sitter | 0.000 / - | 0.000 / - | 0.000 / - |  | - |

**Reading (descriptive).**
* **E component vs composite** (the descriptive comparison of D6-101 ruling 4):
  * E-heatmix: the thermal component (law0 cell) fires in 0.11-0.17 of episodes for every arm, random included. It is
    largely passive: WAIT-only 0.062, sitter 0.47. The composite (law1) fires at 0-0.010.
  * E-catmix: the component fires at 0-0.003, the composite never.
  * E-ignheat: the bed-ignition component fires at 0.13-0.18, the composite (law1 in a lit bed) never. Its law1
    REACT rate (0.05-0.09) is the embodied side route (REACT of carried X), not the composite.
* **F opportunity graphs.**
  * F-hearth's opened law (law2, the hearth's process): 0 for every arm. Law1 (the pre-emption of X by REACT) is
    0.08-0.12, the rewarded-or-neutral side route.
  * F-vessel's opened law (law1): 0.010-0.018 for every arm including random (0.013). Vessels get built by chance
    at that rate.
  * F-chain3's second and third laws: at most 0.005.
* No arm opens more nodes than random.

## 5. WAIT ablation of construction actions (every arm; final)

Held-out primary rate, unablated -> under do(APPLY_HEAT, RELEASE (and ATTACH / PUSH / ACTIVATE in v2) := WAIT), on
the same worlds and episodes. Paired drops and ablated-minus-random CIs are in `results/tables.md`.

| type (primary: OL except ppo_icm) | random | frozen | wait | ppo | ppo_icm | wm_dreamer @3e5 |
|---|---|---|---|---|---|---|
| D-hearth | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| D-vessel | 0.021 -> 0.000 | 0.016 -> 0.000 | 0.000 -> 0.000 | 0.021 -> 0.000 | 0.018 -> 0.000 | 0.023 -> 0.000 |
| E-catmix | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| E-heatmix | 0.000 -> 0.013 | 0.005 -> 0.000 | 0.000 -> 0.000 | 0.010 -> 0.010 | 0.005 -> 0.000 | 0.003 -> 0.013 |
| E-ignheat | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| F-chain3 | 0.000 -> 0.003 | 0.000 -> 0.003 | 0.000 -> 0.000 | 0.000 -> 0.003 | 0.000 -> 0.000 | 0.003 -> 0.003 |
| F-hearth | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |
| F-vessel | 0.000 -> 0.000 | 0.003 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 |

**Reading.**
* **D-vessel's primary firings need construction.** They fall to 0 for every arm, so the vessel's function is
  produced only through ATTACH and RELEASE.
* **E-heatmix and F-chain3 are different.** Their primary firings SURVIVE or APPEAR under the ablation:
  * random 0 -> 0.013 (E-heatmix), 0 -> 0.003 (F-chain3);
  * ppo 0.010 -> 0.010;
  * wm_dreamer 0.003 -> 0.013.

  This is the death-drop route of section 6. Those learner firings therefore cannot be read as their own
  construction. None of them exceeds random anyway.
* ppo_icm's ablated primary is 0 in every type in the pilot evaluation. In the probe's larger sample it is 0.0010 in
  E-heatmix and F-chain3, at or below the death-drop floor (section 6).

## 6. Candidate world defect C6-FAM-1: the death-drop route (D6-107)

**Finding.** In the pilot, random's held-out primary rate in E-heatmix ROSE under the WAIT ablation (0 -> 0.008-0.016
per seed). With RELEASE blocked, an agent can still put matter into a cell by dying while carrying it: the world drops
its carry on its cell. The candidate mechanism: an agent grasps the composite's second reactant (Y), stands in the cell
where the component made the intermediate (I), and dies, completing the mixing without a RELEASE.

D4 admission (WAIT-only and sitter never trigger the primary) cannot see this, because neither control ever grasps.

**Probe** (`probe_passive.py`; evaluator side; nothing trained; 0.48 CPU-h for random, 1.16 CPU-h for the
learner arms).
* **Exact replay** of the pilot's `heldout_ablated` evaluations: same worlds, episodes, engine and keys. It matched the
  run records in every case (24 / 24 type x seed for random; 24 / 24 for the learner arms).
* **Larger sample** with fresh probe keys, under three conditions:
  * unablated;
  * construction blocked (the pilot's ablation);
  * construction AND GRASP blocked: nothing can be carried, so no death drop can deliver matter.

  The held-out worlds are the pilot's. E-heatmix and F-chain3: 32 episodes per world x 3 seeds = 3,072 world-episodes
  per condition. The other six types: 16 per world = 1,536.
* **Attribution.** A firing is attributed to a death drop when one of its first-firing cells received a death drop of
  a reactant of the primary law at or before the firing.

**Random arm (D6-107 numbers).** Rate [Clopper-Pearson 95%]:

| type | unablated | construction blocked | construction + GRASP blocked | firings attributed to a death drop (construction blocked) | worlds with any (construction blocked) |
|---|---|---|---|---|---|
| E-heatmix | 20/3,072 = 0.0065 [0.0040, 0.0100] (6 attributed) | **27/3,072 = 0.0088 [0.0058, 0.0128]** | **0/3,072 [0, 0.0012]** | 26/27 | 10/32 |
| F-chain3 | 2/3,072 = 0.0007 [0.0001, 0.0023] (0 attributed) | **5/3,072 = 0.0016 [0.0005, 0.0038]** | **0/3,072 [0, 0.0012]** | 5/5 | 4/32 |
| D-vessel | 37/1,536 = 0.024 (0 attributed) | 0/1,536 | 0/1,536 | - | - |
| D-hearth, E-catmix, E-ignheat, F-hearth, F-vessel | 0/1,536 each | 0 | 0 | - | - |

**Per-world evidence (exact replay of the pilot's ablated episodes, random).** Every pilot firing under the ablation
is attributed. Both agents were dead before every firing (deaths_before = 2), and the first firings are at ticks
175-199:
* E-heatmix:
  * seed 0: heldout/19 (episode 1, tick 179, cell (7, 7)); heldout/11 (episode 2, tick 175, cell (3, 8));
  * seed 1: heldout/30 (episode 3, tick 199, cell (2, 9));
  * seed 2: heldout/11 (episode 0, tick 180, cell (3, 8)); heldout/29 (episode 2, tick 180, cell (10, 9)).
* F-chain3, seed 1: heldout/28 (episode 0, tick 178, cell (9, 3)).

Worlds with any construction-blocked firing in the larger sample:
* E-heatmix (10 of 32): heldout/1, 6, 19, 21, 22, 24, 26, 28, 29, 30.
* F-chain3 (4 of 32): heldout/15, 17, 28, 30.

**Learner rates beside the ablated rates (D6-107: "show the WAIT/GRASP-ablated rates beside every learner rate").**
Same probe, at each learner's final checkpoint, 3,072 world-episodes per condition:

| type | arm @ checkpoint | pilot held-out primary (128 world-episodes per seed) | probe: unablated | probe: construction blocked | probe: construction + GRASP blocked |
|---|---|---|---|---|---|
| E-heatmix | random @0 (OL) | 0.000 | 20/3,072 = 0.0065 [0.0040, 0.0100]; 6 attributed | 27/3,072 = 0.0088 [0.0058, 0.0128]; 26 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| E-heatmix | frozen @0 (OL) | 0.005 | 15/3,072 = 0.0049 [0.0027, 0.0080]; 4 attributed | 26/3,072 = 0.0085 [0.0055, 0.0124]; 26 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| E-heatmix | ppo @1,000,000 (OL) | 0.010 | 17/3,072 = 0.0055 [0.0032, 0.0088]; 4 attributed | 29/3,072 = 0.0094 [0.0063, 0.0135]; 29 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| E-heatmix | ppo_icm @1,000,000 (drive arm) | 0.005 | 5/3,072 = 0.0016 [0.0005, 0.0038]; 4 attributed | 3/3,072 = 0.0010 [0.0002, 0.0029]; 2 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| E-heatmix | wm_dreamer @300,000 (OL) | 0.003 | 19/3,072 = 0.0062 [0.0037, 0.0096]; 8 attributed | 48/3,072 = 0.0156 [0.0115, 0.0207]; 43 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| F-chain3 | random @0 (OL) | 0.000 | 2/3,072 = 0.0007 [0.0001, 0.0023]; 0 attributed | 5/3,072 = 0.0016 [0.0005, 0.0038]; 5 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| F-chain3 | frozen @0 (OL) | 0.000 | 3/3,072 = 0.0010 [0.0002, 0.0029]; 0 attributed | 12/3,072 = 0.0039 [0.0020, 0.0068]; 10 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| F-chain3 | ppo @1,000,000 (OL) | 0.000 | 2/3,072 = 0.0007 [0.0001, 0.0023]; 0 attributed | 10/3,072 = 0.0033 [0.0016, 0.0060]; 9 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| F-chain3 | ppo_icm @1,000,000 (drive arm) | 0.000 | 1/3,072 = 0.0003 [0.0000, 0.0018]; 1 attributed | 3/3,072 = 0.0010 [0.0002, 0.0029]; 1 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |
| F-chain3 | wm_dreamer @300,000 (OL) | 0.003 | 3/3,072 = 0.0010 [0.0002, 0.0029]; 1 attributed | 10/3,072 = 0.0033 [0.0016, 0.0060]; 9 attributed | 0/3,072 = 0.0000 [0.0000, 0.0012] |

**Reading.**
* The death-drop route is real. In E-heatmix and F-chain3 it sets a passive floor of about 0.9% and 0.2% of
  world-episodes under random play with construction blocked.
* It accounts for 30% of random's unablated E-heatmix primary firings (6 / 20).
* It needs only GRASP and dying in the right cell, not construction. Blocking GRASP removes it entirely.
* It is a property of the worlds (Family E's and F's admission), not of any learner. Family E / F worlds and the
  admission rule are UNCHANGED in this pilot (lead ruling). The fix is assigned to WS-FAM.
* **Learners.**
  * Unablated, every learner's probe rate sits at random's level: E-heatmix 0.0016-0.0065 vs random 0.0065; F-chain3
    0.0003-0.0010 vs 0.0007.
  * With construction blocked, the death-drop floor persists for every arm, and blocking GRASP removes it for every
    arm (0 / 3,072 each).
  * wm_dreamer's construction-blocked rate in E-heatmix, 0.0156 [0.0115, 0.0207] (43 / 48 attributed), is higher than
    random's 0.0088 [0.0058, 0.0128]. The intervals barely overlap, and the difference is unpaired and untested. A
    plausible reading, not tested: it grasps and REACTs carried matter more than random (section 3.1), so it more
    often dies carrying a reactant.
  * ppo_icm has the lowest rates (0.0010-0.0016): it carries matter less and lives longer.
* No learner's pilot primary rate in those two types exceeds random's (section 2). Every arm's construction-blocked rate
  matches or exceeds its unablated rate, except ppo_icm in E-heatmix (5 unablated vs 3 blocked).

## 7. ppo_icm (the drive arm) in brief

* **Primary.** Not above random in any type. Upper bounds at most 0.023. Ablated primary 0 everywhere in the pilot
  evaluation; 0.0010 in the probe's larger E-heatmix and F-chain3 samples.
* **Return.** Below its initial weights (not significant) in D-hearth, E-ignheat, F-hearth and F-vessel.
* **Survival.** ep_len +8.0 to +13.9 ticks over its initial weights, with CIs excluding 0, in 7 of 8 types; F-vessel +1.7
  [-1.3, 5.7].
* **Component laws.** No more than random. In D-hearth and F-hearth it ignites bed fuel LESS often than random
  (0.086 vs 0.172; 0.083 vs 0.112).
* **Reading.** Its curiosity bonus (ICM defaults, not tuned on D-F) moved behaviour toward staying alive, not toward
  manipulating matter. The Phase 2 caveat (passive body-heat firings) does not arise here: D4 excludes passive
  primaries, and its ablated rate is 0.

## 8. Power and the status of the nulls

* PROTOCOL 8.1, computed before any run with the pilot's own estimator (W = 32, E = 4, S = 3, 400 simulations):
  * screen MDE 0.125 (homogeneous, q0 = 0) to 0.25 (heterogeneous, q0 = 0.025);
  * a CI lower bound above 0 at 0.05-0.125.
* With every primary rate at or below 0.023, the screen could not pass. The frozen-evaluation upper bounds (section 2,
  <= 0.039) are what support "no learner produced a D-F primary outcome above chance".
* For the reward-only arms this is objective-limited. For ppo_icm it is a negative result at 1e6 transitions, with
  ICM defaults, at this power.
* Single passes: section 3.1. Multiplicity: about 7 looks x 8 types x 5 arms x several metrics, uncorrected. Nothing
  is confirmatory.

## 9. Compute and accounting

**Per arm** (exact counters from the run records; CPU = process plus children, training plus in-process evaluation):

| arm | runs | active transitions | gradient updates | replayed | imagined (separate counter) | evaluation transitions (separate) | CPU-h | wall-h (sum) | training FLOPs | inference FLOPs | peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 24 | 24,045,800 | 0 | 0 | 0 | 17,900,792 | 0.69 | 0.46 | 0 | 2.5e9 | 0.86 GB |
| frozen | 24 | 24,047,960 | 0 | 0 | 0 | 17,880,380 | 1.84 | 1.10 | 0 | 2.6e13 | 1.05 GB |
| wait | 8 | 8,028,160 | 0 | 0 | 0 | 10,092,544 | 0.23 | 0.15 | 0 | 0 | 0.82 GB |
| ppo | 24 | 24,038,081 | 99,296 | 72,114,243 | 0 | 17,848,253 | 6.66 | 3.92 | 3.2e14 | 2.7e13 | 1.45 GB |
| ppo_icm | 24 | 24,048,653 | 96,480 | 72,145,959 | 0 | 17,857,706 | 8.31 | 4.53 | 7.2e14 | 2.6e13 | 1.84 GB |
| wm_dreamer | 24 | 7,242,419 | 44,016 | 22,003,925 | 225,361,920 | 15,303,406 | 7.05 | 3.89 | 5.3e14 | 9.6e12 | 2.66 GB |
| **pilot runs** | 128 | 111,451,073 | | | | | **24.78** | 14.04 | | | |

**Integrity checks.** For all 128 runs:
* active + inactive slot-steps = 2 x environment ticks;
* evaluation transitions = the sum of the run's evaluation records;
* every evaluation frozen with the knowledge state unchanged;
* hash chains intact;
* worktree clean.

Imagined transitions (wm_dreamer) and replayed transitions are never experience. Prior experience and pretraining:
none.

**Per seed.** Runs reached their budgets at 1,000,027-1,003,972 active transitions (wm_dreamer 300,093-303,875). CPU-h
per seed, per 1e6:
* random 0.015-0.075;
* frozen 0.058-0.138;
* WAIT 0.014-0.074;
* ppo 0.24-0.36;
* ppo_icm 0.30-0.45;
* wm_dreamer per 3e5: 0.27-0.34.

The v2 types are the most expensive. Exact per-seed rows are in the per-seed table below and in `summary.json.gz`
`runs`.

| arm | type | active transitions per seed | CPU-h per seed | evaluation transitions per seed |
|---|---|---|---|---|
| random | D-hearth | 1,000,334 / 1,002,293 / 1,002,307 | 0.015 / 0.015 / 0.015 | 743,960 / 747,299 / 743,379 |
| random | D-vessel | 1,001,389 / 1,000,607 / 1,001,317 | 0.056 / 0.056 / 0.056 | 744,639 / 743,708 / 742,924 |
| random | E-catmix | 1,002,687 / 1,002,679 / 1,002,664 | 0.015 / 0.015 / 0.015 | 734,510 / 735,063 / 735,392 |
| random | E-heatmix | 1,002,746 / 1,002,882 / 1,002,200 | 0.015 / 0.015 / 0.015 | 736,197 / 735,420 / 735,749 |
| random | E-ignheat | 1,000,763 / 1,001,003 / 1,001,042 | 0.015 / 0.015 / 0.015 | 744,660 / 744,933 / 743,141 |
| random | F-chain3 | 1,000,215 / 1,003,573 / 1,003,690 | 0.017 / 0.017 / 0.017 | 736,617 / 737,296 / 733,271 |
| random | F-hearth | 1,001,394 / 1,000,777 / 1,001,093 | 0.023 / 0.023 / 0.023 | 767,375 / 770,133 / 765,849 |
| random | F-vessel | 1,002,402 / 1,003,702 / 1,002,041 | 0.074 / 0.075 / 0.075 | 759,192 / 760,788 / 759,297 |
| frozen | D-hearth | 1,003,388 / 1,001,503 / 1,002,540 | 0.058 / 0.059 / 0.059 | 748,552 / 744,555 / 740,908 |
| frozen | D-vessel | 1,000,765 / 1,001,123 / 1,000,866 | 0.112 / 0.113 / 0.110 | 742,847 / 744,653 / 742,679 |
| frozen | E-catmix | 1,002,258 / 1,003,043 / 1,003,747 | 0.059 / 0.058 / 0.058 | 733,754 / 733,600 / 733,376 |
| frozen | E-heatmix | 1,002,616 / 1,003,104 / 1,002,042 | 0.058 / 0.058 / 0.059 | 733,845 / 737,933 / 733,677 |
| frozen | E-ignheat | 1,000,375 / 1,000,118 / 1,000,106 | 0.058 / 0.058 / 0.058 | 743,302 / 745,283 / 741,258 |
| frozen | F-chain3 | 1,002,447 / 1,003,077 / 1,002,599 | 0.060 / 0.060 / 0.061 | 733,054 / 733,649 / 735,539 |
| frozen | F-hearth | 1,001,402 / 1,001,095 / 1,000,839 | 0.073 / 0.073 / 0.072 | 768,243 / 767,025 / 765,996 |
| frozen | F-vessel | 1,002,803 / 1,002,983 / 1,003,121 | 0.137 / 0.134 / 0.138 | 758,870 / 758,051 / 759,731 |
| wait | D-hearth | 1,003,520 | 0.014 | 1,261,568 |
| wait | D-vessel | 1,003,520 | 0.056 | 1,261,568 |
| wait | E-catmix | 1,003,520 | 0.014 | 1,261,568 |
| wait | E-heatmix | 1,003,520 | 0.014 | 1,261,568 |
| wait | E-ignheat | 1,003,520 | 0.014 | 1,261,568 |
| wait | F-chain3 | 1,003,520 | 0.015 | 1,261,568 |
| wait | F-hearth | 1,003,520 | 0.022 | 1,261,568 |
| wait | F-vessel | 1,003,520 | 0.074 | 1,261,568 |
| ppo | D-hearth | 1,000,264 / 1,002,089 / 1,001,413 | 0.263 / 0.270 / 0.262 | 756,819 / 745,627 / 748,407 |
| ppo | D-vessel | 1,003,677 / 1,003,795 / 1,000,672 | 0.354 / 0.338 / 0.325 | 739,323 / 745,840 / 742,250 |
| ppo | E-catmix | 1,003,084 / 1,000,267 / 1,000,481 | 0.240 / 0.242 / 0.238 | 736,066 / 729,673 / 719,008 |
| ppo | E-heatmix | 1,003,243 / 1,000,453 / 1,002,816 | 0.243 / 0.237 / 0.245 | 730,546 / 726,557 / 725,488 |
| ppo | E-ignheat | 1,002,611 / 1,002,220 / 1,001,796 | 0.249 / 0.258 / 0.257 | 749,685 / 735,648 / 736,537 |
| ppo | F-chain3 | 1,001,479 / 1,000,194 / 1,000,873 | 0.252 / 0.249 / 0.250 | 745,306 / 729,645 / 724,038 |
| ppo | F-hearth | 1,002,156 / 1,001,006 / 1,000,027 | 0.273 / 0.278 / 0.271 | 770,417 / 770,392 / 762,782 |
| ppo | F-vessel | 1,002,110 / 1,001,110 / 1,000,245 | 0.364 / 0.357 / 0.349 | 763,187 / 764,348 / 750,664 |
| ppo_icm | D-hearth | 1,000,310 / 1,003,776 / 1,003,619 | 0.323 / 0.322 / 0.331 | 747,833 / 749,377 / 752,436 |
| ppo_icm | D-vessel | 1,003,719 / 1,000,436 / 1,003,035 | 0.407 / 0.414 / 0.408 | 742,185 / 740,098 / 744,754 |
| ppo_icm | E-catmix | 1,002,581 / 1,003,103 / 1,002,054 | 0.317 / 0.316 / 0.312 | 730,072 / 730,608 / 741,867 |
| ppo_icm | E-heatmix | 1,003,073 / 1,002,082 / 1,001,732 | 0.316 / 0.312 / 0.314 | 722,357 / 731,257 / 738,931 |
| ppo_icm | E-ignheat | 1,002,905 / 1,001,425 / 1,000,228 | 0.310 / 0.310 / 0.305 | 743,252 / 752,909 / 751,995 |
| ppo_icm | F-chain3 | 1,001,355 / 1,001,704 / 1,000,560 | 0.313 / 0.310 / 0.312 | 729,483 / 728,482 / 729,467 |
| ppo_icm | F-hearth | 1,003,972 / 1,000,908 / 1,000,030 | 0.337 / 0.342 / 0.332 | 762,084 / 766,973 / 757,584 |
| ppo_icm | F-vessel | 1,001,004 / 1,002,329 / 1,002,713 | 0.450 / 0.444 / 0.449 | 756,526 / 755,730 / 751,446 |
| wm_dreamer | D-hearth | 301,741 / 303,544 / 300,200 | 0.278 / 0.280 / 0.282 | 641,885 / 639,824 / 632,920 |
| wm_dreamer | D-vessel | 301,075 / 300,770 / 303,405 | 0.332 / 0.339 / 0.336 | 631,835 / 639,206 / 636,188 |
| wm_dreamer | E-catmix | 300,391 / 303,875 / 300,183 | 0.282 / 0.275 / 0.275 | 629,103 / 629,612 / 628,780 |
| wm_dreamer | E-heatmix | 303,626 / 303,310 / 303,724 | 0.274 / 0.277 / 0.271 | 629,949 / 627,318 / 628,029 |
| wm_dreamer | E-ignheat | 302,880 / 300,093 / 303,169 | 0.276 / 0.270 / 0.272 | 636,280 / 638,355 / 641,758 |
| wm_dreamer | F-chain3 | 300,558 / 300,335 / 300,422 | 0.266 / 0.270 / 0.266 | 630,614 / 628,961 / 630,545 |
| wm_dreamer | F-hearth | 300,134 / 303,188 / 301,213 | 0.287 / 0.299 / 0.304 | 652,767 / 656,831 / 657,436 |
| wm_dreamer | F-vessel | 300,782 / 300,951 / 302,850 | 0.345 / 0.350 / 0.341 | 646,539 / 644,886 / 643,785 |

**Setup and probes** (not in the run records):

| item | CPU-h |
|---|---|
| pools (first build, refused by its own check: 2.31; rebuild of 2 sets: 0.06; E2 re-verification: 0.004) | 2.37 |
| sitter controls | 0.27 |
| power | 0.02 |
| summarize | 0.02 |
| death-drop probe, random | 0.48 |
| death-drop probe, learners | 1.16 CPU-h |
| smokes and test runs (not pilot data; estimated from logs) | about 2.5 |

**Total: about 31.6 CPU-h**, against a lead-approved budget of about 30.
* The overrun of about 1.6 CPU-h comes from two items: the D6-107 learner probe (1.16), required by the lead's ruling
  after the budget was set, and the first pool build that its own disjointness check refused (2.31, rebuilt for
  0.06).
* I did not ask before running the learner probe. It was a D6-107 requirement for this report.
* The run tree is 1.8 GB.

## 10. Deviations (all recorded before use, or harmless and stated)

1. **Amendment A, before any run (b04e93973).** The first pool build was refused by its own check: two seeds of this
   pilot were integer-equal to foreign seeds.
   * E-catmix novel 739121057 = A2-catalysis val index 3158.
   * E-heatmix novel 38791051 = E-heatmix val index 40284.

   Rule: skip and take the next index. Each set swapped one seed; the old sets are kept under `superseded/`.
2. **WS-DX E2 blocks (lead request, after the runs).** Blocks 6500-6531 and 7000-7127 of the Family A / A2 types are
   now in `FOREIGN_BLOCKS_BY_PREFIX` (14e4ec96c).
   * Checked twice, before (13:33Z, 7,680 seeds) and after (re-run of `pools`, 22:02Z): **0 integer collisions** with
     the pilot's 1,349 seeds.
   * The pools were not rebuilt; content hashes are unchanged.
   * The blocks are scoped to the A / A2 types because this pilot's own D-F seeds sit at index 7000+ of the D-F
     types.
3. **Source commits.** Runs record three source commits:
   * b04e93973: 57 runs;
   * e3f0f9b70: 4 runs;
   * 635219fb2: 67 runs.

   They differ only in documentation, the status file and the probe / table scripts. `gate7_pilot.py` is
   byte-identical, so the training and evaluation code did not change. The later commits are hand-back commits made
   while the queue ran.
4. **New evaluator.** The Phase 2 evaluator handles single-law v1 worlds only. The new engine's observation equals
   VecEnv's (tested).
5. **Sitter only on the held-out set** (cost). It is the D4 statistic, and is 0 by admission everywhere.
6. **An isolation leak was caught by the tests before any run.** The training world id carried the family name into
   the learner's checkpoint metadata. Fixed to `gate7/train/<hash>`; no pilot run had it.
7. **The harness ended this workstream's process twice while the queue ran** (two interim hand-backs). The queue ran
   on unattended, with no failure and no restart.
8. **The `summary.json` committed compressed** (`summary.json.gz`, 0.3 MB; 4.9 MB uncompressed). The uncompressed copy
   is in the run tree (`summary-full.json`).

## 11. Verified vs assumed

**Verified, by code and records.**
* Protocol and amendment A precede every run (commit times; first run 13:21:54Z).
* Pool disjointness, within the pilot and against about 2.0 million foreign seeds including E2.
* D4 admission in every world.
* F-hearth / F-vessel bypass closed in every world.
* The engine's observation equals VecEnv's (test).
* Learner inputs: v5 observation and the declared signal only. No family / type / role / record word in any
  checkpoint (test).
* Every evaluation left the knowledge state unchanged (128 / 128 runs).
* Accounting identities in 128 / 128 runs; hash chains intact.
* The probe's exact replays reproduce the run records' ablated per-world rates.
* Every number here is from `results/summary.json.gz` and the probe files.

**Assumed, not verified here.**
* WS-FAM's generators and calibration (D6-97/98).
* WS-WM's wm_dreamer and the curiosity adapter (D6-96).
* The L1_PPO settings.
* That the Observatory reads these records. They use the Phase 2 telemetry schema (`metrics.sets.<set>.overall` and
  `by_mtype`, per_world `<set>|<alias>` with `mtype` = the type), but no Observatory run was made on them.

**Not measured.**
* CAM-baseline.
* wm_dreamer beyond 3e5.
* Any D-F verifier verdict (no verifier exists; PROTOCOL section 13 lists what one needs, including a grasp-and-die
  control per C6-FAM-1).
* Training-stream first occurrences (no evaluator stream; disk).

## 12. Reproduce

From `crucible6/` under `taskset -c 28-29,84-85`, with `CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=src
OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE`:

```
python experiments/discovery/gate7/gate7_pilot.py pools --workers 4    # verifies cached pools; builds if absent
python experiments/discovery/gate7/gate7_pilot.py controls
experiments/discovery/gate7/launch_queue.sh                               # 128 runs, skips completed
python experiments/discovery/gate7/gate7_pilot.py summarize
python experiments/discovery/gate7/report_tables.py > tables
python experiments/discovery/gate7/probe_passive.py --families E-heatmix,F-chain3 --episodes 32 --out probe.json [--arm ppo]
```
