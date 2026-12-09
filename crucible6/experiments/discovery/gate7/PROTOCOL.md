# Gate 7 development pilot: protocol (WS-G7, branch c6/g7-1)

**Status: DEVELOPMENT PILOT, DESCRIPTIVE. Not confirmatory. No EXPERIMENT_REGISTRY entry. No "discovery".** There is
no D-F verifier yet (`discovery/disc_verifier.py`, D3, covers Family A only). Nothing this pilot produces is called a
discovery, a verified invention or a verified competence. Section 13 says what a D-F verifier would need.

This file is committed and pushed BEFORE any training run of the pilot. The only runs made before it are smoke runs:
* experiment id `c6-gate7-smoke`, under `/workspace/crucible6-runs/g7/smoke/`;
* 4-6 world pools in smoke blocks (9000-9099), never pilot pools;
* at most 43,525 transitions per run;
* used only to check that every arm runs on every world profile and to measure throughput.

They are not results, are never pooled with pilot runs and are never deleted.

**Lead ruling incorporated (2026-12-09, before this commit).**
* The default plan is approved: every arm to 1e6, wm_dreamer to 3e5.
* The wm_dreamer extension to 1e6 is NOT approved now. It is pre-declared as a conditional resumed segment (section 5).
* `ppo_icm` is added to 1e6 x 3 seeds on all 8 types, with the up-front caveats of section 3.
* Design facts 1 (no D-F primary outcome is reward-driven under `intake`) and 2 (E variants descriptive only) are
  accepted.
* Budget: about 30 CPU-h.

* Experiment id: `c6-gate7-dev-pilot-1`.
* Driver: `experiments/discovery/gate7/gate7_pilot.py`.
* Tests: `tests/test_gate7_pilot.py`.
* Raw data: `/workspace/crucible6-runs/g7/` (not in git).
* Compact results: `experiments/discovery/gate7/results/`.

The driver reuses the Phase 2 driver (`experiments/discovery/phase2/phase2_pilot.py`, loaded as a private module
copy) for:
* the harness subclass: run record, state file, retention, soft wall limit, resume;
* the learner constructors and version blocks of random, frozen, ppo, ppo_icm and wm_dreamer;
* the hierarchical-bootstrap helpers.

The Phase 2 evaluator could not be reused. Its rollout engine and attributed detector cover single-law v1 worlds
only, while D-F worlds have 1-4 laws and two of the types are v2 worlds. The new evaluator (section 7) is
family-agnostic and uses VecEnv's observation function.

## 1. Questions (RECOVERY_DIRECTIVE Gate 7: "Evaluate learner performance in those worlds")

1. Does any learner produce the primary functional outcome of a D-F type (a working artifact's function, a composite
   mechanism, the deepest opened law) more often than the chance controls on unseen worlds?
2. Does any learner learn at all in these worlds (declared return against its own initial weights)? Is what it learns
   transferable (held-out, novel, start cells moved) or tied to familiar layouts?
3. Which nodes of the opportunity graph (component laws, opened laws) do learners reach, compared with chance?
4. Does the one arm with an intrinsic drive (ppo_icm) differ from the reward-only arms on primary outcomes? If so, do
   its primary firings go through its own construction actions (the WAIT ablation)?
5. How much experience and compute did each arm use?

## 2. Families and types

All eight are WS-FAM's calibrated generators (D6-97, D6-98; docs/LEARNABILITY.md section 8). Generators are not
changed. Each type is trained and evaluated SEPARATELY: the profiles differ in observation and action layout, so no
single network can run all of them.

| type | profile (obs grid ch., vec, action ids) | laws (evaluator-side) | primary outcome (record detector) | random q per world-episode (WS-FAM, uniform, observed) |
|---|---|---|---|---|
| D-hearth | v1 (17, 33, 22) | law0 bed fuel B (exothermic, T_B); law1 high-temperature process X -> P (T_X reachable only in a lit bed of B placed with X) | law1 fires in a cell (the hearth's function) | 2.6e-5 |
| D-vessel | v2 (25, 47, 36) | law0 X -> P only in a cell of bond degree >= k_b (an agent-built bonded structure) | law0 fires in a cell (the vessel's function) | 2.3e-2 |
| E-catmix | v1 (17, 33, 22) | law0 catalysis X -> I; law1 mixing I + Y -> P | law1 fires in a cell (composite) | 1.9e-4 |
| E-heatmix | v1 (17, 33, 22) | law0 thermal X -> I; law1 mixing I + Y -> P | law1 fires in a cell (composite) | 4.1e-3 |
| E-ignheat | v1 (17, 33, 22) | law0 ignition (bed fuel); law1 thermal X -> P at the hearth threshold | law1 fires in a cell (composite = the hearth) | 0 (< 2.4e-4) |
| F-chain3 | v1r3 (17, 33, 22) | law0 -> law1 -> law2, each needing the previous law's product (thermal / catalysis / mixing drawn per world) | law2 fires in a cell (deepest law) | 2.7e-3 |
| F-hearth | v1k10r4 (21, 45, 30) | law0 bed fuel; law1 pre-empts law2 for agent REACT; law2 process (opened by the hearth invention); law3 I + Y -> P2 on law2's product | law3 fires in a cell (deepest law) | 0 (< 2.4e-4) |
| F-vessel | v2k10r3 (29, 59, 44) | law0 pre-empts law1 for agent REACT; law1 construction-gated (opened by the vessel invention); law2 I + Y -> P2 | law2 fires in a cell (deepest law) | 0 (< 2.4e-4) |

* **F-hearth and F-vessel are used only in their post-bypass-fix profiles** (D6-98 ruling 1: v1k10r4 and v2k10r3,
  pre-empting law of X). I checked before writing this:
  * WS-FAM's round-2 calibration (results/F-hearth.json, F-vessel.json, DEF-r4) has 4 / 3 laws.
  * Every random-play firing of the opened law is a cell firing, i.e. through the invention: F-hearth law2 2 of 2,
    F-vessel law1 315 of 315 (uniform).
  * The opened law's agent-REACT firings are 0 under random play.
  * LEARNABILITY 8.3.1 states the invention route is NECESSARY (REACT pre-empted, 30 embodied cases per world closed).

  The driver re-checks this on THIS pilot's worlds. A pool is refused unless every record's
  `opportunity_graph.embodied_bypass` is closed and its `check.ok` is true.
* **D4 admission holds in every world** (the primary outcome never occurs under WAIT-only or any sitter case). The
  driver refuses a pool in which any record lacks a passed `passive_check`.
* **E matched variants (c1 / c2 / a1 / a2) are not trained on.** The transfer comparison they serve (learners trained
  on the components, then the composite) is a curriculum condition (D6-101 ruling 4) and is out of scope and budget.
  The component-vs-composite comparison is DESCRIPTIVE only (lead ruling, 2026-12-09): the per-law firing rates
  (law0 = the component, law1 = the composite) inside the composite worlds, for every arm.
* Insulation, containment, storage and transport types do not exist (LEARNABILITY 8.4). They are NOT MEASURED.

## 3. Arms

Every arm sees the same v5 observation of the type's profile (env.observe), the same action ids, the same worlds, the
same declared signal (section 6) and the same number of parallel actors (32 world slots x 2 agents = 64). No arm
receives a family name, type, record, plan, opportunity graph, detector output or evaluator outcome.

| arm | adapter (v5) | learns | budget | seeds | notes |
|---|---|---|---|---|---|
| `random` | `learners.baselines.RandomLearner` | no | 1e6 | 0, 1, 2 | uniform over the profile's action ids |
| `frozen` | `learners.baselines.FrozenLearner(hp=L1_PPO)` | no | 1e6 | 0, 1, 2 | the PPO-RNN network at its random init (= `ppo`'s initial weights per seed) |
| `ppo` | `learners.ppo_adapter.RecurrentPPO(hp=L1_PPO)` | yes | 1e6 | 0, 1, 2 | the Phase 2 configuration (L1_PPO, no lr annealing, T = 64); reward-only |
| `ppo_icm` | `curiosity_adapter.make_curiosity_learner("ppo_icm", cfg, seed, L1_PPO)` | yes | 1e6 | 0, 1, 2 | the Phase 2 configuration unchanged (ICM defaults); the ONLY arm with an intrinsic drive (lead ruling, 2026-12-09) |
| `wm_dreamer` | `world_model_adapter.make_wm_learner("wm_dreamer", cfg, seed)` (PHASE2_HP) | yes | **3e5** | 0, 1, 2 | model-based; reward-only (no intrinsic bonus); budget section 5 |
| `wait` | `learners.baselines.ConstantLearner(action_id=WAIT)` | no | 1e6 | 0 | WAIT-only control. It is deterministic: the world dynamics take no policy randomness, so other seeds would be byte-identical; one seed, compared as a [1 x W] matrix |
| `sitter` | `gen.disc.idle.idle_checks` (evaluator-side, privileged walk on the reference simulator), on the `heldout` worlds | no | - | - | one agent walks to a hidden law's reactant / catalyst cell and WAITs on it or facing it, the other WAITs; up to 6 cells x 2 slots x 2 modes per world. Per world: the mean over reached cases (a per-episode rate) and "any case" (the D4 statistic) |
| CAM-baseline (adapter 6.0) | - | - | - | - | **NOT MEASURED in this round.** CPU: about 17 CPU-h per 1e6 transitions per seed (Phase 2), i.e. about 400 CPU-h for 8 types x 3 seeds |

Caveats stated up front:
* **Tuning.**
  * No arm was tuned on D-F.
  * `ppo` and `ppo_icm` use L1_PPO, tuned on L1 worlds; `ppo_icm` uses ICM defaults.
  * `wm_dreamer`'s PHASE2_HP was selected by WS-WM on development Family A intake worlds (docs/WM_LEARNERS.md 3).
    That is a different family, but the same signal. It is the only arm with any tuning on this signal, so arm
    rankings carry that asymmetry.
* **ppo_icm and passive firings.** The Phase 2 review (REV_PHASE2_PILOT item 9; D6-104) found that ppo_icm's
  A-thermal "caused" rate was passive body heat: it survived do(trigger actions := WAIT). Here, therefore:
  * every evaluation also runs the held-out worlds under the WAIT ablation of construction actions (section 7);
  * wherever any arm's primary outcome looks above the controls, its ablated rate is reported beside it (section 8).
  * The D-F primary outcomes are WORLD-level cell firings, and D4 admission guarantees none is produced by WAIT-only
    or a sitter. So a passive route would have to come from the arm's own non-construction behaviour (e.g. death
    drops of carried matter). The ablation tests that directly.
* **Budgets.**
  * `wm_dreamer` runs to 3e5, the others to 1e6.
  * The common comparison point for every learning arm is 3e5. 1e6 is reported for the arms that reach it.

## 4. Worlds and pools

Development seeds `gen.disc.dev_seeds(<type>, n, split, start=7000)`: public, never sealed.

Block 7000+ is fresh. The index blocks other workstreams used (FAM 0-63 for D-F; EXP, DX, STAT on Family A / A2:
0-2099, 3000-3199, 4000-4199, 5000-5399, 6000-6999, 32768-41999, 50000-50599, 60000-63999; my smoke block
9000-9099) are enumerated in code (`FOREIGN_BLOCKS`):
* for EVERY built registry family (A, A2, B, C, D, E, F base names) x every split (train, val, test-same,
  test-novel);
* together with every seed recorded as used in `/workspace/crucible6-runs/exp/phase2/pools/manifest.json` and
  `/workspace/crucible6-runs/fam/**/*.records.json`.

`pools` refuses to proceed if any requested or used seed of this pilot is in that set. It also checks every set of
every type pairwise disjoint (`env.pool.assert_disjoint` plus a whole-manifest check). The result, with the counts of
seeds checked and the files read, goes into `pools/manifest.json`.

| set | role | split | worlds per type | episodes per world | notes |
|---|---|---|---|---|---|
| `train` | training pool (VecEnv, shuffled order) | train | 40 | - | |
| `heldout` | **primary evaluation**: unseen seeds and layouts | test-same | 32 | 4 | |
| `novel` | novel mechanism structures (the other signature region) | test-novel | 16 | 2 | |
| `familiar` | familiar layouts | train (first 16) | 16 | 2 | |
| `familiar_moved` | the same 16 familiar worlds with the agents' START CELLS MOVED (D6-101 ruling 3) | train (first 16) | 16 | 2 | each agent to a distinct matter-free cell of the original connected region, new heading; deterministic per world |
| `heldout_ablated` | the held-out worlds under the WAIT ablation (section 7) | test-same | 32 | 4 | |

* Mechanism records live only in `/workspace/crucible6-runs/g7/evaluator/<type>/` (mode 0700, files 0600) and in
  evaluator objects.
* Pool files carry params, states, seeds and walk counts only.
* Every set's content sha256, pool-file sha256 and records sha256 are in the manifest. The evaluator refuses a set
  that differs from it.

## 5. Budgets and checkpoints

Budgets count cumulative ACTIVE agent transitions (benchmarks.step_accounting; dead and padded slots never count).
Checkpoint targets: 0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6 (wm_dreamer up to 3e5). A frozen evaluation runs at every
checkpoint.

Harness rule (as in Phase 2): a checkpoint is taken at the first chunk boundary at or above a target, with its exact
count recorded. One checkpoint serves every target reached in the same chunk. A chunk is 32 x 2 x 64 = 4,096
slot-steps, so 1e3 and 3e3 share one checkpoint at about 4,096 transitions, taken after the first update. The actual
completed budget of every run is recorded. A run that does not reach its budget is reported as censored.

* **Kept checkpoints:** targets 0, 1e5, 3e5, 1e6 and the final one. Others are deleted after their evaluation; their
  sha256 is in the run record.
* **Conditional wm_dreamer extension (pre-declared; NOT approved now).** wm_dreamer may be extended from 3e5 to 1e6
  only by a lead ruling made after the 3e5 results. If it runs:
  * it runs as `train --resume --max-transitions 1000000` on the same run, from the 3e5 checkpoint;
  * the environment restarts with fresh episodes, and the run record carries a resume segment;
  * `run_config.extra.extended_from = 300000`;
  * it is reported as a RESUMED SEGMENT, never as an uninterrupted 1e6 run.

  Nothing else about the arm changes.

## 6. The declared signal: `intake`, and what it rewards per type (D6-101 ruling 1 analogue)

`env.signals` mode `intake` (D6-22), for every arm, in training and evaluation:
* per agent and tick, the net chemical energy the world credited for the reaction the agent's OWN successful REACT
  applied, / 16;
* 0 otherwise.

It is the Phase 2 signal. Other modes (an energy price, an own-effect signal, curricula) are separate declared
conditions (D6-101 ruling 4) and are not used.

**No D-F primary outcome is reward-driven under `intake`.** Every primary outcome is a CELL firing, which credits
nobody. A reward-maximising learner has no incentive to produce it.

The rewarded events are side routes that bypass or consume the artifact:

| type | rewarded routes under `intake` (REACT on carried matter applies the lowest-index applicable law, v1; L14 in v2) | primary reward-driven? |
|---|---|---|
| D-hearth | REACT of carried bed fuel B (delta_e >= 32, i.e. >= 2.0 per event); REACT of carried X when its delta_e > 0 (it may be negative, down to -30) | **no** |
| D-vessel | REACT of carried X applies the vessel law WITHOUT the vessel (REACT ignores L15 conditions; delta_e >= 0): the bypass is the rewarded route | **no** |
| E-catmix | REACT of carried reactants of law0 / law1 when delta_e > 0 | **no** |
| E-heatmix | as E-catmix | **no** |
| E-ignheat | REACT of carried bed fuel (delta_e >= 32); REACT of carried X | **no** |
| F-chain3 | REACT of carried reactants of any law when delta_e > 0 (each law's reactant exists only after the previous law) | **no** |
| F-hearth | REACT of carried bed fuel (delta_e >= 32); REACT of carried X applies the PRE-EMPTING law1 (delta_e >= min(delta_e of law2, 0)), never the opened law | **no** |
| F-vessel | REACT of carried X applies the pre-empting law0, never the vessel law | **no** |

Consequences, fixed now:
* For `ppo`, `wm_dreamer` (reward-only) and the controls, every primary-outcome result is marked **objective-limited
  under the declared intake signal**. A failure is never reported as "cannot invent" or "cannot discover".
* Primary-outcome comparisons are interpretable as evidence about invention ONLY for `ppo_icm`, the one arm with a
  declared intrinsic drive (D6-101 ruling 1; lead ruling 2026-12-09).
* "Learns at all" (section 8) is measured on the declared return. That return is reachable by the rewarded side routes
  above, so learning can show there even when no artifact is built.

## 7. Frozen evaluation at every checkpoint (every arm, identically)

`Gate7Evaluator` in the driver; the harness calls it on the checkpoint bytes.

**The learner.**
* A FRESH learner is built from the checkpoint bytes and wrapped in `learners.interface.FrozenView`.
* It acts through its fused core's `policy_params` only.
* `knowledge_state()` must be byte-identical afterwards, else EvaluationViolation and the run fails.

**The episode engine (`episode_fn`).** It handles v1 and v2 worlds.
* Observation: VecEnv's (`env.observe` of `public_params`, with `cell_solid`; a test checks equality with VecEnv's
  reset observation).
* Step: `jaxb.batch_step`.
* Each world copy starts from its initial state and runs 256 ticks. Agents that die stay dead; there is no reset.
* The policy receives only the observation and a `first` flag.
* Action-sampling key streams are fixed per (type, set, arm, seed), the same at every checkpoint (common random
  numbers).

**WAIT ablation (`heldout_ablated`).** The body executes WAIT whenever the policy chooses a construction action:
* APPLY_HEAT;
* RELEASE(k) for every species;
* in v2 worlds, ATTACH(rel), PUSH and ACTIVATE.

Every other action (moves, turns, GRASP, REACT, EMIT) is executed. This is the D-F analogue of Family A's
do(trigger actions := WAIT): with construction blocked, a remaining primary firing is not the agent's own building.

**Evaluator-side metrics** (per world-episode, then per world as the mean over its E episodes, then the mean over
worlds):
* `primary`: the record's detector reaction fired in a cell at least once (world level; agents are the only cause:
  D1 closed without agents, D4 not passive under WAIT-only / sitter). Also `primary_ticks` and `first_primary_tick`.
* `law<r>_cell`, `law<r>_agent` for every law r: it fired in a cell / was applied by an agent's REACT at least once.
  These are the opportunity-graph and component nodes.
* `opened` (types whose record has an opportunity graph: E and F): the number of law nodes NOT accessible at the
  start that manifested (cell or REACT).
* Per agent-episode, averaged over the agents alive at the start:
  * `return`: declared intake return;
  * `ep_len`: ticks alive;
  * `react_ok`, `react_tries`.

**Accounting of evaluation.** Evaluation transitions and ticks are counted separately and are never experience.

**Controls.**
* random (the comparator of every screen) and WAIT-only (arm `wait`), on the same worlds through the same engine.
* The sitter (evaluator-side), on the same worlds.
* WS-FAM's random q (section 2), reported beside them.

## 8. Measures and criteria (development; fixed before any run, never changed after seeing results)

**Statistics.**
* Per (seed, world) cells.
* Hierarchical bootstrap (`evalx.l1a2.hierarchical_replicates` via the Phase 2 helpers): worlds resampled with one
  draw shared by the arms compared, seeds resampled per arm.
* 2,000 replicates, percentile CI95.
* With 3 seeds the bootstrap sees about 2/3 of the seed variance (REV_PHASE2_PILOT 3), so every CI is somewhat too
  narrow.

Per type, per arm, at every checkpoint (familiar / held-out / novel / start-moved side by side; never a
training-pool gain alone, D6-101 ruling 3):
1. **Primary-outcome rate on `heldout`** against random, WAIT-only and the sitter on the same worlds (CI over seeds x
   worlds), plus return, ep_len and every per-law rate.
2. **Screen** (per arm, type and checkpoint): held-out primary minus random's on the same worlds, CI95 lower
   bound > 0.05 (the D3 margin). The binding control is the strongest one. By D4, WAIT-only and the sitter are 0 on
   the primary in every admitted world, so random is the binding control unless its rate is 0.
3. **Learns at all** (per learning arm, at its final checkpoint): on `heldout`, the paired difference (final minus the
   same seed's initial checkpoint, per world) of mean declared return has CI95 lower bound > 0 AND every seed's mean
   difference > 0. The same difference for `primary` and `ep_len` is reported, not gating.
4. **Frozen-evaluation upper bounds** (per arm and type at the final checkpoint): the CI95 upper bound of held-out
   primary minus random, and of return minus random. These are the main negative evidence (REV_PHASE2_PILOT 4).
5. **Generalisation** (per arm and checkpoint, return and primary):
   * heldout minus familiar (different worlds);
   * novel minus heldout;
   * familiar_moved minus familiar (the same worlds, paired: start cells moved).
6. **WAIT ablation** (every arm and checkpoint): held-out primary unablated vs ablated (paired drop with CI), and
   ablated minus random.

   Wherever an arm's held-out primary point estimate exceeds random's by more than 0.05, or the screen passes, the
   ablated rate is reported beside it. An outcome whose ablated rate stays above random by the margin is NOT
   attributed to the arm's construction.
7. **Power: the smallest effect detectable at this design.** Simulated with the pilot's own estimator
   (`gate7_pilot.py power`, results/power.json; W = 32, E = 4, S = 3, 200 simulations per point). The MDE at power
   >= 0.8 is in section 8.1, computed and committed with this protocol before any run.
8. **Single passes and multiplicity.** About 7 checkpoints x 8 types x 5 arms x several metrics are looked at; no
   family-wise correction is applied.
   * Any criterion that passes at an intermediate checkpoint but not at the final one is labelled "single pass at
     S = 3 among 7 looks".
   * Nothing here is confirmatory.
9. **Transitions to measurable competence**: the first checkpoint interval (after, by] at which the screen passes.
   Right-censored at the last checkpoint when it never passes.
10. Negative results are reported plainly; zero positive screens is an acceptable result.

### 8.1 Power at this design (computed before any run; results/power.json)

Computed at 704b277b1 (2026-12-09 12:22Z): `gate7_pilot.py power --n-sims 400` (results/power.json). The design
is the held-out primary rate at W = 32 worlds, E = 4 episodes per world and S = 3 seeds, against random on the same
worlds. Each probability is over 400 simulations of the pilot's own estimator (Phase 2 `boot_diff`, 2,000 resamples).

The scenarios:
* **homogeneous**: every world and seed of the learner at q0 + delta;
* **heterogeneous**: world rates Beta with mean q0 + delta and concentration 2, seed multipliers 0.5 / 1.0 / 1.5;
* the random arm at q0 in every world.

q0 = 0 covers every type but D-vessel (WS-FAM's random rates are <= 4e-3; E-heatmix and F-chain3 are about 3-4e-3).
q0 = 0.025 covers D-vessel (2.3e-2).

| q0 | scenario | MDE: CI95 lo > 0 | MDE: screen, CI95 lo > 0.05 | detection probability of the screen at delta = 0.10 / 0.15 / 0.20 |
|---|---|---|---|---|
| 0 | homogeneous | 0.05 | 0.125 | 0.67 / 1.00 / 1.00 |
| 0 | heterogeneous | 0.075 | 0.20 | 0.12 / 0.56 / 0.93 |
| 0.025 | homogeneous | 0.075 | 0.15 | 0.35 / 0.98 / 1.00 |
| 0.025 | heterogeneous | 0.125 | 0.25 | 0.06 / 0.37 / 0.73 |

MDE = the smallest delta on the grid 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3 with detection
probability >= 0.8.

Reading, fixed now:
* The screen detects primary-outcome excesses over random of about 0.125-0.25 with power 0.8, depending on how
  uneven the effect is over worlds and seeds.
* Any excess above about 0.05-0.125 shows in the CI lower bound > 0.
* A null screen therefore excludes only large effects. The frozen-evaluation CI95 upper bounds (section 8, item 4)
  are reported as the direct bound on what was not learned.
* For the familiar / novel / start-moved sets (16 worlds, 2 episodes) the resolution is coarser. No separate MDE is
  computed; their CIs are reported.

## 9. Accounting (RECOVERY_DIRECTIVE section 14)

Per run, from the harness ledger and compute meter:
* experience: active agent transitions, inactive slot-steps, environment ticks, episodes;
* evaluation transitions and ticks (separate);
* gradient updates; replayed transitions (PPO: (epochs - 1) x n); imagined transitions (wm_dreamer's own counter);
* compute: CPU-seconds (process and children), wall-clock, peak RSS;
* FLOPs: training and inference (XLA cost analysis, or the core's exact counters); planning FLOPs;
* parameter count;
* prior experience (none) and pretraining (none).

The report gives these per run (per seed) and per arm. Pool generation, sitter controls and summarising are measured
separately and reported as setup compute.

Planned total: about 28-30 CPU-h, from the smoke throughputs at 2 XLA threads (2-2.6 CPU used per process):
* PPO: 2.8k / 2.6k / 2.0k active transitions/s (v1 / v1k10 / v2);
* ppo_icm: 2.4k (v1) / 1.65k (v2);
* wm_dreamer: 0.9k / 0.78k;
* random on v2: 7.2k.

The lead approved about 30 CPU-h. If the measured total heads above it, the lead is told before more is run.

## 10. Records and paths (stable; the Observatory reads them)

* **Run records** (crucible6.run_record v2, hash-chained, append-only):
  `/workspace/crucible6-runs/g7/runs/<arm>-<type>-s<seed>/run_record.jsonl`, in the Phase 2 telemetry schema.
  * run_start: phase development, condition = arm, experiment_id, world_distribution with `family` = the type,
    track A, discovery_protocol true, source commit, learner and version, `run_config.extra` (arm, family, protocol,
    env, CPU affinity).
  * The training `world_id` is `gate7/train/<pool content sha[:12]>` and never names the family. It travels into
    the learner's checkpoint meta (its experience ledger); a test checks that no checkpoint carries a family, type,
    role or record word.
  * Record types: checkpoint, evaluation (kind competence; metrics nested `metrics.sets.<set>.overall`,
    `metrics.headline`; per_world `<set>|<alias>` with `mtype` = the type), progress, failure, resume, run_end.
* **State file per run:** `runs/<run_id>/state.json` (status, counters, checkpoints, exact resume command).
* **Checkpoints:** `runs/<run_id>/checkpoints/ckpt-<n>.v5.msgpack` (retention as in section 5).
* **Sitter controls:** `/workspace/crucible6-runs/g7/controls/sitter-<type>.json` (evaluator-side).
* **Compact results:** `experiments/discovery/gate7/results/` (summary.json, tables.md, power.json, pools.json),
  under 2 MB.

## 11. Run management

* **CPUs.** Lane 28-29,84-85 only, with `taskset -c 28-29,84-85` OUTSIDE every wrapper (`taskset ... bash
  chain.sh`, `taskset ... timeout ...`). Two sub-lanes run in parallel: 28,84 and 29,85.
* **Environment.** `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`, `OMP_NUM_THREADS=1`, `MKL_DYNAMIC=FALSE`, XLA
  intra-op threads 2.
* **One process per run** (C6-TEST-2: each run is its own Python process, so XLA memory maps never accumulate across
  runs).
* **Source.** Every run records its source commit. Runs start only from a clean worktree (checked by the chain script
  before each launch).
* **Order** (both sub-lanes draw from one ordered queue):
  1. pools;
  2. sitter controls;
  3. random, wait, frozen (all types);
  4. ppo;
  5. ppo_icm;
  6. wm_dreamer;
  7. summarize.
* **Resume.** Every run is resumable from its latest checkpoint (`train ... --resume`). A failed or killed run is
  resumed, never restarted under the same id.
* **Disk.** The run tree stays under 3 GB; free disk is kept >= 15 GB, checked before each launch.

## 12. Status of the results

DEVELOPMENT and DESCRIPTIVE. No sealed worlds, no registry entry, no verifier. The words "discovery", "verified" and
"invention by the learner" are not used for any outcome of this pilot. A primary outcome produced above chance is
reported as "a primary-outcome rate above the controls (unverified)", with its ablation, generalisation and power
context.

## 13. Verifier gap: what a D3-style verifier for D-F would need (for the lead to assign)

The Family A D3 verifier (`disc_verifier.DiscVerifier`, DISC_D3 v1/v2) cannot score D-F claims:
* its attributed detector handles single-law worlds;
* its rollout engine handles v1 worlds;
* its interventions are Family A's (trigger actions per type, cause-species knockout, role twin).

A D-F verifier would need the following.

1. **Detection and attribution.**
   * Multi-law cell-firing location with co-firing sets (`gen.disc.detect.fired_cells` has the rule; it needs a
     jax/batched, per-agent form).
   * A v2 rollout engine (the gate7 engine is one, without per-agent attribution).
   * Attribution of a firing to the agent whose own construction made it: the DISC_D3 v2 idea extended from "heated
     that cell" to "placed the matter / heated / bonded the structure in that cell within k ticks".
2. **Per-type interventions.**
   * D-hearth, E-ignheat, F-hearth:
     * do(construction := WAIT) on RELEASE and APPLY_HEAT separately;
     * artifact removal at the learner's own construction checkpoint: remove the placed bed fuel, the D6-21 `placed`
       mode with K matched loose-matter placebos;
     * do(bed fuel knocked out).
   * D-vessel, F-vessel:
     * do(ATTACH := WAIT);
     * unbond the learner-built structure (the D6-21 `unbond` mode) vs matched placebo unbonds;
     * glue-species knockout.
   * E-catmix / E-heatmix:
     * component ablations: law0 made inert (a1-style) and law1 made inert (c1-style, matched variant worlds);
     * the composite rate under each, which establishes the causal dependency on both mechanisms.
   * F-chain3: per-link knockouts (law k made inert), and the opened-node trace under each.
3. **Controls per claim.**
   * random, WAIT-only, the sitter (all D4-silent by admission);
   * the arm's own initial weights;
   * the contingency-shuffled replay of its own actions;
   * F types: the matched step-skipping controls already in each record (`controls.skip_step`).
4. **The F opportunity graphs as a claim structure.** A claim would be "node n opened by the agent's own change".
   * It would be scored with `chains.trace_opportunities` on the learner's evaluation trajectories.
   * Ordering requirement: preconditions present before manifestation, along the graph's edges.
   * Invention nodes would be verified by the D6-21 removal + placebo test run at the learner's construction
     checkpoint, not the privileged plan's.
   * The distinction "existing hidden law discovered" vs "functional arrangement invented" (`discovery_kinds` in
     the record) would be a separate claim type.
5. **Calibration before use.**
   * Scripted positives built from the privileged plans at reduced success probability (p50 / p30 / p15, as WS-DX's
     Family A calibration did).
   * The known negatives (random, frozen, WAIT-only, sitter).
   * Adversaries: a policy that hits the rewarded bypass (REACT of carried X in D-vessel), a passive-death-drop
     policy, and a role-twin leak test.
   * FPR, FNR and MDE on fresh blocks disjoint from this pilot's (7000+).
   * A DECISION_LOG entry declaring the rule (DISC_DF v1) and its sha before any scoring.

## 14. Out of scope

* hyperparameter tuning; sealed worlds; any confirmatory claim;
* CAM (section 3); the E transfer / curriculum condition;
* signals other than `intake`;
* a D-F verifier (section 13);
* any change to WS-FAM's generators or to the Phase 2 driver.

## Amendment A (2026-12-09, before any training run): seeds that collide with other workstreams' blocks

**What happened.** The first `pools` build (12:24-13:00Z, from 6bd739292) generated every set. Its final check then
refused the pools, as section 4 says it must. Two requested seeds of this pilot were integer-equal to seeds in the
foreign set:
* E-catmix `novel`, index 7005: seed 739121057, also A2-catalysis / val index 3158 (inside block 3000-3199);
* E-heatmix `novel`, index 7014: seed 38791051, also E-heatmix / val index 40284 (inside block 32768-41999).

These are 31-bit hash collisions between different (family, split, index) inputs. They are expected at this scale:
about 2.0 million foreign seeds x about 700 of mine / 2^31, i.e. about 0.7 expected. No learner had run on any pool.

**Rule (declared here, applied before any run).**
* The requested seeds of a set are the first n development seeds of its block, in index order, SKIPPING every seed
  in the foreign set (requested or recorded used). The next index fills the gap.
* If a world's admission walk uses a foreign seed, its requested seed is added to
  `pools/excluded_requested.json` and the set is rebuilt with the same rule.
* A cached set whose requested seeds differ from the rule's is moved, unused, to
  `/workspace/crucible6-runs/g7/superseded/<utc>/` (never deleted) and rebuilt.
* The manifest records every replaced set (`replaced_sets`) and walk exclusion (`excluded_requested_by_walk`).
* The final refusal check of section 4 is unchanged.

Effect here: `E-catmix/novel` and `E-heatmix/novel` each lose one seed and gain index 7016 of their block. Every
other set is unchanged. Nothing else in this protocol changes.
