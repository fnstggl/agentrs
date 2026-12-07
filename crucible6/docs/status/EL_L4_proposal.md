# L4 proposal: transfer of acquired knowledge to novel configurations (workstream EL, 2026-12-07; branch c6/el7)

**Status: PROPOSAL.**
* Nothing is registered or run for evidence.
* The development-pilot gate (section 6) is FROZEN in this commit, before any pilot runs.
* Development pilots are development data only and are capped at 15 CPU-h. Lanes: 28-39 and 80-91, under taskset.

L4 (MASTER_SPEC): "An agent transfers acquired knowledge to novel configurations."

## 1. Claim

**One sentence.** A recurrent PPO learner pretrained from random initialisation with the L1-C recipe beats an
identical learner trained from random initialisation, when both get identical target-side compute and
hyperparameters, on sealed worlds of a configuration it never saw. The configuration is curriculum level 1: the
default generator configuration with sparse deposits and no abundance guarantee. The L1-C recipe is level-0 worlds,
the declared `intake` resource signal and 50M agent-steps. The pretrained learner must also beat the same
pretraining with its learned structure destroyed (permuted weights).

**Scope.**
* A resource signal (`intake`), not observation-only learning.
* Track A, with no pretrained parts from outside crucible6. Track D is excluded.
* One declared target axis: resource density and abundance (the curriculum-level axis). Further axes are reported,
  not claimed (section 3).

**What it would establish.** Knowledge acquired on level-0 worlds, i.e. the learned observation-to-action mapping
for finding, grasping and reacting matter, makes learning on a held-out configuration faster or better than learning
from scratch. This is beyond what generic effects of having been trained provide.

**What it would not establish:**
* transfer across chemistry structure, observation or action interfaces, or agent counts, unless those secondary
  axes are separately registered;
* zero-shot competence, which is reported (section 5);
* that the transferred content is "chemistry knowledge" rather than a behavioural skill (grasp what is in reach,
  then react). The controls rule out incidental weight statistics, not every reading of "knowledge".

## 2. Source

* **Recipe = L1-C exactly:**
  * `ladder.level_cfg(0)`;
  * the 1,024-world level-0 training pool (content d2e87943…);
  * PPORNN with l1_common.PPO, intake, 50M agent-steps, 4 devices.
* **Development pilots:** the registered L1-C learners of seeds 0 and 2 (`/workspace/crucible6-runs/l1c/run-A`).
* **Evidence:** sources retrained fresh from an unused learner-seed block, 20-24. They are absent from the registry,
  the L1, M3 and L3 protocols, and every run directory scanned for D6-68 (which found only 0-4, M3 s0/s1, 12,000+
  and 19,000+). I re-check before registration.
  * The reason is the same as D6-68 (c): the pilots tune on L1-C seeds 0 and 2.

## 3. Targets: novel configurations, held out by construction

* **Interface fixed.** Every target keeps the declared observation (`env.observe` v1: 7x7x17 grid, 33-vector) and
  action interface (22 ids). Only the world configuration and selection change.
* **Primary target: curriculum level 1** (`ladder.level_cfg(1)` = the default WorldConfig, deposit_fraction 0.10,
  deposit_max 12; a single-species option exists, with no abundance guarantee near agents).
  * **Held out by construction.** Every target world is generated under a generator configuration the source never
    saw: deposit density 0.10 / 12, against the source's 0.35 / 24. The source's selection rule (>= 2 option cells
    within radius 4 of every agent) is not applied.
  * The target training and evaluation pools are drawn from `ladder.train_seeds(1, .)` = 4,000,000+ and from salted
    seeds. They are disjoint from the source's 3,000,000+ seeds and generated under a different configuration.
  * **Why this is not in-distribution generalisation.** L1-C's sealed worlds were unseen worlds of the source
    distribution: same config, same selection. Here the world distribution itself changes on a declared axis.
    Deposit cells are 3.5 times rarer and at most half as rich, so the source's level-0 policy, which works because fuel is always beside
    the agent, meets situations it was never trained in.
  * Fresh learners do not learn at the default distribution (level 3, intake, 15M: -0.12 net chem; EL_intake). Level
    1 sits between level 0 and level 3.
* **Secondary axes, reported zero-shot only in the pilots and not claimed:**
  * **Level 2:** every option needs >= 2 distinct species. This is structurally novel chemistry: by the level-0
    predicate, the source always had a single-species option.
  * **Level 3:** the default distribution.
  * **Excluded, with reasons:**
    * E6's OOD chemistry (v2 law conditions, or K=10) changes the observation interface: v2 channels, or K matter
      channels.
    * More agents keeps the interface, but it is a weak axis; deferred.

## 4. Arms (target side identical: hyperparameters, budget B_t, target pool, seeds, evaluation)

| arm | initial parameters | target training |
|---|---|---|
| **PT-FT** | the source's final parameters | intake on the level-1 training pool, fresh Adam, lr 3e-4 annealed over B_t, l1_common.PPO |
| **SCRATCH** | the source's OWN random initialisation (PPORNN seed s, `L.init()`): the pair differs only by pretraining | same |
| **PERM-FT** (control) | the source's final parameters with every parameter tensor's entries permuted (seeded) | same |
| zero-shot PT | source parameters, no target training | none (reported) |
| zero-shot PERM | permuted parameters, no target training | none (reported) |
| frozen | the random initialisation, never trained (= SCRATCH at budget 0) | none |
| random | uniform policy | none |
| WAIT-only | deterministic | none |

* **PERM-FT** keeps every tensor's exact weight distribution (mean, variance, norm, extremes) but destroys learned
  structure. It separates acquired knowledge from incidental effects of pretraining on weight statistics, such as
  scale, saturation and effective learning rate.
* **Evidence: proposed additional control SHUF-FT (reported; gating if the lead wants).** A source trained with the
  same recipe on SHUFFLED feedback, i.e. the intake reward of each rollout batch permuted across agents and time.
  It has the same experience volume and optimiser history but no contingency. Cost: 5 more source trainings.
* **Negative transfer** (PT-FT below SCRATCH, CI upper bound < 0) is a valid outcome and is reported as such.

## 5. Metric

* Net chemical energy per agent-episode (`ep_chem_net`, the L1-A2 / L1-C attribution) on target-configuration
  evaluation worlds; each agent's first episode; 2 policy-sampling episodes per world.
* Main read: at the fixed target budget B_t.
* AUC (mean over evaluation checkpoints) and survival: reported.
* Zero-shot (PT vs frozen, random, WAIT-only, PERM): reported. I propose it NOT gate. Zero-shot gains can reflect
  generic behaviour priors (e.g. "react often") rather than knowledge, and the FT comparison with PERM-FT is the
  cleaner test. It is reported with CIs, so a reviewer can weigh it.
* Statistics:
  * evidence: hierarchical bootstrap over learner seeds x sealed target worlds (`evalx.l1a2.hierarchical_replicates`);
  * pilots: a world-level bootstrap per seed.

## 6. Development-pilot gate (FROZEN in this commit, before any pilot runs)

**Setup.**
* Target: level 1. Training pool: 1,024 level-1 worlds (`ladder_pools.pools(1, n_train=1024)`). Evaluation: the
  64-world level-1 PILOT validation pool (`ladder.validation_seeds(1, .)`, top bit set, never sealed).
* Sources: L1-C seeds 0 and 2.
* B_t = 5M agent-steps; 4 devices x 2 threads, 8 CPUs per run.
* Evaluations at 0 (zero-shot), 2.5M and 5M.

**PASS iff, for BOTH development seeds, at B_t = 5M:**
* (a) PT-FT - SCRATCH >= +10 net chem per agent-episode, with the world-level bootstrap 95% CI lower bound > 0;
* (b) PT-FT - PERM-FT >= +10, with CI lower bound > 0.

Otherwise FAIL: no L4 registration from this design, and a documented development result.

**Rationale for the margin.** The L1 margin was 25 at level 0, where trained learners reach 86. Fresh level-0
learners reach about 15-40 at 3-6M steps. A +10 advantage at 5M is a modest but real head start. It is about 0.4
of the L1 margin.

**Reported, never gating:**
* zero-shot at levels 1, 2 and 3 for PT, PERM, frozen, random and WAIT-only (levels 2 and 3 on their pilot
  validation pools);
* AUC; survival;
* negative transfer flags;
* every configuration tried.

**Fixed now.** B_t, the margin, the evaluation points and the arms. Nothing is tuned after seeing pilot data. If the
gate fails, there is no second pilot without a new proposal.

**CPU plan:**

| item | CPU-h |
|---|---|
| 6 fine-tune runs, about 1.2 + 0.4 eval each | about 9.6 |
| level-1 training pool build | about 1 |
| zero-shot evaluations at levels 1-3 | about 1 |
| **total** | **about 12** (cap 15) |

## 7. Evidence design (if the gate passes; the lead registers)

* Sources: 5 seeds (20-24), L1-C recipe, fresh; about 12 CPU-h each on 8 CPUs, 60 CPU-h in all.
* Target arms: PT-FT, SCRATCH and PERM-FT x 5 seeds x B_t = 5M; about 1.2 CPU-h each, about 18 CPU-h.
  SHUF-FT would add 5 sources (about 60) plus 5 fine-tunes (about 6).
* Target training pool: 1,024 level-1 worlds, content-hashed at registration.
* Sealed target set: 128 level-1 worlds from a fresh salt minted after training, as L1-C. It is disjoint from the
  pilot validation pool and from every training pool.
* Criteria (proposed):
  * PT-FT - SCRATCH > m and PT-FT - PERM-FT > m, with hierarchical CI95 lower bound > m and Holm p < 0.05;
  * >= 4 of 5 seeds individually positive vs SCRATCH;
  * m fixed from the pilots' effect and variance (MDE80 computed before registration);
  * validity checks as L1-C.
* Total: about 81 CPU-h without SHUF, about 147 with.

## 8. Failure modes and what a FAIL would mean

* **No learning at the target for either arm** (both near 0 within B_t, as at level 3). Then the design cannot
  detect transfer, and FAIL says nothing about transfer.
* **SCRATCH catches up within B_t.** There is no advantage at a fixed budget, although AUC may show a jump-start.
  The gate reads the fixed budget, so this FAILs. AUC is reported.
* **PERM-FT matches PT-FT.** The advantage is incidental (weight statistics), not knowledge, so the gate FAILs.
* **Negative transfer.** The level-0 policy of "react on whatever is adjacent" may mislead where fuel is sparse.
* **What a FAIL would mean:** this source recipe at this target budget does not give a measurable transfer
  advantage. It would not show that transfer is impossible.

## 9. Lessons carried over (L3, L1-V)

* Freeze readings and gates before data; report every configuration.
* Check that a positive effect is not a trivial policy: WAIT-only and random are reported.
* Separate information from learner capability. The L1-V forager shows level-0 information is obtainable from
  observation. Level 1 carries the same kind of information (single-species options), only sparser.
* The pilot script writes SHA256SUMS after the final log line.

## 10. Development pilots: result. Gate: **PASS** (development data only)

**Setup.**
* Gate frozen at 1a1cfc7ce (22:12Z). The first pilot process started at 22:13Z.
* Script: `scripts/l4_pilot.py`. Gate computation: `scripts/l4_gate.py`.
* Target training pool: 1,024 level-1 worlds, seeds 4,000,004-4,002,011, content sha256 e43da3c6….
* Pilot validation pool: 64 level-1 worlds, content cdc516e9….
* B_t = 5.24M agent-steps (320 updates x 16,384: 5M rounded up to whole chunks).
* Evaluations at 0, 2.62M and 5.24M, 2 episodes, first episodes.
* Raw outputs: `/workspace/crucible6-runs/l4-dev/`, with per-run SHA256SUMS written after the final log line; all
  verify. Small copies: `evidence/raw/L4-dev-20261207/`.
* Archive: pre-release `c6-l4-dev-evidence-20261207` (target 5a395816b), asset `c6-l4-dev-raw-20261207.tar.zst`
  (18,967,855 bytes, 61 entries, sha256 80c59e73…). The download was re-verified.

**Every configuration** (net chemical energy per agent-episode on the level-1 pilot validation pool):

| arm | seed | 0 (zero-shot) | 2.62M | 5.24M | survival at 5.24M | AUC (mean of 3 evals) |
|---|---|---|---|---|---|---|
| PT-FT | 0 | 7.86 | 27.55 | **47.18** | 153.5 | 27.53 |
| SCRATCH | 0 | -0.44 | -0.58 | **-0.40** | 129.3 | -0.48 |
| PERM-FT | 0 | -0.69 | 0.79 | **1.89** | 128.9 | 0.66 |
| PT-FT | 2 | 21.52 | 41.79 | **46.70** | 157.5 | 36.67 |
| SCRATCH | 2 | -0.40 | -0.36 | **0.01** | 122.6 | -0.25 |
| PERM-FT | 2 | -0.37 | 0.61 | **2.32** | 137.1 | 0.86 |

**Frozen gate** (paired world-level bootstrap, 10,000 resamples; `l4-dev/gate.json`):

| seed | PT-FT - SCRATCH [CI95] | PT-FT - PERM-FT [CI95] | pass |
|---|---|---|---|
| 0 | **+47.6** [+25.9, +75.6] | **+45.3** [+24.6, +73.4] | yes |
| 2 | **+46.7** [+29.3, +65.4] | **+44.4** [+28.2, +62.5] | yes |

* Every comparison is >= +10 with CI lower bound > 0, in both seeds: **PASS**.
* No negative transfer.

**Zero-shot (reported, not gating).** Net chem per agent-episode on each level's pilot validation pool; survival in
brackets.

| level | PT s0 | PT s2 | PERM s0 / s2 | frozen s0 / s2 | random | WAIT-only |
|---|---|---|---|---|---|---|
| 1 | 7.86 (137) | 21.52 (145) | -0.69 / -0.37 | -0.44 / -0.40 | -0.23 | 0 (300) |
| 2 | 3.35 (136) | 5.29 (137) | -0.41 / -0.75 | -0.55 / -0.61 | -0.19 | 0 (300) |
| 3 | 7.44 (137) | 13.85 (141) | -0.98 / +0.01 | -0.01 / -0.08 | -0.15 | 0 (300) |

**Reading.**
* The level-0 sources carry what they acquired to level-1 worlds: at budget 0 they already beat every control.
  Fine-tuning on level 1 multiplies it (8-22 -> 47).
* SCRATCH learns nothing at level 1 within 5.24M. That matches fresh learners at level 3, which learn nothing in 15M
  (EL_intake).
* Permuting the source's weights removes the effect entirely (PERM 1.9-2.3). So the advantage is in the learned
  structure, not in the weight statistics.
* The sources also transfer zero-shot to level 2 (structurally novel: every option needs >= 2 species) and level 3.
  The effects are smaller, and are reported, not claimed.
* **Caveats.**
  * Survival stays below WAIT-only. This is an intake result, not viability (L1-V is OPEN).
  * The gains are concentrated: 22-23% of PT-FT agent-episodes are positive at 5.24M, and the per-world SD of the
    paired delta is 74-103.
  * Only 2 seeds.

**CPU** (wall x 8 CPUs, upper bounds):

| item | CPU-h |
|---|---|
| pools | 0.85 |
| zero-shot | 1.01 |
| fine-tunes (6 runs) | 1.21 + 1.05 + 1.30 + 1.46 + 1.26 + 1.30 = 7.58 |
| **total** | **about 9.4** (cap 15) |

* There was a 15-second overlap of the zero-shot tail and PERM-FT s0 on 36-39 / 88-91.
* Lanes 28-39 and 80-91.

## 11. Draft frozen procedure section (for the lead's registration; not registered)

**L4-T (suggested id `L4-T-L0toL1-ppo_rnn-intake-v1`).** Transfer of a level-0 intake learner to level-1
configurations.

* **Sources.** Learner seeds 20-24, unused (re-checked at registration). The L1-C recipe exactly:
  * `l1_run.py --train-only --level 0 --mode intake --level-train-worlds 1024 --agent-steps 50000000 --devices 4`;
  * l1_common.PPO; level-0 training pool content d2e87943….
  * Training-time checkpoints are hashed. SHA256SUMS digests are committed before any target run.
* **Target.**
  * Curriculum level 1 (`ladder.level_cfg(1)`, level-1 predicate).
  * Training pool: 1,024 worlds, seeds `ladder.train_seeds(1, .)`, content e43da3c6….
  * Observation and action interface unchanged.
* **Arms (gating), each 5 seeds, identical target side:**
  * intake on the level-1 training pool, B_t = 5.24M agent-steps (320 updates);
  * fresh Adam, lr 3e-4 annealed over B_t, l1_common.PPO, 4 devices.

  | arm | initial parameters |
  |---|---|
  | PT-FT | source final parameters |
  | SCRATCH | the source's own initialisation, asserted equal |
  | PERM-FT | the source's parameters with every tensor permuted, seeded 70,000 + 100 x seed + leaf index |

* **Reported, not gating:**
  * zero-shot PT / PERM / frozen / random / WAIT-only on the sealed set;
  * AUC over 3 evaluation points;
  * survival;
  * SHUF-FT, if the lead adds it: sources trained on intake feedback permuted across agents and time within each
    rollout batch.
* **Sealed target set.**
  * 128 level-1 worlds from a fresh 256-bit salt, minted by the evaluator procedure after every target run has
    ended (as L1-C).
  * Level-1 selection is applied to salt-derived candidates. The set is stored only under
    /root/.crucible6_sealed/l4/.
  * Disjoint from every training pool (top bit) and from the level-1 pilot validation pool (checked).
* **Metric.** Net chemical energy per agent-episode at B_t: each agent's first episode, 2 policy-sampling episodes
  per world. The attribution and validity checks are L1-C's.
* **Statistics.** Hierarchical bootstrap over learner seeds x sealed worlds (`evalx.l1a2.hierarchical_replicates`,
  10,000 resamples, a new stream). Holm over the 2 tests.
* **PASS iff all of:**
  * PT-FT - SCRATCH > 15 and PT-FT - PERM-FT > 15, each with CI95 lower bound > 15 and Holm p < 0.05;
  * >= 4 of 5 seeds individually positive vs SCRATCH;
  * every validity check passes.

  Margin 15 is about a third of the pilot effect. MDE80 is about 15 + 2.8 x SE, about 30, from the pilots'
  per-world SD (74-103) with 128 worlds x 5 seeds.
* **FAIL** otherwise. **Negative transfer** (CI upper bound < 0 vs SCRATCH) is reported as such.
* **Does not establish:**
  * transfer across chemistry structure (level 2 and 3 are only reported zero-shot);
  * transfer across interfaces or agent counts;
  * viability;
  * observation-only learning.
* **Code to build before registration:**
  * a registered target runner with `--train-only` and checkpoints (the pilot's `finetune` path plus l1_run's
    checkpointing);
  * a sealed-set scorer modelled on `l1c_score.py`.
* **Cost (8-CPU lanes, measured):**

  | item | CPU-h |
  |---|---|
  | sources (5 x about 12) | about 60 |
  | target fine-tunes (15 x about 1.3) | about 20 |
  | zero-shot, sealed evaluation, sealing | about 4 |
  | **total** | **about 84** (about 150 with SHUF-FT) |

## 12. Relation to contract v4 section 7.4 (L4)

* Contract v4 section 7.4 frames L4 on M4 mechanism families. It trains on part A (SAME) and tests on NOVEL-PARAM,
  NOVEL-COMBO, NOVEL-SKELETON and OOD-SIZE, "plus non-mechanism shifts declared per experiment".
* The source you required (the L1-C recipe) lives in v1 worlds, which have no M4 mechanisms. This proposal is
  therefore one **declared non-mechanism shift**: resource density and abundance (curriculum level 0 -> 1).
* An L4 on M4 mechanism splits (NOVEL-SKELETON, the strongest claim) needs a mechanism-family source learner first.
  That is a separate, later proposal, tied to L2 (see EL_L2_design.md).
* Contract metrics, mapped onto this design:
  * **zero-shot Y:** reported (section 10);
  * **few-shot sample efficiency:** steps until Y reaches a registered threshold, from the evaluation points;
    reported;
  * **transfer ratio:** (Y_PT-FT - Y_SCRATCH) / (Y_target-trained - Y_SCRATCH) at matched steps. It needs an upper
    reference trained on level 1 with the source budget (50M; about 12 CPU-h per seed). I propose it as reported
    for 2 seeds in the evidence run if the lead wants it; it is not a pass condition, per the contract.
* Contract controls, mapped onto this design:
  * The contract's generic-skill control is "shuffled-mechanism", which has no v1 analogue. PERM-FT (gating) and the
    optional SHUF-FT (shuffled feedback) take its role.
  * "fresh" is SCRATCH and "frozen" is the frozen initialisation, both as in the contract.
