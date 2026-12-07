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
