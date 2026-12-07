# M3 learning pilots toward L3 (workstream EL, 2026-12-06)

Question (L3): do two or more learners acquire a useful communication protocol without supplied semantics?
These are **pilots on VALIDATION worlds only** (never evidence, no sealed set built or read). They size and shape
the proposed L3 registration (`docs/status/EL_L3_entry.json`).

## 1. Worlds: families on the v2-off base (D6-30) and a level ladder

* **Config module** `crucible6/scripts/m3_families.py` (versioned, `m3-families/v1`): `pilot_cfg(family, level)` =
  `gen.families.family_config(name, m2=V2_OFF, ...)`, where V2_OFF has every v2 layer off (bonds, push, excitation,
  ex_chem, marks, contact_conduction). `gen/families.py` is not edited.
* **Same world as the contract family.** For every family and level, the same seed generates identical v1 params and
  state fields under the v1-base and v2-off-base configs. Tested in
  `tests/test_m3_families.py::test_v2off_base_generates_the_same_world_as_the_v1_family`. Dynamics equal the v1 base
  for v1 action ids, up to L14 (the contract's current REACT rule).
* **Declared spaces (no masking).**
  * F1: n_actions 43 (29 + 14 v2 ids), obs grid 15x15x35, vec 102.
  * F2: n_actions 53 (39 + 14), grid 11x11x41, vec 114.
  * The 14 v2 ids fail with the layers off. The extra grid channels are always zero, and the extra vec entries are
    the last-action one-hot.
* **Ladder levels.** Selection is on generated, normally admitted worlds, by structural predicates read on the world
  side (as `crucible6/env/ladder.py`). Nothing reaches a learner but `env.observe` and the declared signal.
  * **L0**: L1-level-0 densities (deposit_fraction 0.35, deposit_max 24), and some option needs ONE species that is
    abundant (>= 2 cells within Chebyshev 4) near every agent at t = 0.
  * **L1**: the family's own densities, and some option needs one species.
  * **L2**: the family's default distribution.
  * The pilots use **L0** only (D6-25: start on the easiest levels).
* **Seed streams.** They are disjoint by construction (tested):
  * train: `5,000,000 + 1,000,000 * family + 100,000 * level + i`, top bit clear;
  * validation: `sha256("crucible6/m3/<family>/L<level>/validation/<i>")[:4] | 2**31`;
  * sealed: `sha256("crucible6/<experiment>/sealed/<salt>/<i>")[:4] | 2**31`, salt minted after training.

| family / level | config sha256 (prefix) | train pool (candidates tried) | validation pool (tried) |
|---|---|---|---|
| F1_scout_forager L0 | f66b7ee3489b1715 | 256 (704; 427 fail the predicate) | 64 (192) |
| F2_assay_novice L0 | d895cf5a16b46fbc | 256 (896; 635) | 64 (256) |

Full config JSON and hashes: `python crucible6/scripts/m3_families.py records`.

## 2. Arms, learner, budget (first pilot)

| arm | population | delivery during training | report status |
|---|---|---|---|
| channel (C0) | independent: 2 learners, one per body | intact | candidate |
| nochannel (C5) | independent | `deliver="ablated"`: receivers always get silence; same world, actions, observations; speakers still choose and pay | matched-compute no-channel control |
| shared | one shared policy for both bodies | intact | report-only (contract 6, M10) |
| init | the C0 networks at initialisation | intact | frozen control (evaluation only) |
| random | uniform actions and symbols | intact | control (evaluation only) |

* **Learner.** PopLearner (crucible6.learn.pop) with FactorisedActorCriticGRU: an action head plus one symbol head
  per bandwidth slot over 0..S, with a joint log-probability.
  * Hyperparameters: the L1 pilot PPO settings (lr 3e-4 annealed, ent_coef 0.05, gamma 0.99, GAE 0.95, clip 0.2,
    hidden 128), conv 8 channels, 2 epochs x 4 minibatches, 64 worlds x 2 bodies x 64 steps = 8,192 agent-steps per
    update.
  * Symbol-head entropy coefficient 0.005 (declared: talking costs energy, so a large symbol entropy bonus forces
    paid noise).
  * Fused jitted trainer `make_pop_train` on the jax VecEnv v3.
* **Signal.** `team_intake` (D6-25).
* **Budget.** Planned 1,600 updates (13.1M agent-steps) for F2 and 1,000 (8.2M) for F1, capped by a 2.5 h
  wall-clock deadline. Each run: 2 CPUs, 2 XLA threads.
  * The channel runs were slower: CPUs 24-31 share physical cores with my F1 runs on 80-87.
  * C0 vs C5 is therefore compared at each family's COMMON checkpoint (F2: update 1,100 = 9.0M agent-steps;
    F1: update 700 = 5.7M).
  * Updates actually run per seed: see the table in section 4.
* **Evaluation** (`m3_pilot.py eval`; jax backend; validation pool, all 64 worlds, 2 policy-sampling repeats).
  * Outcome Y: team net chemical energy per world episode (sum over agents of `intake_energy` over the world's first
    episode).
  * Listener-side controls on the same checkpoint:
    * C1: silence;
    * C2: each world's sent streams from another world (seeded derangement);
    * C3: each non-silent sent frame replaced by an i.i.d. draw from the pooled marginal of the C0 evaluation.
  * Comm read-outs:
    * H(M); I(M; Z) with 200-permutation nulls, for Z = fuel species (world-level), the fuel direction relative
      to the listener (per tick) and the speaker slot;
    * CIC (Lowe et al. 2019; evalx.comm.causal.cic) through `PopLearner.policy_dist` and the evaluator-side hook
      `env.intervention.counterfactual_obs`. Records: listener j at a state (every 16 ticks) with a delivered
      non-silent frame from sender i; K = 8 counterfactual frames from the evaluation's message pool; up to 400
      records per run. CIC is computed for the trained AND the initial networks (each on its own rollout).
* **Track D scale** (privileged, no channel; first 16 validation worlds; never evidence).
  * Oracle (`l1_world_diagnostics.oracle_actions`: reads the hidden reaction table, walks greedily to the nearest
    needed reactant, grasps, REACTs): F2 L0 **2,315**, F1 L0 **3,544** team net chem per world episode.
  * `evalx.policies.ChemistPolicy` (privileged chemistry, random walk): 100 and 46.
  * The M3 prototypes (contract section 10) show a with-vs-without-channel gap for scripted pairs on hand-built
    worlds: scout/forager +185, expert/novice +68. No Track D pair with vs without channel exists yet for the
    GENERATED families (the contract 5 family-admission check); that is a gap for CD / the lead.

## 3. Results (VALIDATION worlds; 64 worlds x 2 policy-sampling repeats; Y = team net chem per world episode)

Every number below is from the validation pool. Training-world curves are context only. Hierarchical CIs: crossed
bootstrap over learner seeds x worlds (evalx.stats, 10,000 resamples). Raw outputs:
`/workspace/crucible6-runs/m3-pilots/{runs,diag}/*/eval_*.json`. Aggregates: `report_common.json`,
`report_diag_long.json`, `report_diag_sb4.json`.

### 3.1 First pilot, at each family's common checkpoint (matched compute C0 vs C5)

| family (checkpoint, agent-steps) | arm | C0 | C1 | C2 | C3 | init | random |
|---|---|---|---|---|---|---|---|
| F2 L0 (update 1,100; 9.0M) | channel, 3 seeds | -0.08 | 0.05 | 0.05 | 0.05 | 0.12 | 0.59 |
| | no-channel (C5), 3 seeds | 1.09 | | | | 0.12 | 0.59 |
| | shared (report-only), 1 seed | -1.09 | -1.09 | | | -0.77 | 0.59 |
| F1 L0 (update 700; 5.7M) | channel, 2 seeds | 0.84 | 0.84 | 0.91 | 0.91 | 0.11 | 1.92 |
| | no-channel (C5), 2 seeds | 1.67 | | | | 0.11 | 1.92 |

* F2 channel C0 - C5 = -1.17, CI95 [-3.1, +0.4]. F1: -0.83, CI95 [-5.7, +3.6].
* Channel C0 - C1: F2 -0.13 [-0.8, 0.0]; F1 0.00 [0.0, 0.0]. C0 - C2 and C0 - C3 are also <= 0.
* Trained C0 - init: F2 -0.20 [-2.1, +1.5]; F1 +0.73 [-1.5, +4.2].
* Track D oracle (privileged, no channel): F2 2,315; F1 3,544.
* Updates actually run per seed (budget capped by the 2.5 h deadline):
  * F2 channel 1,125 / 1,200 / 1,350; no-channel 1,550 / 1,600 / 1,600; shared 1,450.
  * F1 channel 975 / 775; no-channel 925 / 825; shared 600.

### 3.2 Diagnostic pilot (lead's request)

**(b) Longer runs: default configuration, continued to about 21-25M agent-steps.** Warm-restarted learning rate,
linear anneal to update 3,050. Evaluated at update 2,500 (20.5M agent-steps), common to all four runs.

| arm (2 seeds) | C0 | C1 | C2 | C3 | init | random | CIC trained (bits) | CIC init (bits) |
|---|---|---|---|---|---|---|---|---|
| channel | 1.43 | 1.40 | 1.80 | 1.86 | 0.12 | 0.59 | 8.9e-6, 9.5e-6 | 1.8e-9, 1.5e-9 |
| no-channel (C5) | 0.93 | | | | 0.12 | 0.59 | 2.6e-6, 5.0e-6 | 1.8e-9, 1.5e-9 |

* Channel C0 - C5 = +0.50, CI95 [-5.5, +5.3]. C0 - C1 = +0.03 [-0.4, +0.5]. C0 - C2 = -0.37 [-1.3, +0.6].
  C0 - C3 = -0.43 [-1.4, 0.0]. Trained - init = +1.31 [-0.9, +3.7].
* No-channel runs at their final checkpoint (3,050 updates, 25.0M): C0 = 1.64 and 0.66.
* Training-world team chem at the same point was 18-30 (context only): a large GENERALISATION GAP.

**(a) Silence-biased symbol heads (b = 4.0 in both arms) vs default, at equal budget.** Update 1,100 (9.0M), the
default runs' common checkpoint.

| arm (2 seeds) | C0 | C1 | C2 | C3 | init | random | CIC trained (bits) |
|---|---|---|---|---|---|---|---|
| channel + silence prior | 2.52 | 2.52 | 2.52 | 2.52 | 0.41 | 0.59 | 4.6e-6, 3.7e-6 |
| no-channel + silence prior | 0.38 | | | | 0.41 | 0.59 | 3.2e-6, 8.5e-7 |
| channel, default (3.1, 3 seeds) | -0.08 | 0.05 | 0.05 | 0.05 | 0.12 | 0.59 | about 1.5e-6 |

* Silence-prior channel C0 - C5 = +2.14, CI95 [-1.8, +5.9].
* Silence-prior channel C0 - C1 = 0.00 exactly: with intact vs silenced delivery the policies took identical actions
  in every world. The difference between the arms therefore did NOT run through the messages received.
* Silence fraction with the prior: 0.20 and 0.12 at update 1,100 (default 0.05-0.13). The prior does not persist;
  the symbol heads drift back toward talking.

### 3.3 Communication read-outs

* **Listener-side ablation.** In every evaluated checkpoint, |C0 - C1| <= 0.44 team chem, and C2 / C3 are often
  higher than C0. No delivered-message effect on the task in any arm.
* **CIC.** Channel-trained listeners have CIC of 1.5e-6 to 9.5e-6 bits (JS divergence of the action distribution,
  K = 8 counterfactual messages, 400 records per run).
  * No-channel-trained listeners, which never received a message in training, reach 0.85e-6 to 5.1e-6. The
    untrained networks reach about 1.5e-9.
  * So CIC grows with training in BOTH arms by weight drift. The channel arm's excess over C5 is at most about
    5e-6 bits: about 5 parts per million of the action distribution, with no task consequence.
  * This is C6-COMM-1(a): trained-vs-init CIC is an invalid criterion.
* **Message statistics.** H(M) is 2.4-3.0 bits of 3.17 for F2 (9 frames) and 4.4-4.6 of 4.64 for F1 (25 frames).
  Silence is 5-23%. Agents talk almost every tick and pay for it, and lifetimes are about 100 ticks (F2) / 80 (F1)
  vs about 130 for a random agent without utterance costs.
* **MI.** The evaluation's I(M; Z) null permuted Z per message. With a world-level meaning (fuel species) and
  messages correlated within a world, that null is anti-conservative (C6-COMM-1(b)). No MI p-values are stated
  here. The point estimates are all tiny (I / H(Z) <= 0.01), and they appear in no-channel runs too.

## 4. Diagnosis

1. **The task is not learned in a way that generalises.**
   * Validation team chem stays at 0-3 per world episode after 9-25M agent-steps in every arm: random is 0.6 (F2) /
     1.9 (F1), and the Track D oracle is 2,315 / 3,544.
   * On training worlds the same networks reach 18-30.
   * With 256 training worlds the learners fit the training worlds (L1-C needed 1,024 training worlds and 50M
     agent-steps for a generalising intake policy: net chem 86 per agent episode on sealed worlds).
   * Without a generalising task policy there is nothing for a message to improve on unseen worlds.
2. **No channel use.**
   * C0 = C1 to within noise in every run and checkpoint: listeners ignore received messages.
   * The channel-vs-no-channel differences (F2: -1.2 at 9M, +0.5 at 20M, +2.1 with the silence prior) all have CIs
     spanning 0, and none runs through delivered messages (C0 = C1).
   * The only "influence" is weight-drift CIC of about 1e-6 bits, matched by no-channel networks.
3. **Communication is costly and uninformative to the learner.**
   * Symbol heads stay near uniform (silence 5-23%), so speakers pay about 0.9 (F2) / 1.6 (F1) energy per tick.
     This shortens lives by 20-40% and adds noise to the team signal.
   * Nothing in L0 makes a message valuable: fuel is abundant within radius 4 of BOTH bodies, so the novice can find
     fuel alone. F1 L0 at 35% deposit density makes "where" uninformative.
   * L0 maximises learnability, but by construction it minimises the channel's value.
4. **The silence prior** speeds early learning in the channel arm on training worlds. On validation it gives 2.5 vs
   0.4 (no-channel), CI spanning 0, with C0 = C1 exactly. So it does not create listening. It is worth keeping only
   as a cost-reducing prior; it does not touch the communication bottleneck.
5. **Power.** Variance components of the per-world differences (validation, F2), extrapolated to the template
   design of 5 seeds x 128 sealed worlds:
   * C0 - C1: residual variance about 3.5 (SE about 0.07), so MDE80 about 0.2 team chem. Any real listening effect
     would be detectable; the pilots show none.
   * C0 - C5: seed variance up to 14 and residual variance 87-293 (SE 0.4-1.8), so MDE80 about 1-5 team chem per
     world episode (5 seeds). That is far below any plausible useful effect, given the Track D prototype gaps of
     68-185.
   * The design is not underpowered. The effect is absent.

## 5. Recommendation: DEFER L3; next pilot design

**Do not register L3 now.** Under the template plus (c'), a registered run of this configuration is expected to
fail: no C0 > C1-3 effect, no C0 > C5 effect, and no CIC above C5 at 9-25M agent-steps.

**Next design (a validation pilot before any registration):**

1. **Training worlds:** 1,024 per family/level (L1-C's count), to close the generalisation gap.
2. **An information-bearing level** in which the novice cannot find fuel alone: **F2 "L1i"**.
   * The family's own densities (deposit_fraction 0.10).
   * Some option needs ONE species, present at t = 0.
   * NO cell of that species lies within the novice's radius 3 at t = 0, but one lies within the assay body's
     radius 5.
   * With 8 species and the fuel identity drawn per world, the assay body knows which species is fuel and roughly
     where; the novice does not. The predicate would live in m3_families (world side only).
   * F1 analogue: L1 densities (0.03) with the fuel outside the forager's window.
3. **A Track D admission check first** (contract 5; CD / lead). A scripted pair with vs without the channel on the
   generated L1i validation worlds must show a gap. Today the generated families lack it; only the hand-built
   prototypes have it.
4. **Arms:** independent C0 and C5, each with and without the silence prior, 2 seeds per cell; shared report-only
   optional.
5. **Evaluation:** CIC against C5 networks (C6-COMM-1a) and world-level MI nulls (C6-COMM-1b).

**Budget for that pilot.**
* 50M agent-steps per run (the L1-C budget at which intake generalised).
* Throughput: about 1,800 agent-steps/s per 2-CPU process without core-sibling contention, so about 7.7 h per run.
* 8 runs (2 arms x 2 priors x 2 seeds) on CPUs 24-39 (8 x 2): about 8 h wall clock, plus about 1 h evaluation.
* Data-parallel training on XLA host devices (as L1-C's 4-device trainer) would cut this about 3x; make_pop_train
  is single-device today. Adding a pmap/shard_map path is a 1-2 h EL task.

**Ready to register when, on VALIDATION worlds:**
* (i) the no-channel arm generalises: team chem >= 25 per world episode in every seed (about 40x random);
* (ii) the channel arm shows C0 - C1 with CI lower bound > 0 in every seed, AND C0 - C5 point estimate > 0 in every
  seed;
* (iii) CIC(channel-trained) - CIC(C5-trained) >= 1e-3 bits per record, averaged over seeds.

Thresholds would then be fixed from those pilots: delta_Y = half the smaller pilot C0 - C1 / C0 - C5 effect, never
below the MDE80 of the registered design, and cic_min = half the observed CIC excess. If (i) holds but (ii)-(iii)
fail at 50M, the next step is a different family (F4 complementary bodies, where TRANSFER and messages are the only
routes), not more budget.

## 6. L1i validation pilot (D6-39 plan; 2026-12-06/07)

**Design.**
* Level: F2 L1i (WS-CD, `crucible6.gen.m3levels`, config sha256 ac4692d0…). It passed the Track D channel
  admission check: +67.8 team net chem with vs without channel, CI95 [14.5, 120.8].
* Pools, by recorded content hash (`EL_M3_pools.json`): 1,024 training worlds (sha256 44cb3332…) and 128
  validation worlds (sha256 6251842c…; the first 64 are CD's).
* Runs: C0 (channel) and C5 (no channel) x silence prior {0, 4} x seeds {0, 1}. Each run: 6,104 updates =
  50,003,968 agent-steps, data parallel on 2 XLA host devices x 2 threads (1,963 agent-steps/s measured). Every
  run reached 6,104 updates and wrote SHA256SUMS.
* Evaluation: final checkpoints on the 128 validation worlds, 2 policy-sampling repeats.
  * C1-C3 on the same checkpoints.
  * CIC with K = 8 counterfactual messages, 400 records per run, for the trained networks and the C5 networks.
  * MI with the world-level cluster null: `mi_test(groups=world)`, 128 clusters.
* Read-out: `scripts/m3_l1i_report.py`, output in `/workspace/crucible6-runs/m3-pilots/l1i_report.json`.

**Results (Y = team net chem per world episode; validation)**

| silence prior | arm | seed 0 | seed 1 | mean | C1 / C2 / C3 (same checkpoints) | init | random |
|---|---|---|---|---|---|---|---|
| 0 | channel (C0) | -0.06 | -0.05 | -0.06 | identical to C0 in every world | -0.12 | 0.49 |
| 0 | no-channel (C5) | 0.00 | 0.42 | 0.21 | | -0.12 | 0.49 |
| 4 | channel (C0) | -0.21 | 0.21 | 0.00 | identical to C0 in every world | -0.38 | 0.49 |
| 4 | no-channel (C5) | 0.14 | -0.34 | -0.10 | | -0.38 | 0.49 |

* C0 - C5:
  * prior 0: -0.27, CI95 [-1.32, +0.83];
  * prior 4: +0.10, CI95 [-1.07, +1.00].
* Per seed: C0 - C5 = -0.06 / -0.48 (prior 0) and -0.35 / +0.55 (prior 4).
* C0 - C1 = 0.00 exactly in every seed: the channel-trained policies take the same actions whether messages arrive
  or not.
* CIC (bits):

| | channel-trained | no-channel-trained |
|---|---|---|
| prior 0 | 2.3e-6, 2.5e-6 | 2.9e-6, 1.4e-4 |
| prior 4 | 1.2e-6, 3.1e-6 | 7.4e-7, 2.3e-7 |

  * Excess over C5: -7e-5 (prior 0) and +1.7e-6 (prior 4).
  * Action flip rate under counterfactual messages: 0.2-0.5%.
* MI(slot-0 message; fuel species), world-level null: I / H(Z) <= 0.003, p 0.12-0.30 in every run (no
  referential content).
* Silence fraction at the end: 0.12-0.23 with or without the prior. H(M) is about 2.9-3.0 of 3.17 bits.
* Survival: 100-105 ticks.
* Training-world curves (context only): team chem stays between -0.1 and 0.3 for the full 50M steps in all 8 runs.
* MDE80 for 5 seeds x 128 worlds, from these variance components: C0 - C5 0.8-1.0 team chem. C0 - C1 has zero
  variance here because nothing depends on messages.

**D6-39 readiness criteria**

| criterion | prior 0 | prior 4 |
|---|---|---|
| (i) no-channel Y >= 25 in every seed | FAIL (0.00, 0.42) | FAIL (0.14, -0.34) |
| (ii) C0 - C1 CI lower bound > 0 and C0 - C5 > 0 in every seed | FAIL (C0 - C1 = 0) | FAIL |
| (iii) CIC excess over C5 >= 1e-3 bits | FAIL (-7e-5) | FAIL (+1.7e-6) |

**Diagnosis ((i) fails).**
* Nothing was learned at L1i. Neither the channel nor the no-channel learners acquired any intake in 50M agent-steps,
  on training or validation worlds; trained Y is at or below the random policy's 0.49.
* The bottleneck is acquiring the basic intake skill under sparse reward, before any question of communication:
  * L1i keeps the F2 family density (deposit_fraction 0.10, 8 species, 8 reactions).
  * The single-species fuel is out of the novice's sensor radius at t = 0 and only near the assay body.
  * A random policy credits 0.49 per world episode.
  * The same learner at L0 (0.35 density, fuel near both bodies) learned intake within 10-20M steps on training
    worlds.
* With no task competence there is nothing a message can improve, so (ii) and (iii) are untestable here, not
  refuted.
* The silence prior does not change this.

**Proposal (for the lead).** Per D6-39, this is a diagnosis case, not an F4 switch, because (i) failed:
1. **A declared two-stage curriculum**, a Track A declaration in the style of the L1 ladder.
   * Stage 1: F2 L0 (dense), where intake is learnable, about 25M agent-steps.
   * Stage 2: L1i, about 50M, for both arms with identical stage-1 budgets.
   * Communication is still tested only on L1i, where it carries information.
2. **A cheap pre-check before the full arms.** Train stage 1 only (2 seeds x 2 arms, no-channel and channel, 25M on
   1,024 L0 training worlds, about 3.5 h). Then evaluate on the L1i validation pool.
   * If the no-channel arm transfers to Y >= 25 there, criterion (i) is met by the curriculum, and stage 2 adds the
     channel question.
   * If not, the intake skill itself does not transfer to sparse worlds, and the next lever is exploration (the
     declared episodic count bonus, which learned faster early at L0) or a denser L1i variant (WS-CD: dense non-fuel
     deposits, fuel near the assay body only).
3. No L3 registration until (i)-(iii) hold on validation.

## 7. Curriculum feasibility pilot (L0 -> L1i), 2026-12-07: FAIL

**Design** (approved before the run).
* Arm and seeds: no-channel arm only, seeds 0 and 1, 4 XLA host devices x 2 threads per seed (CPUs 24-31, 32-39).
* Stage 1: F2 L0, recorded 1,024-world training pool (sha256 fc3c0390…), 1,800 updates = 14.7M agent-steps.
* Stage 2: L1i, recorded pool 44cb3332…, the same learner continued (params, optimiser, one LR schedule annealed
  over 2,500 updates), 700 updates = 5.7M.
* Evaluations: stage 1 on L0 validation (64 worlds, sha256 92f59523…) and on L1i validation (128 worlds);
  stage 2 on L1i validation. Each uses 2 policy-sampling repeats.
* Pass condition: L1i validation Y clearly above random (0.49) in both seeds.

**Results.** Mean team net chem per world, with a 95% world-level bootstrap CI; C0 is the trained policy (C1-C3
are identical with no channel).

| checkpoint | evaluated on | seed 0 | seed 1 | random |
|---|---|---|---|---|
| stage 1 (14.7M) | L0 validation | 0.49 [-1.37, 2.60] | 1.30 [-0.72, 3.28] | 0.59 [-1.48, 2.66] |
| stage 1 (14.7M) | L1i validation | -0.45 [-1.19, 0.18] | -0.44 [-1.45, 0.33] | 0.49 [0.03, 1.18] |
| stage 2 (+5.7M) | L1i validation | 0.03 [-0.88, 1.06] | 0.11 [-0.49, 0.70] | 0.49 [0.03, 1.17] |

* Stage-2 training curves are flat (seed 0) or falling (seed 1).
* Verdict: **FAIL**. No checkpoint is distinguishable from random, on L0 or on L1i.

**The measurement finding (lead, verified here).** team_chem is 0 in about 98% of L1i world-episodes.

| evaluation | non-zero world-episodes | their values |
|---|---|---|
| random on L1i | 4 of 256 | +8, +22, +28, +68 |
| stage 2, seed 0, on L1i | 4 of 256 | -66, -35, +9, +99 |
| stage 2, seed 1, on L1i | 3 of 256 | -53, +34, +48 |
| L0 (any policy) | 10-15 of 128 | magnitudes up to 80, both signs |

* Every mean above therefore rests on 3-5 rare events of magnitude 8-99, of either sign.
* At this evaluation size the metric cannot separate ANY policy from random, even on L0. Earlier read-outs that
  looked like "no learning" (sections 3, 6) carry the same caveat: they show the absence of a large effect, not the
  absence of learning.
* L3 cannot be supported by this outcome at this evaluation size. The next level must come with a positive control
  that the metric can separate from random, and with a power calculation, before any training.

**Artifacts.**
* Small, committed: `crucible6/evidence/raw/M3-curriculum-feas-20261207/` (eval_final*.json, curve.jsonl,
  meta.json, per-run SHA256SUMS, logs; MANIFEST.sha256).
* Full, with checkpoints: GitHub pre-release `c6-m3-curriculum-evidence-20261207`, asset
  `c6-m3-curriculum-feas-raw-20261207.tar.zst` (149.6 MB, sha256
  263fcbe0618546da837d6a8486ef53375a0bec740444f221c4bf56e76dab103b; download verified).

## 8. F2 L1i-r (D6-51): gates G1-G3 and the G4 plan (written and committed BEFORE the G4 run)

**L1i-r**, in `gen/m3levels.py`, has three parts:
* the L1i predicate, unchanged;
* at least 4 fuel cells within radius 5 of the assay body's start;
* bodies at least 6 apart (Chebyshev).

It runs on L1-level-0 densities (deposit_fraction 0.35, deposit_max 24). The world config is identical to F2 L0
(v2-off base, config sha256 d895cf5a…); only the selection differs. Validation pool: 128 worlds, own stream, 4,680
candidates (2.7%), pool sha256 a18c62bc…, seeds sha256 9be13a8e….

| gate | result (128-world validation pool) | verdict |
|---|---|---|
| G1 definition | rA as committed (1f76170aa); acceptance 2.5-2.7% | accepted (lead) |
| G2 random non-zero world-episodes | 7.42% (19 of 256); random mean -0.15 [-2.11, 1.85]; oracle 2,519 [2,227, 2,827] (100% non-zero) | PASS (threshold 6.0%, set by the lead after seeing the exploratory 6.2%) |
| G3 Track D expert/novice pair | with channel 777 [625, 938]; channel cut 531 [426, 639]; paired gap +247 [164, 335], sign-flip p 1e-4, 65+/16- worlds; novice gap +249; 124 worlds for 80% power on half the gap | PASS |

Evidence: `evidence/raw/M3-L1ir-gates-20261207/` (3178592da). The exploratory candidates rA, rB and rC are in
`evidence/raw/M3-positive-control-20261207/`.

**G4 plan (lead-confirmed; D6-52).**
* Training pool: the 1,024 L1i-r training worlds, from their own stream (train slot 4). Before training, a
  disjointness check against the validation pool runs and must pass (`scripts/m3_pool_disjoint.py`: no shared seed,
  no shared world-content hash), recorded in `EL_M3_pools.json`.
* Runs: the no-channel arm, trained directly on L1i-r (no L0 stage; the configs are identical); seeds 0 and 1;
  2,500 updates (20.48M agent-steps) each. Devices: **4 XLA host devices x 2 threads per seed** (seed 0 on CPUs
  24-31, seed 1 on 32-39). This is the lead's change, for speed only (it replaces 2 x 2 on 24-27 / 28-31): the
  data-parallel update equals the one-device update on the union within 1e-5 (01f9d7476), so it changes wall time,
  not the experiment.
* Learner: the curriculum pilot's hyperparameters (`m3_pilot.HP`, sym_ent 0.005, no silence prior), with no
  tuning.
* Launcher: `scripts/m3_l1ir_feas.sh`.
* Evaluation: final checkpoints on the L1i-r 128-world validation pool, with 2 policy-sampling repeats.

**Pass condition (c), verbatim:** stage-2 C0 beats random with a 95% world-level CI excluding zero, in both seeds, on
the L1i-r 128-world validation pool.

The report will give, for each seed:
* C0 vs random with world CIs;
* the training curve;
* the non-zero fractions;
* the oracle reference.

Planning note (lead): the registered L3 test should use at least 256 held-out worlds from a fresh stream. Those are
not built yet.

## 9. G4: L1i-r no-channel feasibility pilot (D6-52), 2026-12-07: FAIL

**Run** (plan and pass condition committed before launch: 3fa89583b; device count: c2dabf91b).
* No-channel arm, trained directly on L1i-r; seeds 0 and 1; 2,500 updates each = 20,480,000 agent-steps (both
  completed).
* 4 XLA devices x 2 threads per seed. Wall time: 56 min (seed 0) and 82 min (seed 1).
* Training pool: 1,024 worlds, sha256 a7038c0e… It is disjoint from the validation pool: 0 shared seeds, 0 shared
  world-content hashes (acb5cf8ee).
* Evaluation: final checkpoints on the L1i-r 128-world validation pool, 2 repeats per world. Each world's mean over
  repeats is used, with a world bootstrap (20k resamples).

**Results** (team net chem per world episode, 95% world CI; random 0.191 [-0.80, 1.22], non-zero 3.5%; init non-zero
3.1%; Track D oracle reference 2,519 [2,227, 2,827])

| seed | C0 as frozen (intact delivery) | C0 - random | C0 non-zero | C1 = silence (the arm's training delivery, C6-COMM-2) | C1 - random |
|---|---|---|---|---|---|
| 0 | 0.941 [-1.48, 3.90] | +0.750 [-1.87, 3.89] | 9.0% | 0.941 (identical) | +0.750 [-1.88, 3.86] |
| 1 | -0.871 [-2.73, 1.08] | -1.062 [-2.93, 0.75] | 7.4% | -0.699 [-2.48, 1.21] | -0.891 [-2.69, 0.85] |

* Of 128 worlds, 13 have C0 > random, 12 have C0 < random, and 103 are tied.
* Frozen condition (c), "stage-2 C0 beats random with a 95% world-level CI excluding zero, in both seeds", **FAILS**,
  under either reading of C0.

**Training curve** (team chem per world episode on training worlds, 250-update bins)

| seed | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 | 2250 | 2500 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.73 | 0.56 | 0.54 | 0.80 | 0.84 | 0.72 | 0.86 | 0.47 | 0.97 | 0.82 |
| 1 | 0.26 | 0.87 | 0.56 | 0.93 | 0.76 | 0.77 | 1.03 | 1.14 | 0.97 | 1.25 |

reward_mean over the last 50 updates: 3.5e-4 (seed 0) and 1.6e-4 (seed 1).

**Lead's points 1-3.**
1. *Pool identity.*
   * Code path: `m3_pilot.evaluate_run` calls `pools(family, lev, train=False)[1]`, which for L1i / L1i-r calls
     `recorded_pool(family, level, "validation", 128)`. That accepts a cached pool only if its seed commitment
     equals the recorded `seeds_sha256` AND its content sha256 equals the recorded `pool_sha256` in
     `EL_M3_pools.json`.
   * Recomputed from the loaded pool: seeds sha256 9be13a8ee2b1…, pool sha256 a18c62bcc4f3…, 128 worlds.
   * The eval outputs' per-world `fuel_species` list (128 entries) equals the pool's world by world, in both seeds.
   * Evaluations now also record the pool's seeds and content sha256 (C6-COMM-2 fix).
2. *Random baseline (G2 7.42% vs this eval 3.5%).*
   * Same policy law, different generators. G2 (`m3_l1ir_gates.py`) draws with numpy
     `default_rng([seed, repeat, 11])` on the reference transition (`ref.step`). The pilot evaluation draws with jax
     `PRNGKey(1000 + repeat)` on jaxb. Both draw uniform actions over n_actions and uniform symbols over 0..S, for
     every agent, every tick, over the world's first episode.
   * A 16-repeat check (`scripts/m3_random_rate_check.py`) reproduces the first two repeats exactly (19 and 9
     events). Over all 16 repeats:
     * gate path: 6.10% (125 of 2,048), mean -0.10;
     * eval path: 5.22% (107 of 2,048), mean -0.14.
   * The residual 0.9 pp is about 1.2 SE. Events cluster in 56-63 of the 128 worlds.
   * So the 2-repeat gap was mostly chance. Note for G2: at 16 repeats the gate-path rate (6.1%) is only just above
     the 6.0% threshold, and the eval path (5.2%) is below it. The 7.42% that passed G2 was a high draw.
3. *C1-C3 differ from C0 in the no-channel arm.*
   * This is not RNG coupling. The per-tick keys are the same for every condition, so identical observations give
     identical actions.
   * It is message content. The evaluation delivered messages under C0 / C2 / C3 to a network trained with receivers
     always silent. Its message-input weights never get a gradient and keep their random initialisation, so
     delivered messages perturb its actions.
   * Direct evidence: this arm's CIC is 1.82e-6 / 1.71e-6 bits, against 2.3e-9 / 1.9e-9 at initialisation, and C0
     differs from C1 in 1 of 256 world-episodes in seed 1.
   * Filed as **C6-COMM-2** in DEFECTS.md and fixed: a no-channel run's primary "C0" is now evaluated under silence,
     with intact delivery kept only as "C0_intact".
   * The table above reports both readings. The verdict is unchanged.

**Diagnosis.**
* No intake is learned on L1i-r in 20M agent-steps. The curve is flat at 0.5-1.25 team chem per world episode, and
  C0 cannot be told apart from random on validation.
* A confound must be resolved before anything else. The only runs that ever learned intake were F2 L0 with 256
  training worlds on a single device:
  * training-world team chem 13.2 at update 1,600 (section 3.2);
  * 21.4 at 3,050.
* Every run since has stayed at about 1 team chem per world episode:
  * curriculum stage 1, which is the SAME world config as L1i-r: 1.0-1.6 through 1,800 updates;
  * L1i, 50M steps;
  * G4.
* All of those changed two things at once:
  * 1,024 training worlds instead of 256 (harder to memorise; the 256-world runs never generalised to validation
    either);
  * the data-parallel trainer, 2 or 4 devices instead of one.
* The single-update equivalence test (01f9d7476) does not rule out a multi-update difference in practice.

**Proposal (for the lead's decision; nothing launched).**
* **Step 0, a trainer check (not a learner change).**
  * Rerun the one configuration that learned (F2 L0, the 256-world training pool, no-channel, seed 1, the same
    hyperparameters, 1,600 updates), but with the data-parallel trainer at 4 devices x 2 threads.
  * Cost: one run, about 45-60 min on 8 CPUs.
  * Interpretation, frozen before launch:
    * training-world team chem >= 8 in the 1,200-1,600-update bins (single-device reference: 10.6 and 13.2) means
      the trainer is fine, and the pool size (memorisation) explains the difference;
    * <= 2 implicates the data-parallel path: stop and debug before any further pilot.
* **Step 1, the single learner change: an episodic count bonus** (D6-51's reserve; declared).
  * Definition: for each agent slot, the observation x_t is the agent's own env.observe output, with the message
    fields removed (grid msg_*, signal_*; vec heard_*, own_utter_*), so the bonus is identical in both arms. Its
    12-bit SimHash code is h_t = sign(P x_t), where P is a fixed Gaussian projection drawn from the learner seed.
  * n_t = the number of times h_t has occurred in the agent's current episode (counts reset at episode start).
    Bonus b_t = beta / sqrt(n_t), with beta = 0.05 (the EL_intake count arm's value).
  * b_t is added to the learner's PPO reward only. It is never part of Y or of any evaluation. It uses no hidden
    state and no evaluator score.
  * It applies to both arms (C0 and C5), identically.
  * Cost: about 1.5 h to implement in make_pop_train, with tests, plus 2 seeds x 20M agent-steps (about 1-1.5 h wall
    on 16 CPUs).
  * Pass condition to freeze: the no-channel arm's C0 (silence delivery, C6-COMM-2) beats random with a 95%
    world-level CI excluding zero, in both seeds, on the L1i-r 128-world validation pool.
* **Not more updates:** both 20M-step curves are flat (no upward trend across ten 250-update bins). More budget
  without a change is unlikely to help.

## 10. Step 0 (D6-53): data-parallel trainer check (plan written and committed BEFORE the run)

**(a) Data-diversity test: PASS** (a9af13da6). The test is
`tests/test_learn_pop_dp.py::test_dp_trainer_data_diversity_across_devices_and_updates`: 4 host devices, a 16-world
v3 pool, 3 single-update chunks. It checks that:
* every device has its own world permutation and world assignment (pairwise different);
* every device rolls out with its own key, and the 4 shards' action trajectories are pairwise distinct;
* every world slot's trajectory is distinct (the global batch is the union of 4 distinct shards, with no
  duplicate);
* each device's rollout key advances across updates (3 distinct keys over 3 updates);
* the replicas stay identical.

No defect was found.

**(b) Plan.**
* Configuration: F2 L0 (v2-off base), the 256-world training pool, the no-channel arm, seed 1, unchanged
  hyperparameters (`m3_pilot.HP`, sym_ent 0.005; the same planned_updates = 1,600, so the same LR schedule),
  1,600 updates, data parallel on **4 devices x 2 threads on CPUs 24-31**.
* The pool is the SAME as the reference run's:
  * seeds sha256 (json list) 93dd7a63e85ddd8a…, recorded as `F2_assay_novice/L0/train/256`;
  * content sha256 860064db8fa540c5… equals the cached pool the reference run used (`pool-M30f3c7d7ea319eae592d8bd`).
* Single-device reference run: `/workspace/crucible6-runs/m3-pilots/runs/F2_assay_novice-L0-nochannel-s1`
  (curve.jsonl sha256 5f1fbb76f4c79329…, meta.json sha256 5ffc392abf47e0f4…; 1 device, 2 threads, 1,600 updates).
* Statistic: training-world team chem per world episode, pooled over updates 1,201-1,600 (sum of
  stats/ep_chem_net_sum over sum of stats/n_world_ep).
  * Reference value: **13.059** (199,156 / 15,251 world episodes).
* **Frozen reading (lead, D6-53):**
  * >= 8.0 clears the trainer: the L0-256 learning was mostly memorisation, and Step 1 is next;
  * <= 2.0 implicates the data-parallel path: stop, file a defect and debug; G4 is then void as a test of the
    learner and is rerun unchanged on the fixed trainer before any learner change;
  * anything in between is inconclusive: report to the lead and launch nothing further.
* Output: `/workspace/crucible6-runs/m3-pilots/step0/F2_assay_novice-L0-nochannel-s1-dp4`.

**(b) Result: CLEARED.** The run finished at 11:10 UTC: 1,600 updates (13,107,200 agent-steps), 27.6 min wall.

* Statistic (updates 1,201-1,600): **12.976** (197,587 / 15,227 world episodes), against the single-device reference
  13.059 (199,156 / 15,251). This is >= 8.0, so the data-parallel trainer is cleared.
* The two curves agree throughout (team chem per world episode on training worlds, 200-update bins):

| run | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 |
|---|---|---|---|---|---|---|---|---|
| 4-device data parallel | 1.12 | 1.12 | 1.30 | 6.85 | 10.49 | 10.41 | 12.33 | 13.63 |
| single device (reference) | 1.04 | 1.06 | 3.57 | 4.23 | 7.72 | 11.15 | 12.54 | 13.58 |

* Meaning (lead's frozen reading, (c)): the trainer is not the cause. The L0-256 learning was mostly memorisation of
  256 training worlds (it never generalised to validation, sections 3 and 7). With 1,024 worlds (curriculum stage 1,
  L1i, G4) nothing was learned in 15-50M agent-steps. Step 1 (the count bonus) is next, on the lead's confirmation.
* Evidence: `evidence/raw/M3-step0-dp-check-20261207/` (curve.jsonl, meta.json, train.log, SHA256SUMS, plus the
  reference run's curve.jsonl and meta.json). Checkpoints: pre-release `c6-m3-step0-evidence-20261207`.

**Step 1 scale (training worlds only; for information, the coefficient is frozen).**
* Setup: the first 128 L1i-r training worlds, learner-reward units per agent-episode (team_intake = the mean over the
  team of intake / 16 per tick); file `step0/bonus_scale_L1ir.json`.
* Random policy: total count bonus 2.25, extrinsic reward 0.0013.
* Privileged oracle: extrinsic reward 73.2.
* Under random play the bonus is about 1,700x the extrinsic reward, which is the exploration signal it is meant to
  be. Next to competent intake it is about 3%.

## 11. Step 1 (D6-53/54): L1i-r no-channel pilot WITH the declared count bonus (plan committed BEFORE the run)

**Learner.**
* The count bonus is exactly as committed in b2b8fab71 (code) and f62818a13 (tests), `learn/count_bonus.py`:
  * the hash input is the agent's own env.observe output minus the grid msg_*, signal_* and vec heard_*,
    own_utter_* fields;
  * the code is a 12-bit SimHash with a fixed Gaussian P drawn from the learner seed;
  * counts are kept per agent and reset at each episode start;
  * b = **0.05** / sqrt(n), added to the PPO reward only.
* The coefficient is frozen and was not tuned on any data.
* Everything else is unchanged: `m3_pilot.HP`, sym_ent 0.005, no silence prior.

**Run.**
* World: F2 L1i-r, the recorded 1,024-world training pool (sha256 a7038c0e…, disjoint from validation: acb5cf8ee).
* Arm: no-channel (receivers always silent), seeds 0 and 1, 2,500 updates (20.48M agent-steps) each.
* Devices: 4 XLA devices x 2 threads, seed 0 on CPUs 24-31 and seed 1 on 32-39.
* Launcher: `scripts/m3_l1ir_cb.sh` (`m3_pilot.py train ... --count-bonus`; run metadata records the bonus
  declaration). Outputs: `/workspace/crucible6-runs/m3-pilots/l1ir_cb/`.

**Evaluation.** The final checkpoints are evaluated on the L1i-r 128-world validation pool (sha256 a18c62bc…) with
2 repeats. C0 = silence, the arm's training delivery (C6-COMM-2); the bonus plays no part in evaluation.

**Frozen pass condition:** the no-channel arm's C0 (silence) beats random with a 95% world-level CI excluding zero,
in both seeds, on the L1i-r 128-world validation pool.

**Reported for information only.**
* The training-world curve: team chem per world episode, plus reward_mean (the declared signal) and bonus_mean,
  separately.
* C0_intact (a diagnostic), the non-zero fractions, and the oracle reference 2,519.
* The training-world statistic, pooled team chem per world episode over updates 2,101-2,500, compared with G4 on the
  same updates: G4 gave **0.815** (seed 0) and **1.155** (seed 1).

## 12. Step 1 result (D6-56): count bonus on L1i-r, no-channel arm: FAIL

**Run.** As planned in section 11 (533d45a1f). Both seeds completed 2,500 updates (20.48M agent-steps). The
evaluations used the recorded validation pool (pool sha256 a18c62bc… recorded in both eval outputs).

**Verdict.** The frozen condition requires the no-channel arm's C0 (silence) to beat random with a 95% world-level
CI excluding zero, in both seeds. It **FAILS**:
* seed 0: C0 - random = +2.37 [0.47, 4.31] (excludes zero);
* seed 1: C0 - random = +2.01 [-0.21, 4.22] (does not exclude zero).

The lead's independent reading (100k resamples x 5 RNG seeds) is +2.37 [0.47, 4.33] and +2.01 [-0.19, 4.20].

**Per-seed table.** Validation, team net chem per world episode, 2 repeats. nz is the fraction of non-zero
world-episodes; survival is mean ticks alive per agent-episode.

| run | C0 (silence) | C0_intact | C1 | C2 | C3 | init | random | C0 nz | C0 survival | silence fraction |
|---|---|---|---|---|---|---|---|---|---|---|
| Step 1 s0 | 2.56 | 2.40 | 2.56 | 2.40 | 2.40 | -0.02 | 0.19 | 9.0% | 126.7 | 0.61 |
| Step 1 s1 | 2.20 | 2.20 | 2.20 | 2.20 | 2.20 | -0.02 | 0.19 | 13.3% | 146.3 | 0.998 |
| G4 s0 | 0.94 (intact) | | 0.94 | 0.94 | 0.94 | -0.02 | 0.19 | 9.0% | 98.3 | 0.06 |
| G4 s1 | -0.87 (intact) | | -0.70 | -0.65 | -0.46 | -0.02 | 0.19 | 7.4% | 98.4 | 0.03 |

Random: non-zero 3.5%, survival 100.1. Init: non-zero 3.1%, survival 99.9. Oracle reference: 2,519.

**Training curves.** Training worlds, 250-update bins; each cell shows team chem per world episode, then reward_mean
(the declared signal, x1e-4), then bonus_mean (per agent-step).

| seed | 250 | 500 | 1000 | 1500 | 1750 | 2000 | 2250 | 2500 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.11 / 0.3 / 0.034 | 0.24 / 0.4 / 0.037 | 0.53 / 0.7 / 0.037 | 0.89 / 1.4 / 0.037 | 2.06 / 3.3 / 0.036 | 1.17 / 1.8 / 0.037 | 1.28 / 1.8 / 0.037 | 1.19 / 1.9 / 0.038 |
| 1 | 0.47 / 1.2 / 0.034 | 0.94 / 1.5 / 0.034 | 0.59 / 1.2 / 0.036 | 1.16 / 2.4 / 0.037 | 1.28 / 2.7 / 0.037 | 1.88 / 3.8 / 0.037 | 1.52 / 3.0 / 0.037 | 1.37 / 2.7 / 0.037 |

* Training-world statistic (updates 2,101-2,500): **1.20 / 1.36**, against G4's 0.815 / 1.155. That is
  essentially unchanged.
* The bonus (about 0.037 per agent-step, about 4.7 per agent-episode) is about 150 times the declared signal
  throughout training.

**The lead's hypothesis, tested directly** (`l1ir_cb/lifetime_intake_check.json`). Positive and negative intake
events and lifetimes, validation, 2 repeats, C0 = silence:

| policy | lifetime per agent-episode | + events per 1,000 agent-ticks | + events / - events | net chem per 1,000 agent-ticks |
|---|---|---|---|---|
| Step 1 s0 | 126.7 | 0.447 | 29 / 12 | 10.1 |
| Step 1 s1 | 146.3 | 0.481 | 36 / 20 | 7.5 |
| G4 s0 | 98.3 | 0.497 | 25 / 14 | 4.8 |
| G4 s1 | 98.4 | 0.377 | 19 / 15 | -3.6 |
| random | 100.1 | 0.117 | 6 / 6 | 1.0 |

**Confirmed.** Step 1 trades no more often per tick than G4: 0.45-0.48 positive events per 1,000 agent-ticks
against 0.38-0.50. Its agents live 29-49% longer (they talk less: silence 0.61 / 0.998, against 0.03-0.06 in G4), so
they collect more events per episode. Step 1's gain over G4 is explained by longer lives at the same per-tick intake
rate, not by better intake.

Both learners react about 4 times as often as random per tick (G4 already did), but 29-44% of their reactions are
negative. Nearly all events come from the assay body (slot 0 in all 128 worlds):
* assay-body chem per agent-episode: Step 1 2.54 / 1.74, G4 1.32 / -0.63, random 0.41;
* novice: about 0.

**Diagnosis.**
* The learner has learned "react more" and, with the bonus, "talk less", but not "react on the right species".
* For the assay body, the right species is visible in its own observation: the grid assay channel is
  log2(1 + best releasable energy) / 8, inside its radius. Yet the learned assay body gets about 2 per
  agent-episode, against the Track D expert's 509 on the same worlds.
* So the bottleneck is mapping that observation to targeted GRASP / REACT, not exploration of the reward rate (the
  bonus did not raise the per-tick event rate).

**Track D split (lead's point 3).** `l1ir_cb/trackd_split.json`; validation, 1 episode per world per condition.

| condition | team | expert (assay body) | novice |
|---|---|---|---|
| with channel | 777 [625, 941] | 506 [412, 605] | 271 [193, 353] |
| channel cut | 531 [426, 642] | 509 [415, 608] | **22 [-15, 67]** |

* The novice acts on its OWN perception (`trackd_l1i.Perceiver`): the cells within its profile radius, with species
  masked by its profile; blocked; other agents within its radius; its heading, energy, last energy change, last_ok
  and carry; and the frames delivered to it. It adds unbounded cell memory and path integration of its own moves.
  It uses no hidden parameter and does not read the transition.
* Two differences from env.observe: it sees EXACT matter counts and energy, where observe gives log-compressed
  values, and its memory is explicit.
* Without the channel it reaches only about 22 (CI includes zero). The 531 is almost entirely the expert (the
  assay body). The expert's design knows the world's fuel species and unit count (privileged design); the assay
  channel in its observation carries that information only indirectly.
* So "an observation-only policy reaches ~500 on L1i-r" is not established by G3. What is established is that an
  observation-plus-memory NOVICE reaches about 22 without a channel. Whether an observation-only ASSAY body can
  approach the expert's 509 is exactly what the capacity diagnostic below would test.

**Artifacts.**
* Small, committed: `crucible6/evidence/raw/M3-L1ir-countbonus-20261207/` (per seed: eval_final.json, meta.json,
  curve.jsonl, train.log, SHA256SUMS; eval and stdout logs; lifetime_intake_check.json; trackd_split.json;
  MANIFEST.sha256).
* Full, with checkpoints: GitHub pre-release `c6-m3-l1ir-countbonus-evidence-20261207` (target c6/el5 2843180ce),
  asset `c6-m3-l1ir-countbonus-raw-20261207.tar.zst` (136,011,102 bytes, sha256
  432890030fe9a1fe8cdeaeaa92cf357b5ec1ca1bfa3bbe1fa5d2ad34a4944ef7; download re-verified, 43 entries).

**Process note (test suite).** The full suite was not run before the pushes of b2b8fab71, 533d45a1f and
2843180ce; only the pop / DP / predict / count-bonus files were. Run afterwards, it showed two failures from my
code:
* tests/test_iso_bundle.py: count_bonus was imported lazily inside PopLearner, so `import crucible6.learn` did not load
  a module the learner closure declares. Fixed with a top-level import.
* tests/test_learn_count_bonus.py::test_no_evaluation_code_refers_to_the_bonus: evaluate_run passed meta's
  count_bonus flag when rebuilding the learner. A checkpoint loads only into a learner whose header matches, and the
  header declares the bonus. Fixed by moving the rebuild into `learner_from_meta` (shared with --resume).
  * A new test, test_acting_does_not_depend_on_the_bonus, checks that the same parameters give identical actions,
    log-probs and values whether the bonus is declared or not.
  * So the Step 1 evaluation, which used the old code path, did not use the bonus.

The third failure was C6-TEST-1. Its root cause is now found: tests/test_contract_basics.py leaks jax_enable_x64.
The learning check now runs in a fresh interpreter (DEFECTS.md). The full suite after the fixes is reported in the commit message.

**Proposal (lead decides between (A) defer and (B) one more targeted step; nothing launched).**
* **(B)(i) Capacity diagnostic, behaviour cloning. Recommended first.**
  * What it does: clone the Track D pair, channel cut (no channel, like the no-channel arm), into the SAME
    FactorisedActorCriticGRU with the SAME observation encoding (`m3_pilot.HP`, conv 8, GRU 128), one network per
    body. The target is the scripted action per tick given the body's own env.observe output (silence delivery);
    symbols are trained to silence.
  * Data: 256 L1i-r training worlds, one episode each, about 300 ticks x 2 bodies (about 150k steps per body;
    float16 storage, about 1.5 GB).
  * Training: recurrent cross-entropy on 64-tick sequences with episode-start resets, Adam 3e-4, about 3,000
    steps.
  * Evaluation: `evaluate_run` C0 on the 128-world validation pool.
  * Status: a diagnostic only. It is never an L-test arm and never evidence of independent discovery (Track D rule).
  * Cost: about 3 h to implement and test, plus about 1.5 h of compute on 8 CPUs for both clones.
  * Caveat: the expert's design knows the fuel species and unit count, which its observation carries only
    indirectly (through the assay channel). A low clone score is therefore ambiguous between capacity and missing
    information. To separate the two, the clone is trained twice:
    * (i-a) observation only;
    * (i-b) the same, with those two privileged quantities appended to the vec input. Diagnostic only; about
      +40 min of compute.
  * Frozen reading (assay-body chem per agent-episode on validation, C0):
    * (i-a) >= 255 (50% of the expert's 509): the network and encoding CAN represent an observation-to-intake
      policy on these worlds, so the bottleneck is reinforcement learning (credit / discrimination);
    * (i-a) <= 51 (10%) and (i-b) >= 255: the representation is adequate, but the observation does not readily
      give what the expert knows, so the level is harder from observation than G3 suggested;
    * (i-a) and (i-b) both <= 51: the network / encoding is inadequate, so the bottleneck is representation;
    * anything else: inconclusive, report.
  * The novice clone is reported but not read (its scripted reference is about 22).
* **(B)(ii) The learner change after (i).**
  * If (i) says representation: widen the encoder, conv_channels 8 -> 32 (the PPOHParams default; everything else
    unchanged), on the no-channel arm.
    * Evidence: the learned assay body reacts 4 times as often as random, but 29-36% of its reactions are
      negative (12 of 41 and 20 of 56 on validation). It gets about 2 per episode against the expert's 509, although
      its assay channel indicates which species is fuel.
      With 41 input channels squeezed into 8 conv features, the assay channel competes with 40 others.
    * Cost: about 2.5x slower per update, 2 seeds x 20.48M, about 2.5-3 h on 16 CPUs.
    * Pass condition: as Step 1's frozen (c).
  * If (i) says reinforcement learning: the next single change is the update rule, not the network. The candidate
    is more PPO epochs per batch (2 -> 4, the L1 setting), and its evidence and cost would come with (i)'s result.
* **(A) Defer L3.** This is the fifth failed feasibility step (L1i 50M, curriculum, G4, Step 1; Step 0 was a check).
  If deferred, the negative result is fully documented here:
  * the level, its admission and gates;
  * the positive controls;
  * the power;
  * the trainer check;
  * the hypothesis test above.
  (B)(i) is cheap and its answer applies to every Track A experiment on these worlds (L1, L2, L3), so I would run it
  even if L3 itself is deferred.

## 13. (B)(i) behaviour-cloning capacity diagnostic: plan (D6-57 / D6-58), committed BEFORE the run

**Status.**
* DIAGNOSTIC, NOT TRACK A EVIDENCE. It is never an L-test arm.
* L3 stays DEFERRED. The lead decides between (ii) and (A) on the frozen reading below.

**Code.**
* `scripts/m3_bc_diagnostic.py`: collect, check-runpair, check-evaluator, train, evaluate, report.
* `scripts/m3_bc_run.sh`: the launcher.
* `tests/test_m3_bc_isolation.py`.

**Isolation (lead addition 1).**
* The clones, their data and their weights never initialise, warm-start or distil into any Track A learner.
* Every run directory the script writes has meta `{"diagnostic_only": true, "label": "diagnostic, not Track A evidence"}`.
* `m3_pilot.refuse_diagnostic` refuses such runs in:
  * `learner_from_meta`;
  * `evaluate_run`, and hence `m3_l3_score`;
  * `train --resume`.
* m3_pilot's CLI refuses `--diagnostic-privileged` for train and eval.
* Every clone checkpoint header carries `diagnostic_clone`, so it never loads into a registered PopLearner.
* (i-b)'s privileged inputs, and the (i-b) clone itself, need `--diagnostic-privileged` even inside the diagnostic
  script.
* All of the above is tested in `tests/test_m3_bc_isolation.py`.
* Raw outputs go to `/workspace/crucible6-runs/m3-pilots/bc/`. Committed evidence goes to
  `evidence/raw/M3-bc-diagnostic-20261207/`, with a README carrying the label.

**Teacher.**
* The Track D pair (`ref.trackd_l1i`):
  * the Expert is the assay body, slot 0;
  * the Novice is slot 1;
  * these slots hold in all 256 + 128 worlds used.
* The channel is cut: receivers are silent, as in the no-channel arm.
* The expert's naming is switched off, so the teacher's symbols are silence, which is the clones' symbol target.
* The pair is driven through the SAME functional env the learners use (`make_functional_v3`, team_intake, sequential
  order, silence frames: evaluate_run's C0 for the no-channel arm). The recorded observations are therefore exactly
  the learners' observations.
* Checks:
  * (a) The speaking teacher, driven this way, equals `trackd_l1i.run_pair(..., "ablated")` per world (expert chem,
    novice chem, ticks). This is run on the first 16 validation worlds; the smoke test matched on 4 of 4.
  * (b) The silent teacher's chem on all 128 validation worlds is reported as the reference. In the smoke test on 4
    worlds it was identical to the speaking teacher.
* Data:
  * training: the first 256 training-pool worlds;
  * HELD-OUT: the first 32 validation-pool worlds, never trained on.
  * Each world contributes one first episode, until world_done (at most 512 ticks). Observations are stored as
    float16.

**Student.**
* m3_pilot's no-channel PopLearner (independent groups: one FactorisedActorCriticGRU per slot, m3_pilot.HP with
  conv 8, GRU 128, vec 64, seed 0).
* (i-a) uses the observation only. (i-b) appends one-hot fuel species (8) and units / 2 to vec.
* Loss: recurrent cross-entropy on the teacher's action, plus the symbol head's cross-entropy against silence.
  Masked to alive ticks of the first episode, with the hidden state reset at t = 0.
* Change from the (B)(i) proposal, fixed here before the run: training uses FULL first episodes (padded to a multiple
  of 64), not 64-tick windows. The expert acts on its memory of fuel cells seen over the whole episode, and a window
  would cut that memory.
* Optimisation: batch 16 episodes, 3,000 Adam steps per body, lr 3e-4, global-norm clip 0.5.
* The FINAL parameters are used, with no early stopping or selection.

**Evaluator.**
* `make_rollout` re-implements evaluate_run's C0 for the no-channel arm, because evaluate_run cannot take (i-b)'s
  extra inputs:
  * same functional env and silence frames;
  * reset key 0;
  * per tick: key, k1, k2 = split(key, 3);
  * make_pop_act;
  * keys 1000 + e.
* Check, run before this plan (`bc/data/check_evaluator.json`): on Step 1 seed 0's registered checkpoint it
  reproduces evaluate_run's C0 agent chem EXACTLY (max abs diff 0; team 2.5586 both). The launcher reruns it.
* 2 sampled repeats are READ. A greedy rollout (argmax of both heads) is reported, not read.

**Read-outs.**
* ROLLOUT, read: assay-body chem per agent-episode, sampled, mean over 128 validation worlds x 2 repeats, for (i-a)
  and for (i-b).
* TF, read for (i-b)'s assay body: teacher-forced action-match accuracy (argmax = the teacher's action) on the 32
  HELD-OUT worlds' expert trajectories.
* Reported per body and per clone, not read:
  * per-step action cross-entropy, symbol CE, accuracy by action class (WAIT / MOVE / TURN / GRASP / REACT);
  * the same on the first 32 TRAINING worlds (fit vs generalisation);
  * greedy rollouts, novice and team chem, survival;
  * the majority baselines (see the caveat below);
  * the teacher references.
* The novice clone is reported, never read.

**Frozen reading** (`m3_bc_diagnostic.reading`, tested). The thresholds are 255 = 50% and 51 = 10% of the expert's
509 (channel cut, `trackd_split.json`). Applied in this order:
1. (i-a) >= 255: **RL**. The network and encoding represent an observation-to-intake policy, so the bottleneck is RL
   credit / discrimination.
2. (i-a) <= 51 and (i-b) >= 255: **INFORMATION**. What the expert uses is not readily obtainable from the observation.
3. (i-a) <= 51, (i-b) <= 51, and (i-b) assay TF accuracy < 0.6: **REPRESENTATION**.
4. (i-a) <= 51, (i-b) <= 51, and (i-b) assay TF accuracy >= 0.8: **COVARIATE SHIFT**. This is inconclusive about
   representation. Follow-up: one DAgger round, proposed and not launched.
5. Anything else: **INCONCLUSIVE**.

**Pre-registered caveat on the TF thresholds.**
* In the smoke data (4 training + 4 validation worlds), the expert's actions are 67-79% GRASP of the fuel species,
  5-17% REACT, and the rest MOVE / TURN.
* GRASP action ids are species-specific. A policy that knows the fuel species and always grasps it therefore gets
  roughly that fraction right, without representing anything else. So (i-b) TF >= 0.8 is weak evidence of
  representation, and 0.6 lies below this trivial baseline.
* The thresholds stay as the lead froze them. With the reading I report:
  * the held-out majority baselines (always the most frequent action id; the per-world most frequent action);
  * per-class accuracy, especially MOVE / TURN, the navigation part.

**Compute.**
* CPUs: 24-39 and 80-95 (taskset), with four training jobs of 8 CPUs each. CPUs 40-55 are not used.
* Measured: about 1.36 s per step at 512-tick padding on 4 CPUs.
* Estimate: collection about 15 min, training about 50-70 min, evaluation about 10 min.

**Outputs.**
* `bc/data/`: teacher_*.json, check_*.json, train/ and val/ arrays with MANIFEST.json (sha256). The arrays are
  regenerable and are not archived.
* `bc/clone_{ia,ib}/`: meta.json, params_body{0,1}.msgpack, clone.msgpack, curve_body*.jsonl, train logs,
  evaluation.json.
* `bc/report.json`: the reading. SHA256SUMS are written after the final log line.

**Amendment D6-60.**
* Made by the lead at 13:38 UTC and committed at 13:42 UTC. Collection was still running, no training output
  existed, and `bc/` held only data/, run.log and launcher.stdout.
* In the "both rollouts <= 51" branch, the teacher-forced accuracy is now the NAVIGATION-class accuracy:
  * the MOVE / TURN_L / TURN_R action ids only;
  * on the steps where the teacher took one of those actions;
  * for (i-b)'s assay body on the 32 held-out worlds.
* The thresholds are unchanged: < 0.6 reads REPRESENTATION, >= 0.8 reads COVARIATE SHIFT.
* The navigation majority baseline is the fraction of those steps on which the teacher's action is the most frequent
  navigation id. If this baseline is >= 0.6, REPRESENTATION cannot be reached as defined, and the whole "both <= 51"
  branch reads INCONCLUSIVE, whatever the accuracy. This is my literal reading of "the branch reads INCONCLUSIVE".
  The thresholds are not adjusted afterwards.
* Also reported: the navigation majority baseline, overall accuracy, and per-class accuracy for each clone and body.
* Order of the reading (`m3_bc_diagnostic.reading`, tests updated):
  1. RL;
  2. INFORMATION;
  3. both <= 51 with navigation baseline >= 0.6: INCONCLUSIVE;
  4. both <= 51 with navigation accuracy < 0.6: REPRESENTATION;
  5. both <= 51 with navigation accuracy >= 0.8: COVARIATE SHIFT;
  6. otherwise: INCONCLUSIVE.
  Everything else in section 13 is unchanged.
* Pre-result fact about the teacher (smoke data only, 4 validation worlds): the navigation majority baseline of the
  assay body there is 0.62, so clause 3 may apply. The held-out value is read from the teacher data alone and
  reported with the result.

**Addendum to D6-60.**
* The lead clarified at about 13:45 UTC, and this was committed at 13:43 UTC.
* State of the run at that point: training had started at 13:42:25 (train logs exist), but no evaluation output
  existed. The reading uses evaluation outputs only.
* Clarification: a navigation majority baseline >= 0.6 blocks only REPRESENTATION. COVARIATE SHIFT stays readable.
* When the baseline is >= 0.6, the both-<=51 branch reads:
  * navigation accuracy >= 0.8: COVARIATE SHIFT;
  * anything else: INCONCLUSIVE.
* When the baseline is < 0.6, the branch is unchanged:
  * < 0.6: REPRESENTATION;
  * >= 0.8: COVARIATE SHIFT;
  * otherwise: INCONCLUSIVE.
* The thresholds are unchanged.
* This replaces my literal "the whole branch reads INCONCLUSIVE" above. `reading()` and the tests are updated.
* Held-out navigation majority baseline, from the teacher data only (validation data saved at 13:39):
  * assay body: 0.602 (MOVE 1,177 of 1,956 navigation steps; 19.7% of 9,954 alive steps);
  * novice: 0.486.
  So the baseline-blocked case applies to the assay body.
* Commits per phase:
  * teacher collection and training ran from fc1ab0e5c, with training code identical in b510d637b and in this
    commit;
  * evaluation and report run from this commit.

## 14. (B)(i) behaviour-cloning capacity diagnostic: result. Frozen reading: **INFORMATION**

**DIAGNOSTIC, NOT TRACK A EVIDENCE.**

**Commits per phase.**

| phase | time (UTC) | commit |
|---|---|---|
| launch | 13:36:41 | fc1ab0e5c |
| teacher collection and checks | 13:36-13:42:25 | fc1ab0e5c |
| D6-60 amendment | committed 13:42:13 | b510d637b |
| training | 13:42:25-14:49:24 | fc1ab0e5c |
| D6-60 addendum | committed 13:44, during training, before any evaluation output | 047c5f874 |
| evaluation and report | 14:49:24-14:51:10 | 047c5f874 |

* Between fc1ab0e5c and 047c5f874, only NAV_IDS, teacher_forced, reading and cmd_report changed in
  m3_bc_diagnostic.py. collect, train_body and the loss are byte-identical.

**Checks (all passed).**
* Driving the speaking teacher through the functional env equals `trackd_l1i.run_pair(ablated)` on 16 of 16 worlds.
  Its 128-world expert mean, 508.8, equals trackd_split's 508.8.
* The evaluator reproduces evaluate_run's C0 exactly on Step 1 seed 0 (max abs diff 0).

**Teacher references (silent teacher, channel cut).**
* Validation: expert 504.4, novice 21.8; mean episode 326 ticks.
* The 256 training worlds: expert 448.1, novice 46.9.

**Rollouts.** 128 validation worlds; the read column is sampled, 2 repeats; agent chem per agent-episode.

| policy | assay body (READ) [95% CI] | assay greedy | assay non-zero | assay survival | novice | team |
|---|---|---|---|---|---|---|
| clone (i-a), observation only | **28.7** [15.1, 44.3] | 10.2 | 15.2% | 159.0 | -2.6 | 26.1 |
| clone (i-b), + fuel species and units | **298.5** [227.9, 375.1] | 260.0 | 75.8% | 254.8 | -0.2 | 298.3 |
| Track D expert (silent teacher) | 504.4 | | | 315.1 | 21.8 | 526.2 |
| Step 1 RL learners, seeds 0 / 1 (section 12) | 2.54 / 1.74 | | | | about 0 | 2.56 / 2.20 |
| random | 0.41 | | | | | 0.19 |

**Frozen reading.**
* (i-a) 28.7 <= 51, and (i-b) 298.5 >= 255, so the reading is **INFORMATION**: what the expert uses is not readily
  obtainable from the observation.
* The navigation clauses are not reached. For the record: (i-b) assay-body navigation accuracy 0.668, against a
  navigation majority baseline of 0.602.

**Teacher-forced metrics.** 32 HELD-OUT validation worlds, assay body; the training-32 column shows the fit.

| clone | overall acc | CE / step | MOVE | TURN | NAV | GRASP | REACT | overall acc, training 32 |
|---|---|---|---|---|---|---|---|---|
| (i-a) | 0.733 | 1.328 | 0.796 | 0.508 | 0.681 | 0.707 | 0.891 | 0.994 |
| (i-b) | 0.884 | 0.438 | 0.740 | 0.558 | 0.668 | 0.927 | 0.978 | 0.989 |

* Baselines on the held-out assay body:
  * always the single most frequent action id: 0.165;
  * the per-world most frequent action: 0.822;
  * navigation majority: 0.602.
* Step counts: 9,954 steps in total; GRASP 6,353, REACT 1,645, MOVE 1,177, TURN 779.
* Symbol CE is about 0 for every clone: they are silent, as targeted.
* Novice (reported, not read):

  | clone | held-out acc | CE | NAV acc (baseline 0.486) | REACT acc |
  |---|---|---|---|---|
  | (i-a) | 0.703 | 2.235 | 0.414 | 0.950 |
  | (i-b) | 0.743 | 1.306 | 0.499 | 0.934 |

* Training: final training-batch accuracy 0.99-1.00 for all four bodies. Curves are in clone_*/curve_body*.jsonl.

**What the reading says.**
* Given the fuel species and the unit count, the same network and encoding (conv 8, GRU 128) closes the loop at 59% of
  the expert's intake (298.5 of 509). Navigation, approach, GRASP and REACT can therefore be represented and executed
  from this observation.
* Navigation is not what separates the clones: held-out navigation accuracy is 0.681 for (i-a) and 0.668 for (i-b).
* What separates them is grasping the right species: GRASP accuracy is 0.707 (i-a) against 0.927 (i-b); REACT 0.891
  against 0.978.
* Without the fuel identity, the observation-only clone reaches 28.7: 11-16 times the RL learners' assay body,
  but 5.6% of the expert.
* So L1i-r's difficulty for an observation-only learner lies largely in inferring which species is fuel.
  * The assay channel gives log2(1 + best releasable energy) / 8 per cell, which is not the species identity. The
    Track D expert gets the identity by design.
  * Even dense per-step supervision from an expert on 256 worlds does not teach this network that inference well
    enough to feed in closed loop.
  * This is a fact about the level and its positive control, not about PPO credit assignment.

**Caveats.**
* Both clones fit their training worlds almost perfectly (teacher-forced 0.99) but reach only 0.73 / 0.88 on held-out
  worlds. With 256 demonstration worlds, part of (i-a)'s deficit may be data rather than information. The frozen
  reading says "not readily obtainable" and does not separate the two.
* The assay body's survival is 159 ticks for (i-a), against 255 for (i-b) and 315 for the teacher. Its rollout
  failures compound: it grasps the wrong species and stays hungry.

**For the lead's (ii) vs (A) decision.**
* Neither of my (ii) options targets INFORMATION. The wider encoder was for REPRESENTATION; more PPO epochs were for
  RL.
* G3's positive control (531 with the channel cut) rests on privileged design knowledge, and an observation-only
  clone of that expert gets 28.7. My recommendation is (A): defer L3.
* Any L3 revisit would first need a level whose fuel identity an observation-only body can obtain, with a matching
  positive control. That is a level-design question, not a learner change.

**Artifacts.**
* Small, committed: `crucible6/evidence/raw/M3-bc-diagnostic-20261207/` (README with the label, report.json,
  evaluation.json and meta.json per clone, curves, logs, teacher and check JSONs, data manifests, the run's SHA256SUMS,
  MANIFEST.sha256).
* Full, with the clone weights: GitHub pre-release `c6-m3-bc-diagnostic-evidence-20261207`, asset
  `c6-m3-bc-diagnostic-raw-20261207.tar.zst` (5,590,230 bytes, 53 entries, sha256
  2f90554e6525c23d4efb4274b2f63471e85a78964887fe0cdfde5fc81c9aaf01). It excludes the regenerable teacher arrays
  (about 3.8 GB), whose sha256 values are in the data manifests.

**Process note.** The archive compression (zstd) ran without taskset, here and in my earlier M3 archive steps. My
shell's affinity is 0-111, so those short compression jobs may have touched CPUs 0-23 / 56-79. From now on archives
are compressed under taskset -c 24-39.
