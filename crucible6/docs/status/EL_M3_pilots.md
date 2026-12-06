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
