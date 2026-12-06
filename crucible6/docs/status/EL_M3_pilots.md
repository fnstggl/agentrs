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
