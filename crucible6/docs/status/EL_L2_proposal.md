# L2 proposal: prediction and intervention on a discoverable hidden mechanism (workstream EL, 2026-12-08; branch c6/el10)

**Status: PROPOSAL.**
* Nothing is registered or run for evidence.
* The development-pilot gate (section 6) is FROZEN in the commit that adds this file. That commit is pushed before
  any pilot runs.
* Development pilots are development data only. They are capped at **60 CPU-h**, pool building included; the plan
  needs no new pools. Lanes: CPUs 40-47 only, under taskset (until the lead widens them).
* The pilots are scored only with WS-N's evaluator code (`crucible6.evalx.l2`) at a recorded commit. EL writes no
  evaluator code.

L2 (MASTER_SPEC): "A learner improves prediction and intervention performance on discoverable hidden mechanisms."
Contract v4 7.2. Prior work and rulings:
* EL_L2_design.md (D6-72);
* EL_L2_learner.md, the learner side (D6-77: stride 4, shared population, M4-thermal-L2 pools, action-blind
  reported on 2 seeds);
* CD_L2_family.md, the world variant (D6-76, D6-78);
* D6-74, the evaluator rulings.

## 1. Claim

* **Track A.** A recurrent PPO population learner with a declared prediction head is trained from random
  initialisation on M4-thermal-L2 worlds. It learns from two things only:
  * the declared resource signal `intake`;
  * its head's self-supervised loss on its own observations.
* Afterwards, on sealed worlds it never saw, it is better than the controls at two things:
  * **P:** predicting its own coarse observation bins after its own planned actions, at the entries that the hidden
    mechanism decides;
  * **I:** gaining chemical energy through the mechanism-gated reactions.
* Both halves gate (D6-72 ruling 3). If only one passes, L2 is recorded as not passed and the passing half is
  reported.
* **Scope labels:**
  * P is learning to predict from the learner's own observations. No evaluator score reaches training.
  * P is measured on evaluator-constructed experiment states (the lab query source). These differ from the learner's
    training distribution (D6-74 ruling 5).
  * I is under the intake resource signal: a resource-signal claim, like L1-C.
  * The mechanism is M4-thermal only (D6-74 ruling 6).
  * The world property behind I is that never applying heat yields no positive net intake (D6-76 ruling 2). It is
    not that the target never fires without the agent.

## 2. Worlds

* **Family.** `gen.l2.family_config_l2("M4-thermal-L2")`: 12x12 grid, 2 agents, 6 species, 3 reactions,
  deposit_fraction 0.05, horizon 512. MEASURE noise is off (`m4.measure_noise` 0; D6-72), so C6-ISO-16/17 are not on
  this path.
* **Interface.** Observation 7x7x36 grid plus a 183-vector, 56 actions, utterance bandwidth 2. It is identical to
  plain M4-thermal.
* **Intake chain** (CD_L2_family section 1): load the target's reactants into a cell, heat it until the hidden
  program lets the spontaneous target fire, grasp the product (fuel), then REACT a gated reaction.
  * Admission checks S1 / S2 / D1 / D2 plus the N13 gate (k = 4), under the L2 reading of check (c).
* **Development pools** (WS-CD; reused, no new pools; raw: /workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777/).
  The .npz files hold hidden programs and stay out of the repository.

  | pool | worlds | seeds | content sha256 |
  |---|---|---|---|
  | training | 64 | dev_seeds_l2, tag l2-dev/v1, train split | a1bb0b07a23391aba83b6caa35c83ff0ecb7ecc3338c07ef633380cc2176ac91 |
  | validation | 16 | dev_seeds_l2, tag l2-dev/v1, val split | 858916957f362a7ea99d9f13d97b133f5612ea72d58478b2cea8cb01f71ec0fc |
  | shuffled-mechanism training | 320 = 64 x (own + SHUFFLE_K 4 programs) | built from the training pool | 795ed361c5a9c46f7bf9dadaae0e80d9bdc3269e2c6725af4d86068d08f0cf6e |

  * The pool data is `gen.l2.pools.load`; content hash = sha256 of `l1a2_sealed.pool_bytes`.
  * The validation worlds are used ONLY for scoring development pilots. A registration mints fresh sealed SAME and
    NOVEL-PARAM sets after training (section 7).
* **Curriculum stage-1 worlds** (curriculum arm only; section 3): plain M4-thermal, 64 development worlds,
  `families4.dev_seeds("M4-thermal", 64, tag="l2/train-dev/v1")`, content
  455dee1eb856a3e9812a7cf608279180e0cd5d19ab0731e65991831494cd5c31. They were built for the throughput measurement;
  no extra cost. These worlds have the same interface as M4-thermal-L2. Their agent REACTs are ungated, so intake
  needs only gather-and-react.

## 3. Learner and arms

**Learner** (`scripts/l2_train.py`, EL_L2_learner.md):
* `PopLearner`, population **shared** (D6-77 decision 2): one parameter set for both agent bodies.
* PPO is `l1_common.PPO` (lr 3e-4 annealed over the planned updates, entropy 0.05, 4 epochs x 4 minibatches,
  64-step rollouts, GRU 128, conv 16, vec 64). Symbol-entropy coefficient 0.005. 64 world slots per update
  (8,192 agent-steps). 4 XLA devices x 2 threads on 8 CPUs.
* **Prediction head** (contract v4 7.2):
  * auxiliary-loss coefficient 0.5, 4 bins;
  * training horizons **(1, 2, 4)**, equal to the registered query horizons (QuerySpec);
  * the loss uses windows starting at every 4th step: **pred_stride 4** (D6-77 decision 1);
  * training targets are generic: every window cell and every channel, NOT the evaluator's registered cells.
* Training uses only the agent's own observations, its own actions and the declared signal. No evaluator output,
  hidden param or ground truth reaches training.
* R2 crash resume.
* **Runner flags used by the pilots** (`scripts/l2_train.py`):
  * `--family M4-thermal-L2`, which reads WS-CD's saved development pool;
  * `--shuffled`, which builds the shuffled pool with `gen.l2.shuffled_pool`;
  * `--init-from RUN`, the curriculum stage-2 start;
  * `--pred-stride`;
  * `--transition-store 16`.
  * `scripts/l2_store_export.py` writes the v1 store.
* **Recurrent state.** It is reset at every episode start (the `first` flag), and no world identity reaches the
  learner: its inputs are the observation grid and vector and `first`. This matters most for the shuffled arm, where
  each world's 5 programs recur in a fixed period-5 order (D6-76). A runner test checks it before any pilot.

**Arms** (from scratch unless stated):

| arm | role in the full design | what differs |
|---|---|---|
| **predictive** (from scratch) | candidate | the learner above |
| **curriculum** (declared now, the single allowed within-M4 curriculum arm, D6-72 ruling 4) | candidate if the gate selects it | stage 1: 370 updates (3.03M agent-steps) on plain M4-thermal (lr annealed over stage 1); stage 2: from stage 1's final parameters with fresh Adam, the predictive arm's L2 training |
| **model-free** | I control; its frozen representation feeds WS-N's model-free probe (a P control) | predictive=False |
| **shuffled-mechanism** | P and I control | trained on the shuffled pool: each episode of a world draws one of its 5 programs; no stable mechanism (CD_L2_family, contract 7.1) |
| **action-blind** | REPORTED only, 2 seeds, stride 4 (D6-77 decision 4) | the head's plan is always WAIT (memory-only P baseline) |

The registered candidate is either the from-scratch or the curriculum arm, never both. The development gate decides
which (section 6). The scope note says whether a curriculum was used.

## 4. Metrics (the evaluator's, D6-74; computed only by `crucible6.evalx.l2`)

* **P, primary: per-entry P on discriminating queries from the lab source.**
  * Score: the mean log-likelihood `log max(p, 1e-6)` of the realised bin.
  * Entries: the registered entries (front-left, front and front-right cells x the target's product channels and heat
    x h in {1, 2, 4}).
  * Restricted to discriminating queries, and within them to the entries where at least one identifiability
    alternative's realised bin differs from the true program's (the entries the mechanism decides).
  * Query-level discriminating P and unfiltered P are reported, as are P on the LearnerActor and random fork sources.
* **I, primary: the agent's signed credited chemistry**, summed over its REACT events of the reactions in
  G ∪ {target}, with no sign flips.
  * G is `gen.l2.gated_reactions`, evaluator-side.
  * Unit: per agent-episode.
  * The learner acts with its own policy (`LearnerActor`) for 512-tick episodes. The pilots use 2 episodes per world
    (actor seeds 0 and 1).
  * Credit from G only and from the target only are reported. So are heat moved, REACT counts, intake over all
    reactions and survival.
* **P gating controls:** frozen (the learner's head at initialisation), model-free probe, shuffled-mechanism,
  persistence, marginal and conditional marginal.
  * The marginals and the k-NN are fitted on a transition store built from TRAINING episodes only (D6-74 ruling 8).
  * Format: crucible6/l2-transition-store/v1, exported from the predictive run's learner-side store; key and target
    cells are the registered cells; training-pool seeds are in the header.
  * The k-NN is reported, not gating.
* **I gating controls:** random, frozen, WAIT-only and shuffled-mechanism.

## 5. Development pilots (configurations FIXED here)

* All pilots train on the 64 development training worlds (the shuffled arm on the shuffled pool built from them).
  They are scored on the 16 development validation worlds.
* Learner seeds 0 and 1 are development seeds. A registration uses fresh seeds.
* Budget: 1,220 updates = 9,994,240 agent-steps per run (10M); lr annealed over 1,220.
* Checkpoints every 50 updates. Scored at u = 400 and the final u = 1,220 (A7: u = 400 only). A3 and A4 are also
  scored at the end of stage 1, before any L2 training.

Runs, in **priority order**:

| id | arm | seed | training | est. CPU-h |
|---|---|---|---|---|
| A1 | predictive, from scratch, + transition store (k = 16 per device per update) | 0 | 10M on L2 | about 6.5 |
| A2 | predictive, from scratch | 1 | 10M on L2 | about 6.5 |
| A3 | curriculum | 0 | 3.03M M4-thermal + 10M L2 | about 8.5 |
| A4 | curriculum | 1 | 3.03M M4-thermal + 10M L2 | about 8.5 |
| A5 | model-free, from scratch | 0 | 10M on L2 | about 3.5 |
| A6 | shuffled-mechanism, predictive, from scratch | 0 | 10M on the shuffled pool | about 6.5 |
| A7 | predictive, from scratch, **pred_stride 1** | 0 | planned 1,220 updates, stopped at 400 (3.28M; lr schedule identical to A1's) | about 5.4 |
| scoring | P (lab, LearnerActor and random sources) and I | | evalx.l2 | about 5 |
| **total** | | | | **about 50** |

* Cost basis: the measured stride-4 cost was 0.56 CPU-h per million agent-steps with 2 horizons (EL_L2_learner
  section 3). With 3 horizons it is estimated at about 0.65 (stride 1: about 1.65). Model-free is 0.35.
* **Cap rule.** Before each run, if the CPU-h already used plus the run's estimate would exceed 55 (5 kept for
  scoring), that run and every later one are not started.
  * CPU-h is counted as wall time x 8 for every process, pool loading and scoring included.
  * Dropped runs are reported.
* **No tuning.** Nothing is tuned after seeing pilot data. Every configuration that is run is reported, with its
  CPU-h.

**Scoring procedure for the pilots (development).**
* A development-only driver sits next to the outputs, as WS-N's `dev_eval.py` does:
  `evidence/raw/L2-EL-dev-<date>/dev_score.py`.
* It only calls `crucible6.evalx.l2`, at a recorded commit: `evaluate.evaluate_P` with `predictors.LearnerPredictor`
  and WS-N's baseline predictors, and `evaluate.evaluate_I` with `rollout.LearnerActor`.
* It adds no metric, filter or statistic.
* If WS-N's per-entry P or the revised I definition (D6-74 rulings 3 and 4) is not in feat when the pilots finish,
  scoring waits and the lead is told.
* Outputs go to /workspace/crucible6-runs/l2-el-dev/, with SHA256SUMS last. Small copies are committed.

## 6. Development-pilot gate (FROZEN in this commit, before any pilot runs)

**Quantities**, on the 16 development validation worlds, `crucible6.evalx.l2` at a recorded commit, with the default
QuerySpec, ForkQuota and Sources:
* **P_e(X):** the primary per-entry P of predictor X on discriminating lab-source queries (section 4), overall and
  per world.
* **I(X):** mean I per agent-episode with X acting (section 4), overall and per world. There are 2 episodes per world
  (LearnerActor seeds 0 and 1).
* **Controls for P_e:**
  * persistence;
  * conditional marginal;
  * marginal (both marginals fitted on A1's training-episode store);
  * frozen: the arm's own seed at initialisation, `init.msgpack`.
* **C\*(A, s):** the control with the highest overall P_e for that comparison.

**For an arm A in {from scratch (A1, A2), curriculum (A3, A4)} and a seed s, at the final checkpoint (u = 1,220):**
* **G-P(A, s):** both of the following.
  * delta P = P_e(A_s) - P_e(C\*) is at least +0.05 nats per entry.
  * The per-world delta P against the same C\* is positive in at least 75% of the validation worlds that have at
    least one mechanism-decided entry.
* **G-I(A, s):** both of the following.
  * I(A_s) is at least 1.0 energy unit per agent-episode. Random, WAIT-only and the untrained learner give 0
    (WS-N's development data).
  * The world-mean I is positive in at least 3 of the 16 worlds.
* **Arm A passes** iff G-P and G-I both hold for both of its seeds.

**Decision:**
* **PASS, from scratch registered:** the from-scratch arm passes.
* **PASS, curriculum registered:** the from-scratch arm fails and the curriculum arm passes. The scope note then says
  a curriculum was used.
* **FAIL:** otherwise.
  * No L2 registration on this design. The result is documented as development data.
  * No second pilot without a new proposal.
  * If only P or only I passes for an arm, that is reported as such.
* **Stride (D6-77 decision 1):**
  * pred_stride 4 is kept iff P_e(A1 at u = 400) >= P_e(A7 at u = 400) - 0.02 nats.
  * Otherwise stride 1 is proposed for the registration, with its cost.
  * If A7 was dropped by the cap rule, stride 4 is kept and that is stated.
* **Development statistics.** The gate uses point estimates and world counts only. Bootstrap CIs need the evaluator's
  statistics code, which WS-N is building. They are reported if available, never gating here.

**Reported, never gating:**
* the shuffled-mechanism run A6 vs A1 (P_e and I, seed 0), which previews the main contrast;
* model-free A5 vs A1 on I (does the head help or hurt intake);
* the k-NN predictor's P (fitted on A1's training-episode store). The action-blind arm is not piloted: it costs a
  run and is a reported arm of the full design;
* query-level and unfiltered P;
* P on the LearnerActor and random fork sources;
* I from G only and from the target only, heat moved, REACT counts, survival;
* P_e and I at u = 400; for A3 and A4, also at the end of stage 1 (before any L2 training);
* training curves (intake, prediction loss, entropy), action histograms, CPU-h per run.

**Why these thresholds.**
* WS-N's M4-thermal development data put the controls far below 0 per entry: persistence -0.712, conditional
  marginal -0.624, marginal -0.758, uniform -1.386. A learner that has seen the gate respond to its own heating should
  beat the best of them on the entries the mechanism decides.
* +0.05 nats per entry is a modest, detectable margin. The 75% world rule guards against one or two worlds carrying
  it.
* For I, every baseline is exactly 0, so any reliable positive gated intake shows that the chain was learned. At
  least 1 unit per agent-episode with at least 3 positive worlds is the smallest such signal.
* These are development thresholds. Registration margins are fixed from the pilots' effects and variances (MDE80)
  before registration.

**What a FAIL would mean.** At 10M agent-steps in these worlds, this learner does not learn the gated chain or the
gate's response. That is the L1 level-3 risk. It would not show that L2 is unreachable: longer budgets, a different
curriculum, or the L4 transfer route within v4 would each need a new proposal.

## 7. Evidence design (sketch; numbers fixed after the gate; the lead registers)

* **Pools** (built at registration by WS-CD, `scripts/l2_pools.py`):
  * **Training pool size: 256 worlds** (D6-78 ruling 5 leaves it to this gate). The pilots train on 64. If an arm
    passes on 64 worlds, 4x more worlds at registration only widens the training distribution. 1,024 is not
    needed.
  * Sealed SAME 128 and NOVEL-PARAM 128, and the shuffled pool from stored candidates.
  * Shuffle readiness is required on the training pool and on SAME, not on NOVEL-PARAM (D6-78 ruling 2). The scope
    note says so.
  * The split configurations' admission cost is being re-measured by WS-CD (D6-78; about 540 CPU-s per NOVEL-PARAM
    training world before the fix). The pool cost is stated at registration.
  * The sealed sets are minted by the evaluator after training, as for L1-C and L4-T. The evaluator's statistics,
    sealed minting and jail integration are WS-N's (D6-74 ruling 7).
* **Arms:**
  * the gate's candidate (from scratch or curriculum), model-free and shuffled-mechanism, 5 fresh seeds each;
  * action-blind, 2 seeds, reported;
  * the budget per seed is fixed from the pilots (20M is the working assumption).
* **P gating:** per-entry P of the candidate minus each P control (frozen, model-free probe, shuffled-mechanism,
  persistence, marginal, conditional marginal), each with a hierarchical CI lower bound above the margin, Holm over
  the tests, and a seed sign rule. Reported separately per split (SAME, NOVEL-PARAM); the claim names the split(s)
  that pass.
* **I gating:** I of the candidate minus random, frozen, WAIT-only and shuffled-mechanism, with the same statistics.
  Plus contract 7.2's learning-curve condition: I(trained) > I(init).
* **Splits:** subject to the power precondition (section 7a).
* **Cost at 20M per seed, stride 4:**

  | item | CPU-h |
  |---|---|
  | candidate (5 x 13) | 65 |
  | model-free (5 x 7) | 35 |
  | shuffled-mechanism (5 x 13) | 65 |
  | action-blind (2 x 13) | 26 |
  | pools | per WS-CD's re-measurement (D6-78) |
  | evaluation | about 15 |
  | **total, pools excluded** | **about 205** (about 490 at 50M) |

## 7a. Power precondition per sealed split (added for D6-79, before any learner result)

This section was added at the lead's request (D6-79). It was committed while the pilots were training and before any
pilot had been scored. Sections 5 and 6 (the pilots and the gate) are unchanged.

**What is measured.** On development worlds of each split design (SAME = the training configuration; NOVEL-PARAM =
WS-CD's test configuration). At least 16 worlds per split.
* WS-N measures it with the registered QuerySpec, ForkQuota and Sources and the evaluator's baseline predictors only:
  no learner, before registration.
* **D(split):** the expected number of mechanism-decided registered entries (the entries P_primary averages over) on
  a 128-world sealed set. It is the per-world mean on the development worlds x 128.
* **W(split):** the fraction of development worlds with at least one mechanism-decided entry.
* **Q(split):** persistence's P_primary.

**The precondition holds for a split iff all of:**
* D(split) >= 1,000;
* W(split) >= 0.5;
* Q(split) <= -0.10 nats per entry, and Q(split) <= -2 x delta_P (the registration margin). Then a learner can beat
  persistence by the margin without being near the 0-nat ceiling.

For reference, WS-N's plain M4-thermal check found about 200 decided entries on NOVEL-PARAM, with persistence at
-0.023. That would fail.

**What happens:**
* **SAME fails:** no L2 registration on this design. P cannot be tested on the training distribution's sealed worlds.
* **SAME holds and NOVEL-PARAM fails:**
  * (i) If WS-N's declared lab-source extension (to reach NOVEL-PARAM gates) exists before registration, it is
    applied to both splits and the precondition is re-measured.
  * (ii) If NOVEL-PARAM still fails, **L2 is registered on SAME only.** P and I both gate on SAME. NOVEL-PARAM is
    evaluated with the same code and reported with its CIs, never gating.
  * The scope note then says that generalisation to novel parameter values is not established. It also gives the
    reason: the NOVEL-PARAM query set lacked power.
* **Both hold:** both splits are tested. L2 passes on a split iff both halves pass on that split. The claim names
  the split or splits.

**Why SAME-only rather than blocking** (my argument, made before any learner result):
* Contract 7.2 asks for testing on SAME and NOVEL-PARAM. Reporting NOVEL-PARAM with the registered code keeps that
  test.
* A gate on a split whose query set cannot separate a learner from persistence would make the L2 verdict a statement
  about query coverage, not about the learner. A PASS there would be uninterpretable and a FAIL uninformative.
* Blocking registration until the query source reaches NOVEL-PARAM gates would delay the SAME test, which is
  informative now, without making NOVEL-PARAM any more informative.
* The restriction is fixed before any learner result and depends only on baseline measurements. It cannot be chosen
  after seeing which split a learner passes.

**I's own precondition is not needed.** Its baselines are exactly 0 and its power does not depend on the query
source. It still gates only on a split where P can also be tested, because L2 requires both halves on the same
worlds.

**The store and the head horizons (D6-79 item 1).**
* L2 runs set TransitionStoreSpec(horizons = (1, 2, 4)) (`scripts/l2_train.py` uses the head's horizons).
* The k-NN baseline therefore covers the registered h = 4. A1's identity records it.
* The head's own training horizons are (1, 2, 4), as declared in section 3.

## 8. Known failure modes

* **No intake learning.** The chain is long: load, heat, grasp the product, react. Exploration rarely completes it,
  and every baseline gets 0. This is the main risk, and the curriculum arm is the declared hedge.
* **The head learns the dynamics but not the gate.** If the agent rarely heats loaded cells, its training data hold
  no gate events. P_e then cannot beat the conditional marginal on mechanism-decided entries. G-P catches this.
* **Persistence-like heads.** Most entries do not change, so a head can look good by predicting "no change". The
  primary per-entry P counts only the entries the mechanism decides, which removes that advantage.
* **Shuffled-arm leakage.** If the learner could identify a world's program from its period-5 order, the control
  would not be a control. The recurrent state reset and the absence of world identity are tested.
* **Stride 4 underfits the head.** The A7 comparison decides.
* **Curriculum transfer is negative.** Stage-1 habits (ungated REACT on carried matter) are unprofitable in L2 under
  S1. A3 and A4 report I at the end of stage 1, and the gate compares the arms on equal L2 budgets.

## 9. Lessons carried over

* Freeze the gate before data. Report every configuration. No second pilot on a FAIL without a new proposal (L1-V,
  L4).
* Keep the scorer out of the learner's hands: the evaluator code is WS-N's. The pilots use it at a recorded commit.
* Provenance: every run records its code trees, dirty digest, pool content hash and learner header (R2 identity).
  Every output directory gets SHA256SUMS last.

## 10. Development pilots: result. Gate: **FAIL** (development data only)

**Pilots run (all 7, none dropped by the cap rule).** CPUs 40-47; 48-55 added mid-run under D6-80.

| id | arm | seed | agent-steps | CPU-h |
|---|---|---|---|---|
| A1 | predictive, + store | 0 | 10.0M | 6.9 |
| A2 | predictive | 1 | 10.0M | 6.3 |
| A3 | curriculum | 0 | 3.03M + 10.0M | 2.5 + 7.0 |
| A4 | curriculum | 1 | 3.03M + 10.0M | 2.3 + 7.1 |
| A5 | model-free | 0 | 10.0M | 3.5 |
| A6 | shuffled-mechanism | 0 | 10.0M | 6.3 |
| A7 | predictive, stride 1 | 0 | 3.28M (stop at 400 of 1,220) | 5.1 |

Scoring used `crucible6.evalx.l2` at feat 6661ce1a0 (merged with c6/el10 in a local scoring worktree).
* P of every learner snapshot came from a JailedPredictor, rebuilt from the snapshot header and the run's
  identity.json. Baselines and I were in-process.
* 16 development validation worlds; 7,232 queries, 2,309 discriminating, **4,218 mechanism-decided entries** (primary,
  lab source). Random-source queries: 0 of 2,112 discriminating.
* **CPU: 55.3 of the 60 CPU-h cap.**
  * training 46.9;
  * scoring 4.7;
  * scoring development overhead 3.7 (a stalled smoke test, jail probes);
  * itemised in `ledger_total.json`.

**Gate (section 6), at the final checkpoints:**

| arm | seed | P_e (arm) | best control C\* | delta P | worlds positive | G-P | I per agent-episode | worlds with I > 0 | G-I |
|---|---|---|---|---|---|---|---|---|---|
| from scratch | A1 | -1.392 | persistence -0.886 | -0.506 | 2 / 16 | fail | 0.000 | 0 | fail |
| from scratch | A2 | -1.353 | persistence -0.886 | -0.467 | 3 / 16 | fail | 0.000 | 0 | fail |
| curriculum | A3 | -1.471 | persistence -0.886 | -0.585 | 3 / 16 | fail | 0.000 | 0 | fail |
| curriculum | A4 | -1.459 | persistence -0.886 | -0.572 | 3 / 16 | fail | 0.000 | 0 | fail |

**Verdict: FAIL.**
* Neither arm passes either half on either seed. No L2 registration on this design.
* No second pilot without a new proposal.
* The workers' query sets were checked identical.

**Stride (D6-77 decision 1):** P_e(A1 at u = 400) = -1.385 and P_e(A7 at u = 400) = -1.393. **Stride 4 is kept.**

**Reported, never gating:**
* **I is exactly 0 in every agent-episode of every learner checkpoint:** A1-A4 final and at u = 400, A3 and A4 at
  the end of stage 1, model-free A5, shuffled A6, frozen s0 and s1.
  * Random: -0.20 (ungated target REACTs at a loss). WAIT-only: 0.
* **Training never found intake.**
  * Mean credited chemistry per agent-episode over the whole of each L2 run: -0.02 to -0.04. The mean reward was
    positive in at most 2 of 1,220 updates.
  * Stage 1 on plain M4-thermal (ungated REACTs) found little more: +0.05 per agent-episode, positive in 50-61 of 370
    updates.
  * Policy entropy stayed near its initial level (about 7.1 with the symbol heads).
* **Survival.**
  * Every learner checkpoint, and the frozen network, dies after about 80 ticks per agent-episode (training episodes
    81-83 ticks). Random lasts 143, WAIT-only 300.
  * The agents spend their energy (heat moved about 10 per agent-episode, about 1.2 REACT attempts) and never
    experience the long load-heat-harvest chain.
* **P beyond the primary measure** (all P values are log-likelihood per entry or query):

  | predictor | primary per-entry | query-level discriminating | unfiltered |
  |---|---|---|---|
  | persistence | -0.886 | -0.217 | -0.144 |
  | conditional marginal | -1.211 | -0.288 | -0.160 |
  | marginal | -1.277 | -0.778 | -0.737 |
  | k-NN (A1 store) | **-0.855** | -0.565 | -0.543 |
  | uniform = frozen | -1.386 | -1.386 | -1.386 |
  | learners A1-A4 | -1.35 to -1.47 | -0.62 to -0.69 | -0.62 to -0.65 |
  | shuffled A6 | -1.494 | -0.659 | -0.667 |
  | A3 / A4 at end of stage 1 | -1.037 / -1.044 | -0.584 / -0.666 | -0.576 / -0.636 |

  * The heads learned generic dynamics: the training prediction loss fell from 1.37 to about 0.06. That beats
    uniform at query level but not persistence.
  * On the entries the mechanism decides, the heads are at or below uniform. The curriculum heads were better before
    their L2 training than after it.
* The k-NN over the training-episode store is the strongest predictor on the primary measure.
* A6 (shuffled) cannot be distinguished from A1, which is expected when neither has seen the gate work.

**What the FAIL means.**
* At 10M agent-steps on M4-thermal-L2, a Track A learner trained only on intake and its own prediction loss never
  produces a gated reaction in training.
  * Its agents die after about 80 ticks.
  * It never receives a positive intake signal.
  * It never observes the gate respond to its own heating.
* So neither half can be learned, and P on the entries the mechanism decides stays at the uniform level.
* This is the L1 level-3 risk, met before any test of prediction. The stage-1 curriculum on plain M4-thermal did not
  change it.
* It does not show that L2 is unreachable. It shows that this design never gives the learner the experience either
  half requires.
* Directions that would need a new proposal:
  * a world variant whose episodes start the agents with the kit and enough energy to run the chain (generator work;
    WS-CD has stood down);
  * a declared Track A exploration bonus (count bonus, as in the M3 pilots);
  * a much longer budget, unlikely to help while no reward event ever occurs.

**Deviations, all disclosed.**
* For D6-80 the serial orchestrator was replaced by a two-lane one (`pilots2.py`) while A2 was running.
  * A2 finished on its own. Its CPU-h comes from its R2 timing.jsonl.
  * 96-103 was not used for training: those CPUs are the hyperthread siblings of 40-47.
* The jailed predictor stalled on 128-query batches of 128-tick histories. Scoring used batch_size 32 (WS-N's jailed
  test value). The stalled smoke test cost 2.0 CPU-h of the cap.
* Scoring ran as 15 parallel workers, 2 CPUs each, on 40-55. Each worker regenerated the same deterministic query set
  (select_seed 20261208), verified identical at the merge.
* WAIT-only I used one episode per world (WAIT is deterministic).

**Records.**
* `evidence/raw/L2-EL-dev-20261208/` holds:
  * the driver, the wave script and the orchestrators;
  * the CPU ledgers;
  * gate.json and the per-worker P / I summaries;
  * worker logs;
  * per-run identity, meta, timing, curve and log files;
  * `MANIFEST.sha256` of the full raw directory.
* The full raw directory is /workspace/crucible6-runs/l2-el-dev (13 GB: checkpoints, state files, A1's transitions
  and store). Evaluator records with gate details stay in its private score directory.

**Not drafted:** a frozen procedure section. The gate failed.
