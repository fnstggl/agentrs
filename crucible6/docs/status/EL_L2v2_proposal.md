# L2 proposal v2: prediction and intervention on a discoverable hidden mechanism (workstream EL, 2026-12-08; branch c6/el12)

**Status: PROPOSAL (documents only).**
* No training, scoring or pool building has been done for v2. The lead reviews this file before any CPU is spent.
* `EL_L2_proposal.md` stays the frozen record of v1 (development gate FAIL, D6-83; classification D6-84).
* The stage-0 gate (section 5) and the full development gate (section 6) are frozen in the commit the lead approves,
  before any v2 pilot.
* Pilots start only after the L4-T evidence run has finished (about 11:00Z). The lanes are confirmed by the lead then.

## 0. Why v1 failed, and what v2 changes

* **v1 result** (EL_L2_proposal.md section 10): no positive intake event in training. I = 0 in every agent-episode;
  P on mechanism-decided entries was at the uniform level.
* **Diagnosis** (WS-CD, docs/status/CD_L2_diagnosis.md; D6-84: insufficient learner capability, with one
  learner-configuration cause):
  * **Q1, the world is not the cause.** A privileged scripted agent starting exactly like a learner agent completes
    the gated chain in 31 of 32 worlds. It needs a median of 37 ticks and 123 energy, and has 190 left.
  * **C6-GEN-1:** one world (val 6) lacks the matter for one chain. Admission check S2 tests presence, not
    quantity.
  * **Q2, the speech heads drained the learner.** The untrained learner died after about 80 ticks because its two
    near-uniform symbol heads spoke about 80% of the time, at utter_cost 1. That cost 1.57 energy per tick, 42% of its
    spending. Silenced, it lives 139 ticks; random lives 145.
  * **Discovery is the bottleneck.** The chain is about 37 specific actions with the only reward at its end. Every
    partial attempt that REACTs (an ungated target REACT) is credited negatively.
* **v2 changes three things** (the full list against v1 is in section 9):
  1. **Speech is off**, through the declared silence prior (section 3).
  2. **A declared episodic count bonus** is tested as the second stage-0 configuration (section 3).
  3. **The pools are filtered** by a from-state0 gather-and-heat witness with an energy margin. This removes
     C6-GEN-1 worlds and razor-thin worlds (section 2).
* A cheap **stage-0 gate** checks that training produces reward events at all before any P/I CPU is spent
  (section 5).

## 1. Claim (as v1, with the labels the changes require)

* **Track A.** A recurrent PPO population learner with a declared prediction head is trained from random
  initialisation on M4-thermal-L2 worlds. Afterwards, on sealed worlds it never saw, it beats the controls at:
  * predicting its own coarse observation bins after its own planned actions, at the entries the hidden mechanism
    decides (P);
  * gaining chemical energy through the mechanism-gated reactions (I).
* Both halves gate (D6-72 ruling 3).
* **Scope labels:**
  * P is learning to predict from its own observations under its own self-supervised loss. No evaluator score
    reaches training.
  * P is measured on evaluator-constructed experiment states (the lab source).
  * I is under the intake resource signal. **If configuration C2 is selected, I is under intake plus a declared
    intrinsic novelty bonus computed from the learner's own observations** (section 3).
  * M4-thermal only.
  * The worlds are those admitted under the L2 admission AND the v2 feasibility filter (section 2).
  * Never applying heat yields no positive net intake (D6-76).
  * The learner does not use the utterance channel (section 3).

## 2. Worlds: M4-thermal-L2 with a from-state0 feasibility filter

**Decision: keep M4-thermal-L2 and filter the pools.**
* There is no kit-and-energy curriculum variant. It would need generator work, and WS-CD has stood down.
* v1's curriculum arm (a plain M4-thermal stage) did not help (v1 section 10).
* Q1 shows the chain is reachable from the real start, so the start state needs no change.

**The filter** (`v2-feasibility/1`). A world is kept iff WS-CD's scripted witness (`scripts/l2_diag.py`, Q1
`q1_world`) meets both conditions below.
* The witness is privileged: it knows the map, the species and the program. It starts exactly as a learner agent:
  its own position from state0, empty carry, 300 energy, the learner's action ids and costs, no utterances, the other
  agent WAITing.
* (a) It obtains positive counted credit (signed credit over G ∪ {target}, I's definition) in at least one of its 60
  variants with the real 300 energy.
* (b) **Energy margin:** its minimum energy needed, measured from the 2,000-energy runs as energy spent up to the
  first credit, is at most **250**. That leaves at least 50 for a learner's less efficient route.
* Each world's filter record is kept with the pool: success, best variant, earliest credit tick, minimum energy
  needed and the stage counts. The filter's code commit is recorded too.
* **C6-GEN-1 is filtered, not fixed.** val 6 fails (a): "gathering: species unavailable". train 15 fails (b): it needs
  exactly 300.
* **The filter reads hidden parameters.** That is world selection, like admission's D2 witness: generator / evaluator
  side, never a learner input. The scope note says so.

**Development pools** (WS-CD's, reused; no new worlds):
* Training: the 64 training worlds minus any that fail the filter. Validation: the 16 validation worlds minus val 6
  and any other that fails.
* WS-CD's Q1 table already covers the 16 validation worlds and the first 16 training worlds. The other 48 training
  worlds need the same Q1 run: about 0.5 CPU-h, inside the stage-0 budget.
* Expected: about 62 training worlds and 15 validation worlds. The exact lists and their content hashes are recorded
  before the first stage-0 run.
* **Shuffled pool:** built from the filtered training worlds, each with its 1 + SHUFFLE_K programs.

**Registration pools** (if v2 passes): the same filter applies to the 256 training worlds and to both sealed sets
(SAME, NOVEL-PARAM), with rejected worlds replaced by further admitted worlds.
* That needs the filter as an admission hook in `gen.l2` / `evalx.l2.sealed`. This is generator work for the lead to
  assign (section 10).
* Cost: about 35 CPU-s per admitted world for the witness, plus the replacements.

## 3. Learner and configurations

**Base learner:** v1's, unchanged except for the speech prior.
* `scripts/l2_train.py`, PopLearner, population **shared**.
* PPO = `l1_common.PPO`; symbol-entropy coefficient 0.005; 64 world slots.
* Prediction head: coefficient 0.5, horizons (1, 2, 4), 4 bins, **pred_stride 4** (kept by v1's stride check).
  Training targets are generic.
* R2 resume. Recurrent state reset at every episode start; no world identity reaches the learner (tested in v1).

**Speech: off, through the declared silence prior `sym_silence_bias = 20`** (an existing PopLearner option, declared
in the snapshot header and the priors).
* With bias 20, each symbol head's silence probability at initialisation is 1 - 4e^-20, about 1 - 8e-9. The utterance
  cost falls from 1.57 per tick to about 2e-8.
* At that saturation the symbol heads' entropy gradient and their policy-gradient term are negligible (below 1e-6
  per logit). So the entropy bonus cannot drift them back toward speaking. Speech is off for the whole of training,
  not just at the start. A test checks this after updates (section 10).
* **Why not a small bias that keeps speech learnable** (for example 3: P(silence) = 0.83): speaking has no
  countervailing reward until the chain is found, while the 0.005 symbol-entropy bonus pushes toward uniform. The
  cost would return during training. The M3 pilots' learners went silent only slowly (D6-56).
* **Why not removing the speech heads:** that is a new constructor option. The evaluator's jailed rebuild accepts
  only declared header keys (`evalx.l2.jailed.HEADER_KEYS`), so it would need an evaluator change. `sym_silence_bias`
  is already a rebuildable header key.
* L2 is a single-agent mechanism task. Speech is not part of the claim.
* **Effect on the claims:** none on the learner's inputs. Observations are unchanged; it still observes the other
  body, which is also silent. It removes an action channel as a declared prior: "this learner does not use the
  utterance channel". The P claim (prediction from its own observations under its own loss) is unaffected.

**Exploration: a declared episodic SimHash count bonus, as configuration C2.**
* It is the frozen definition of D6-53 (`learn.count_bonus`), with no tuning:
  * beta = 0.05, 12 SimHash bits;
  * per-agent counts reset at every episode start;
  * message fields excluded;
  * the bonus is added to the PPO reward only, never to the declared signal, the metrics or the evaluator.
* It is computed by the learner from its own observation only. No hidden state, evaluator score or program enters.

| configuration | speech | count bonus | role |
|---|---|---|---|
| **C1** | off (bias 20) | none | stage-0 candidate; the simpler claim |
| **C2** | off (bias 20) | declared episodic count bonus | stage-0 candidate |

* **Effect of C2 on the claims:**
  * I would then be learned under intake plus a declared intrinsic novelty bonus. The I scope label says so
    (section 1).
  * P's training loss is unchanged. The bonus changes only the behaviour that generates the head's data. P remains
    "predicting from own observations under its own self-supervised loss", now with behaviour shaped by intake and a
    declared novelty bonus.
  * No observation-only claim is weakened by information. The bonus adds no information, only a different
    exploration incentive computed from the same observations.
* **Selection:** stage 0 runs both. The full gate uses C1 if C1 passes stage 0, otherwise C2 if C2 passes, otherwise
  STOP. The simpler claim is preferred, and stage 0 is a learnability screen, not a comparison.
* **Evaluator dependency if C2 is selected:** a count-bonus snapshot header carries `count_bonus`, which
  `jailed.HEADER_KEYS` does not accept. Scoring C2's P jailed needs WS-N's rebuild to accept and ignore that key.
  Acting and predict do not depend on the bonus (`tests/test_learn_count_bonus.py`). That is evaluator code; I will
  not write it (section 10).

## 4. Metrics (unchanged from v1 section 4; computed only by `crucible6.evalx.l2`)

* **P:** P_primary, the per-entry log-likelihood on mechanism-decided entries of discriminating lab-source queries.
  Query-level and unfiltered P are reported.
* **I:** signed credit over the agent's REACTs of G ∪ {target}, no sign flips.
* **P gating controls (full design):** frozen, model-free probe, shuffled-mechanism, persistence, marginal and
  conditional marginal.
* **I gating controls:** random, frozen and shuffled-mechanism. WAIT-only is reported.
* The P of every learner snapshot is scored jailed, with options rebuilt from the header. I is scored in-process.
  batch_size is 32 (v1 section 10).

## 5. Stage-0 gate: does training produce reward events at all?

**Runs:** C1 and C2, development seed 0 each.
* 730 updates (5,980,160 agent-steps), lr annealed over 730.
* The filtered development training pool. Checkpoints every 50.

**Telemetry** (learner side; a new training-curve field, section 10): `stats/n_agent_ep_pos`, the number of
agent-episodes ending in the update's rollout whose credited intake (`ep_chem_net`, the training signal's episode
sum) is > 0.
* Under S1, no ungated route has positive total credit. A positive per-agent total therefore needs fuel made by a
  target CELL firing: usually after heating, rarely an ambient firing whose product the agent still has to grasp
  and REACT. WS-CD's random and no-heat play never reached a positive total.
* Any count above 0 therefore reflects at least the back half of the chain, not chance REACTs.

**A configuration PASSES stage 0 iff all three hold:**
* **(S0-a) Reward events:** over updates 631-730 (the last 100), sum(n_agent_ep_pos) / sum(n_agent_ep) is at least
  **0.03**.
  * Rationale: about 30 credit per chain completion (Q1 median), at 3% of agent-episodes, gives about 0.9 per
    agent-episode. That is the scale of the full gate's I threshold of 1.0.
* **(S0-b) Learning, not luck:** that rate is higher than the rate over updates 1-100.
* **(S0-c) Survival beyond random:** the mean training episode length over updates 631-730 is above **145 ticks**
  (random's 144.7 on these worlds, Q2).

**Decision:**
* C1 passes → C1 goes to the full gate.
* Else C2 passes → C2 goes to the full gate.
* Else **STOP**: v2 ends at stage 0 and no P/I CPU is spent. The FAIL says this learner does not find the chain at 6M
  agent-steps even without the speech drain and with a declared novelty bonus.

**Reported, never gating:**
* the rate curve;
* energy per tick by category, to confirm the speech cost is about 0;
* action histograms;
* bonus_mean (C2);
* mean credited intake per agent-episode;
* the prediction loss.

## 6. Full P/I development gate (v1's definitions, unchanged unless listed)

**Runs** (the stage-0 winner, CW):
* **F1, F2:** CW from scratch, development seeds 1 and 2. 1,220 updates (9,994,240 agent-steps). Checkpoints every
  50. F1 writes the training-episode transition store (k = 16 per device per update, horizons 1/2/4).
* **Reported only:**
  * F3: shuffled-mechanism CW, seed 1;
  * F4: model-free CW (no head; with the bonus if CW = C2), seed 1.

**Scoring:**
* On the filtered development validation worlds (about 15), with `evalx.l2` at the recorded commit.
* Default QuerySpec, ForkQuota and Sources; select_seed 20261208 (as v1, so the query sets are comparable).
* 2 LearnerActor episodes per world for I.
* Marginals and the k-NN fitted on F1's store.

**Gate**, exactly v1 section 6 with these quantities. For each of F1 and F2:
* **G-P:** P_primary(Fs) - P_primary(C\*) is at least +0.05 nats per entry, AND positive in at least 75% of the
  validation worlds with at least one decided entry.
  * C\* is the best of persistence, conditional marginal, marginal and frozen (that seed's initialisation).
* **G-I:** I(Fs) is at least 1.0 per agent-episode, AND the world-mean I is positive in at least **3** of the
  filtered validation worlds.
* **PASS iff G-P and G-I hold for both seeds.** Otherwise FAIL: no registration, and no further pilot without a new
  proposal.

**Reported:**
* the F3 and F4 previews (P and I);
* P and I at u = 400;
* query-level and unfiltered P;
* LearnerActor and random fork sources;
* I from G only and from the target only;
* survival and energy by category;
* training curves;
* stage-0 runs scored as additional reported checkpoints, if the budget allows.

**Changes against v1's gate** (section 9 has the full list):
* the validation set is the filtered one (the "3 worlds" count is unchanged);
* there is no curriculum arm and no stride-1 arm;
* the gate seeds are 1 and 2.

## 7. Budget, stop rule and lanes

| item | CPU-h (estimate) |
|---|---|
| filter: Q1 on the 48 remaining training worlds | about 0.5 |
| stage 0: C1 (6M x about 0.66) | about 4.0 |
| stage 0: C2 (6M x about 0.75, the bonus included) | about 4.5 |
| **stage-0 subtotal (cap 12)** | **about 9** |
| F1, F2 (2 x 10M x 0.66-0.75) | about 13-15 |
| F3 shuffled-mechanism (10M) | about 6.6-7.5 |
| F4 model-free (10M) | about 3.5-4 |
| scoring (jailed P for about 7 snapshots plus baselines; I for about 10 actors), parallel workers | about 3.5 |
| smoke tests and overhead | about 1.5 |
| **full-gate subtotal** | **about 29-32** |
| **total (cap 45)** | **about 38-41** |

* Cost basis: v1's measured pilots (predictive stride 4, horizons 1/2/4: 0.63-0.69 CPU-h per 1M; model-free 0.35)
  plus an allowance for the bonus.
* **Stop rules:**
  * Stage 0 stops at 12 CPU-h, counting everything.
  * Overall, a run starts only if used + in-flight estimates + its estimate is at most 40 (5 kept for scoring).
  * CPU-h = wall time x the CPUs of the lane, counted for every process on every lane, scoring and smoke tests
    included.
  * Dropped runs are reported.
* **Lanes:** 8-CPU lanes inside what the lead confirms after the L4-T run (28-55 / 80-111 minus CAM-reserved cores).
  * No two of my processes on hyperthread siblings at once (cpu n and n + 56), so counted CPU-h stays honest.
  * Scoring as parallel 2-CPU workers.
* **Order:** filter → C1 and C2 in parallel → stage-0 read → (if pass) F1-F4 in parallel → scoring.

## 8. Power precondition per sealed split (carried over from v1 section 7a, unchanged; D6-79)

* **Measured:** on at least 16 development worlds of each split design (SAME, NOVEL-PARAM), **after the v2
  feasibility filter**, by WS-N with the registered query design and baselines only, before registration.
* **Holds for a split iff all of:**
  * D >= 1,000 expected mechanism-decided entries on a 128-world sealed set;
  * W >= 0.5 of worlds with at least one decided entry;
  * persistence's P_primary <= -0.10 and <= -2 x delta_P.
* **If SAME fails:** no registration.
* **If SAME holds and NOVEL-PARAM fails:** L2 is registered on SAME only, with NOVEL-PARAM reported. WS-N's
  measurement found no lab extension needed (D6-81). The reason, as in v1 7a: a gate on an unpowered split would judge
  query coverage, not the learner.
* For reference, WS-N's L2-world lab reach without the filter (D6-81):
  * SAME: 3,769 decided entries over 15 worlds, persistence -0.452;
  * NOVEL-PARAM: 6,971 over 16, persistence -0.547.
  * The filter removes about 3-6% of worlds and should not change this materially. It is re-measured anyway.

## 9. Every change against v1

| area | v1 | v2 |
|---|---|---|
| speech | symbol heads near-uniform at init (sym_silence_bias 0): 1.57 energy per tick | `sym_silence_bias = 20`: speech off (about 2e-8 per tick) |
| exploration | none | configuration C2: the declared episodic count bonus (D6-53 definition, beta 0.05) |
| worlds | WS-CD's development pools as built | filtered by the from-state0 witness with energy need <= 250 (C6-GEN-1 filtered; filter recorded per world) |
| gates | the P/I gate only | **stage-0 gate first** (reward-event rate >= 3% over the last 100 updates, rising, survival > 145 ticks); P/I only if it passes |
| arms | predictive from scratch, curriculum (plain M4-thermal stage), model-free, shuffled, stride-1 check | CW from scratch (2 seeds); shuffled and model-free previews (1 seed each); no curriculum; no stride check (v1 kept stride 4) |
| seeds | 0, 1 | stage 0: 0 (each configuration); gate: 1, 2 |
| validation worlds | 16 | the filtered set (about 15); G-I still needs 3 positive worlds |
| P / I definitions, thresholds, controls | v1 section 6 | unchanged |
| scoring | jailed P, batch 32 (a v1 deviation) | the same, declared up front |
| budget | cap 60, stop at 55 | cap 45; stage 0 cap 12; run stop at 40 |
| scope labels | intake | intake, or intake plus a declared novelty bonus (if C2); learner does not use the utterance channel; worlds pass the feasibility filter |

## 10. Code before the pilots (after the lead's approval), and dependencies

**EL (learner side):**
* `l2_train.py` flags `--sym-silence-bias` and `--count-bonus` (PopLearner options; recorded in the identity and the
  header).
* `--pool-select FILE`: train on a recorded subset of a saved pool. The filter list and its content hash go into the
  identity.
* The training-curve stat `stats/n_agent_ep_pos` in `make_pop_train` (learner-side telemetry from the env's episode
  info).
* A stage-0 reader that applies section 5 to the curves.
* Tests:
  * the silence prior gives utterance cost about 0 and stays saturated after updates;
  * the bonus is recorded and changes only the PPO reward;
  * n_agent_ep_pos is correct on a toy;
  * pool selection is recorded and refused on a hash mismatch.

**Filter application for the development pools:**
* Run WS-CD's `scripts/l2_diag.py q1` unchanged on the 48 training worlds it has not covered (WS-CD's code, run, not
  modified).
* Record the keep list with section 2's rule.
* The lead decides whether this run is EL's or WS-CD's.

**Evaluator (WS-N, or whoever the lead assigns; not EL):**
* `jailed.HEADER_KEYS` must accept `count_bonus`, ignored for predict, if C2 is selected.
* The registration-time filter hook in the L2 admission / sealed mint.

**Generator (registration only):** the filter as an admission hook (section 2). C6-GEN-1 is filtered by it. Fixing
S2 to count quantities would be an alternative for WS-CD.

## 11. Known failure modes

* **Stage 0 fails for both configurations.** The chain is still not discovered. That is the likely outcome if the
  speech drain was not the binding constraint. It costs about 9 CPU-h instead of v1's 55. A later step would need a
  stronger change: a kit-and-energy curriculum world, or behaviour cloning as a diagnostic only.
* **Stage 0 passes but the heads still miss the gate.** The agents find the chain in training, but the lab states
  differ from their own experience. G-P catches this. The k-NN and conditional marginal are strong controls.
* **The count bonus learns novelty, not intake.** S0-a measures positive intake, not novelty, so stage 0 catches
  this.
* **Survival gamed by waiting.** S0-c alone could pass by waiting. S0-a requires positive intake as well.
* **The filter makes the worlds too easy.** It keeps every world where a privileged agent can complete the chain
  with a margin of 50. It does not make discovery easier, and the scope note names it.

## 12. Stage 0: result. Decision: **STOP** (development data only)

Run as frozen in section 5 (gate text at 373ba7a41; GO in D6-85):
* fresh worktree at 771a1a438, clean tree recorded in both identities;
* filter record `evidence/raw/L2-CD-filter-20261208/filter_record.json` (v2-feasibility/1): 59 of 64 training worlds
  kept, dropping 15, 20, 36, 37 and 46;
* C1 on CPUs 40-47, C2 on 48-55; development seed 0; 730 updates (5,980,160 agent-steps); speech off
  (sym_silence_bias 20).
* Read by `scripts/l2_stage0.py`.

| | S0-a: rate of positive-intake agent-episodes, updates 631-730 (>= 0.03) | S0-b: above updates 1-100 | S0-c: mean training episode length, updates 631-730 (> 145) | pass |
|---|---|---|---|---|
| C1 (no bonus) | 0.000 (0 of 5,576) | 0.000 vs 0.000: no | 143.4 | **no** |
| C2 (count bonus) | 0.000 (0 of 5,680) | 0.000 vs 0.000: no | 142.2 | **no** |

**Decision: STOP.** Neither configuration produced a single positive-intake agent-episode in 730 updates (C1: 0 of
40,756 agent-episodes; C2: 0 of 41,881). Mean credited chemistry per agent-episode over updates 631-730: C1 -0.05,
C2 -0.18. No P/I CPU is spent; there is no further v2 pilot without a new proposal.

**Energy and survival** (reported, never gating): one 512-tick episode per world on the 59 filtered training worlds,
reference backend, WS-CD's Q2 accounting (`energy_diag.py`), energy per agent-tick:

| actor | ticks alive per agent-episode | basal | action costs | heat moved | utterances | total spent |
|---|---|---|---|---|---|---|
| random (evalx.l2 RandomActor) | **144.4** | 1.000 | 0.985 | 0.090 | 0.000 | 2.075 |
| C1 at initialisation | 138.7 | 1.000 | 0.971 | 0.189 | **0.000** | 2.161 |
| C1 final | 139.9 | 1.000 | 0.979 | 0.164 | **0.000** | 2.143 |
| C2 final | 141.9 | 1.000 | 1.102 | 0.008 | **0.000** | 2.110 |

* **The speech cost is gone.** It was 1.57 per tick in v1 (42% of spending); now it is 0 at initialisation and after
  training. The symbol-head entropy in training stayed 0.000. Survival rose from v1's about 80 ticks to the random
  level (training mean 143 / 142, against random's 144 on the same worlds). This is why S0-c fails: the learners
  survive like random, not beyond it.
* **Discovery is still the bottleneck.** No actor obtained positive credit in these episodes, and no training
  rollout did either. C2's novelty bonus (bonus_mean 0.042 per step at the end) shifted behaviour toward cheap
  actions (heat moved 0.008 per tick), away from the gate.

**CPU:** about 7.0 of the 12 CPU-h stage-0 cap.
* C1: 3.36 (25.2 min on 8 CPUs);
* C2: 3.39 (25.5 min);
* energy diagnostic: 0.23 (51 s on 16 CPUs);
* the reader and launch checks: negligible.

**Records:** `evidence/raw/L2v2-stage0-20261208/`: stage0.json, energy_diag.json and its script, the launch script,
per-run identity / meta / timing / curve / checkpoints / logs, and `MANIFEST.sha256` of the raw directory
/workspace/crucible6-runs/l2v2-stage0 (2.3 GB, checkpoints included). SHA256SUMS is written last.

**What the STOP means.** Removing the speech drain (v2's direct fix) and adding the declared count bonus do not make
the chain discoverable by this learner at 6M agent-steps: the reward event never occurs, so neither half of L2 can be
learned. A further attempt would need a stronger change than v2's, for example a kit-and-energy curriculum world, a
shaped or staged task, or a stronger exploration method, and would be a new proposal.
