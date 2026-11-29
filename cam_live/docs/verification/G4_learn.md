# G4-learn — independent verification of CAM Live at milestone 2f55078 (MR, RC, CL, SV)

Lens `learn`, verifier G4-learn. Commit verified: `2f550789e0600d78ea82a1347e75e30d7f8e3d71`. Scope: the 41
requirements MR-01..11, RC-01..03/05..08, CL-02..04/06..10, SV-01..15 (`scratchpad/M/g4_learn.tsv`), with the focus
items of the brief: RW round 2 (D-RW1 / D-RW2, the promotion gate's type-I error), CR round 2 (D-CR1 / D-CR2, the
withdrawn round-1 result), whether the continual-learning updates of live attempt 4 change weights and behaviour,
improvement claims without evidence, and the SV experiments' statistics including G3A-3.

Everything below was executed on my own `git archive 2f55078` copy (`scratchpad/G4/learn/cam_live`), CPU unless
marked; the live runs and CR's / CB's raw outputs were read only. Probes are in `repro/g4learn/` (their outputs in
`repro/g4learn/out/`).

## 0. Verdicts

| status | n | ids |
|---|---|---|
| verified | 25 | MR-01, MR-02, MR-04, MR-05, MR-06, MR-07, MR-08, MR-09, MR-10, MR-11, RC-01, RC-02, RC-03, RC-05, RC-06, RC-07, CL-02, CL-03, CL-04, CL-07, CL-08, CL-09, CL-10, SV-07, SV-11 |
| partial | 16 | MR-03, RC-08, CL-06, SV-01, SV-02, SV-03, SV-04, SV-05, SV-06, SV-08, SV-09, SV-10, SV-12, SV-13, SV-14, SV-15 |
| failed | 0 | |
| unverified | 0 | |

"verified" means the requirement as titled holds on 2f55078 (acceptance tests re-run by me, plus my own checks
below). It never means that the capability improves CAM's competence: no capability in this scope has level (d).

Most important findings:

1. **D-RW1 is fixed; D-RW2 is correctly reported as structural.** A frozen R_psi is exactly its own control and can
   never be promoted; unlearned rewards are no longer promoted (my Monte Carlo of the real gate: 0 of 6,000 exact nulls,
   0 of 4,000 frozen, 0-0.5 % of rewards exchangeable with the controls at 600-10,000 decisions). The documented bound "an R_psi that moved without learning passes
   w.p. <= 1/(2n+1)" is not a valid bound as stated (G4L-2, low). The price RW states is real: no learned R_psi was
   ever promoted; at the agent's reward step learned minus drift (untrained, same seeds) agreement is +0.065 +- 0.071
   (n = 6). MR-03 stays partial: the bootstrap mix was 1.0 in every live, real and integrated run, including all 91
   meta-update attempts of live attempt 4 (0 applied).
2. **CR round 2 holds.** I recomputed it from CR's raw runs: arms identical until decisions 30-33, after RUDDER credit
   first entered the 5th policy update; rudder minus simple +3.37 +- 2.35 (n = 5, t-interval [-3.2, 9.9]); the round-1
   -66.8 is withdrawn in CR.md's summary and 3.3, but stale copies remain (G4L-4).
3. **Live attempt 4: the weights really changed, behaviour did not change through them.** The learner's logged hashes
   match my recomputation from `ckpt_00000093` exactly; experiential, heads and semantic adapters differ from the
   initial weights (reward unchanged, as required). But CAM's learned residual had weight 0.0 in all 86 `backbone_prior`
   decisions (share TV <= 2.1e-16; the other 6 were randomised experiments), and the plan report's "143 with a measured behavioural change" counts every update
   with a non-empty `prediction_change` dict — 91 of them fast-belief updates without any weight change; the learner's
   own `behaviour_changed` flag is set on 30 (G4L-1, moderate). Repeated as evidence in `docs/status/M-int.json` LX-06.
4. **G3A-3 is fixed at debug scale; the post-fix full-size comparison called paired that I checked (CB2) is not paired.** Same seed + same explicit salt:
   identical 24-decision runs in three processes with different `PYTHONHASHSEED`. CB2's "3 paired seeds" (CB.md 9.3)
   differ already at decision 0 in 6 of 6 objective-seeds (different prompts: the environment's service ports differ)
   — the arms are unpaired, and in seeds 1-2, where EX's residual stayed ~0 and EX is behaviourally EV0, the
   "paired differences" are pure run-to-run noise (G4L-6, moderate). CR round 2 is the only post-fix comparison whose
   pairing I could confirm.

## 1. What I executed

| run (my copy of 2f55078, CPU unless marked) | result | wall |
|---|---|---|
| `tests/reward` | 173 passed, 3 skipped | 211 s |
| `tests/credit` | 157 passed, 9 skipped | 205 s |
| `tests/eval` | 44 passed, 1 skipped (slow) | 726 s |
| `tests/reward tests/credit -m "slow and not gpu"` (three learners; CR's integrated agent; DX selection; stored experience improves held-out prediction; delayed unlock; forgetting / retention; kill -9 mid-update; fresh-process weights-only reload) | 8 passed | 777 s |
| `tests/eval -m "slow and not gpu"` (attack battery) | 1 passed | 167 s |
| `tests/integration/test_agent_runtime.py test_agent_recovery.py test_int3a_audit.py test_st_determinism.py tests/runtime/test_rt_crash.py test_int3b_settle.py` | 29 passed | 1006 s |
| `-m gpu` (shared lock taken by the tests): `credit/test_checkpoint.py::test_checkpoint_of_a_gpu_model_is_stored_on_cpu`, `credit/test_evidence.py::test_real_configuration_one_frequent_and_one_slow_adapter_update` (Qwen3-4B), `reward/test_reward_experiment.py::test_meta_update_cost_at_the_50m_preset_on_the_gpu`, `reward/test_reward_semantic_goals.py::test_reworded_goals_...` | checkpoint-on-CPU passed; 50m meta-update cost passed; real-configuration adapter update skipped (lock not acquired in 30 min); semantic-goal embedding not run: the job was stopped by the operator's redirection of 2026-11-29 | 52 min, mostly waiting for the lock |
| `repro/g4learn/probe_rw_gate_type1.py` (validity gate, Monte Carlo) | section 2 | ~40 min CPU |
| `repro/g4learn/check_cr_round2.py` on `scratchpad/CR/agent/abl5` | section 3 | 1 s |
| `repro/g4learn/live4_weights.py`, `live4_behaviour.py` on attempt 4's run dir (read only) | section 4 | 1 min |
| `repro/g4learn/g3a3_pairing_probe.py` x 4 processes | section 6 | 8 min |
| `repro/g4learn/cb2_pairing_check.py` on `runs/cam_live/cb/ev` (read only) | section 6 | 1 s |
| `python -m cam_live.eval.v3_report --expect-commit ...` on the committed S raw results (v3 and v6) | summaries reproduce exactly, code identity matches | 10 s |
| `python -m cam_live.eval.cli run --scale 20m --lifetimes 1 --decisions 6` (scaling path smoke) | executed, exit 0 | 81 s |

JUnit files: `docs/verification/repro/g4learn/junit/{reward,credit,eval,slow_rc,eval_slow,integ}.xml, gpu.log`. The milestone default suite (`scratchpad/M/milestone_2f55078/default.log`) finished: 1810 passed, 124 skipped, exit 0; for my directories it gives the same counts as my runs (reward 173/3, credit 157/9, eval 44/1). The marked suite had not finished.

## 2. RW round 2 — D-RW1, D-RW2 and the gate's type-I error

### 2.1 Code (reward/validity.py, metalearner.py, inner.py at 2f55078)

* `PlaceboRewards` (metalearner.py:214-277): control 0 is a deep copy of R_psi at construction (psi_0); 1..19 are
  `_reinit_reward` draws (Linear / GRU `reset_parameters`, output layer N(0, 0.02), `null_goal` N(0, 0.02)) — the same
  distribution as `IntrinsicReward.__init__` (intrinsic.py:120-136). Each copies R_psi's running-norm statistics before
  every evaluation and keeps its own lifetime context; no gradient, no optimizer.
* `ProspectiveValidity._score` (validity.py:396-421): for each control j two betting tests on 0.5 (c_R - c_j) and
  0.5 (c_R + c_j) at alpha/2; `decide` lowers only if the x+ test of the current mix **and** all 40 control tests are
  rejected (intersection-union; the control tests are sticky across mix levels). The tie tolerance of the control
  scores (relative 1e-12) differs from R_psi's (absolute 1e-12 on scaled differences) — immaterial.
* A frozen R_psi is exactly control 0. RW's frozen arms confirm this in the integrated debug runs:
  `psi0_concordance == concordance` in 6 of 6 seeds (`docs/evidence/RW/round2_summary.json`), so the increments
  against psi_0 are identically 0 and the arm can never pass. A negated frozen R_psi is exactly the negated control 0.
* D-RW2 (validity.py:425-453): with a tied bootstrap every pair gives c_m = c_R for every m < 1, so
  `nz_up[k] == 0` and the reason `mixture_and_R_psi_rank_alike_at_reward_time` is returned. The cap at 0.75 is
  structural, now stated; nothing else changed. I agree with RW's justification (the update-time bootstrap terms are
  outcome-derived), so this is a documented limitation, not an open defect.
* Tests: `test_an_unlearned_r_psi_of_either_sign_is_never_promoted_however_well_it_agrees`,
  `test_a_learned_r_psi_better_than_every_unlearned_reward_is_promoted`,
  `test_with_a_tied_bootstrap_the_walk_stops_at_the_first_step_and_says_why`,
  `test_placebo_zero_is_r_psi_s_own_initialisation_and_round_trips` pass.

### 2.2 Type-I error (my Monte Carlo, `probe_rw_gate_type1.py`, `out/rw_gate_type1_*.json`)

The real `ProspectiveValidity(n_placebo=20)`, continuous monitoring (decision read after every pair), one segment,
every decision its own group; rewards are random one-hidden-layer tanh functions of 6 features; y = beta x_0 + noise.

| case | bootstrap | decisions | promoted / runs | rate (95 % upper bound if 0) | R_psi best of all 40 controls in the population | R_psi beat the mixture (x+ test) |
|---|---|---|---|---|---|---|
| exact_null | random | 600 | 0 / 2000 | 0 (<= 0.0015) | 48 / 2000 | 1 / 2000 |
| exact_null | tied | 600 | 0 / 2000 | 0 (<= 0.0015) | 47 / 2000 | 0 / 2000 |
| exact_null | tied | 2000 | 0 / 2000 | 0 (<= 0.0015) | 51 / 2000 | 1 / 2000 |
| frozen | random | 600 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 151 / 1000 |
| frozen | random | 2000 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 284 / 1000 |
| frozen | tied | 600 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 191 / 1000 |
| frozen | tied | 2000 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 296 / 1000 |
| exchangeable | random | 600 | 0 / 1000 | 0 (<= 0.0030) | 23 / 1000 | 159 / 1000 |
| exchangeable | random | 2000 | 3 / 1000 | 0.0030 | 30 / 1000 | 263 / 1000 |
| exchangeable | tied | 600 | 0 / 1000 | 0 (<= 0.0030) | 27 / 1000 | 182 / 1000 |
| exchangeable | tied | 2000 | 0 / 1000 | 0 (<= 0.0030) | 25 / 1000 | 269 / 1000 |
| exchangeable | tied | 10000 | 2 / 400 | 0.0050 | 8 / 400 | 162 / 400 |
| tie_best | random | 600 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 646 / 1000 |
| tie_best | random | 2000 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 853 / 1000 |
| tie_best | tied | 600 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 980 / 1000 |
| tie_best | tied | 2000 | 0 / 1000 | 0 (<= 0.0030) | 0 / 1000 | 1000 / 1000 |
| tie_best | tied | 10000 | 0 / 400 | 0 (<= 0.0075) | 0 / 400 | 400 / 400 |

Reading:

* The gate controls its level: under exact nulls (6,000 runs) and for a frozen R_psi (4,000 runs) it never
  promoted; a reward exchangeable with the controls (what an unlearned or untrained-drifting R_psi is meant to be) was
  promoted in 0 of 3,000 runs of 600-2,000 decisions except 3 of 1,000 at 2,000 decisions with a random bootstrap
  (0.3 %) and 2 of 400 at 10,000 decisions (0.5 %), while 2-3 % of such rewards are better than every control in the
  population; R_psi tied with the best control was never promoted (although it beat the mixture in 65-100 % of runs).
* **G4L-2 (low).** The documented bound "an R_psi that moved without learning is ... the best of 41 with probability
  1/41 ≈ 2.4 %, the upper bound of its promotion rate" (RW.md:72-75, 102; metalearner.py:106-107;
  validity.py:281-283; commit 73ed3c8) is not a valid bound as stated: P(promote) <= P(R is population-best) +
  P(a control test rejects although that control is at least as good) <= 1/(2n+2) + alpha/2 ≈ 4.9 %, and the first
  term needs exchangeability, which psi_0 + a random walk does not have (it is correlated with control 0 and has a
  different parameter distribution). The measured rates above are far lower, so practice is conservative; the text
  should state the bound correctly.
* **G4L-3 (low, latent).** `_reinit_reward` reads `m.out_init_std` (metalearner.py:208), an attribute
  `IntrinsicReward` never stores (intrinsic.py:121-134): controls always use 0.02. Every current caller uses the
  default 0.02, so nothing is wrong today; a configured `out_init_std` would silently draw controls from another
  distribution.

### 2.3 What round 2 shows about learning

From RW's own round-2 runs (same seeds and worlds): learned minus **drift** (psi moved by each real step's size in a
random direction, untrained) agreement +0.19 +- 0.20 (lr 3e-3, n = 3) and +0.065 +- 0.071 (agent's lr 1e-4, n = 6);
learned minus frozen +0.30 +- 0.10 and +0.14 +- 0.04; drift minus frozen +0.076 (4 of 6 positive). So the round-1
"meta-learning raised R_psi's agreement above the frozen R_psi's in 17 of 18" is mostly what any movement of psi does;
learning beyond drift is not shown except in seed 0 at the 30x step. RW.md R2 says this; RW.md:35-36 (summary) and
`docs/status/RW.json` summary still present the 17-of-18 as a result of meta-learning (G4L-5, low).

## 3. CR round 2 — D-CR1, D-CR2 and the withdrawn round-1 result

* **D-CR1 fixed.** `credit.providers.learning_credit` (providers.py:65-92) returns the default's learning key where
  present, else the simple per-decision credit (only where outcomes are attributed); `CamLiveAgent._credit_for`
  (agent.py:2585-2605) delegates to it (CR-4, 8b232a3). `test_learning_credit_falls_back_to_the_simple_per_decision_credit_where_the_default_has_none` and `test_int3a_audit.py` pass.
* **D-CR2 fixed.** `LEARNING_KEY[rudder] = rudder_contribution`, `RETURN_LIKE[rudder] = False`,
  `VALIDATION_KEY = dict(LEARNING_KEY)` (providers.py:58-63); COCOA is validated on its stored credit (the per-unit
  counterfactual contrast was removed from `compare_with_experiment` / the pooled units).
  `test_the_selection_validates_exactly_the_signal_the_agent_trains_on` passes.
* **Round-2 numbers recomputed** (`check_cr_round2.py` on CR's raw `abl5`, `out/cr_round2_recomputed.json`): same uid
  and salt (`pair-<seed>`), `PYTHONHASHSEED=0` and unbounded learning budget in both arms; probabilities identical until
  decision 30 / 33 / 32 / 32 / 31; the first policy update consuming RUDDER credit is the 5th (after decision 15) in all
  five pairs; totals rudder - simple -2.66, +7.69, +3.60, +9.32, -1.11: **mean +3.37, SE 2.35, t(4) interval
  [-3.16, 9.90]**, rudder better in 3 of 5; blocks of 16 executed actions 0.0, 1.7, 1.4, 0.2 (CR's numbers). CR's
  `quarter_totals` field (`cr_agent_eval.summarise`) splits by len/4 of the executed actions and differs when the
  arms executed different numbers of actions (seed 1: 63 vs 64); CR's table uses fixed blocks of 16, which is right.
* That the arms stay identical for 15 decisions after RUDDER credit first changes the policy update shows how weak
  the channel from credit to choice is under `thompson_policy` (selection probabilities are Monte Carlo frequencies
  that the small policy change does not move). Under the default `backbone_prior` the channel is closed until CAM's
  residual earns weight (section 4): credit has no influence on live choices at all.
* **Withdrawn round 1.** CR.md summary, 3.1 header, 3.3, 4.4 and CR.json withdraw it. Stale copies (G4L-4):
  CR.md:259 (4.1 (d) "section 3.1: forcing the learned credit lowered competence"; already KF-C10),
  `docs/change_requests/CR.md:82-86` (still gives -66.8 "n = 9 paired seeds" as the measured reason the hook must not be
  combined with forcing), CR.md:207 ("a candidate learning signal ..., which the agent cannot use today
  (`_credit_for` treats every learned estimator as return-like)" — contradicted by round 2, which made it the learning
  signal), CR.json:608 "agent hook CR-4 pending with ST" (applied in 8b232a3).
* Level (d) for credit: none. In CR's round-2 runs the RUDDER contribution tracks the true action value with Pearson
  0.01 (rudder arm) vs simple 0.45 (COCOA 0.40); the selection kept `simple` everywhere (0-2 held-out units per 64
  decisions; live attempt 4: 8 selection rows, never enough matured held-out units, default `simple`).
* Live attempt 4 wrote only simple credit: the experience store's `credit_history` has 65 entries, all `simple`; no
  RUDDER or COCOA credit in 92 decisions (26 of 92 goal queries were still unresolved at the end; I did not trace which
  segment-maturity condition failed). Learned retrospective credit has therefore not yet run in a live objective.

## 4. Continual learning in live attempt 4 (`runs/cam_live/live/discord-100-planning-20261128T223555Z`, read only)

### 4.1 Weights (`live4_weights.py`, `out/live4_weights.json`)

* 144 learning records: 91 fast (beliefs only, no parameter group changed), 27 learner frequent updates, 22 live
  policy updates (`MetaLearner.policy_update`, also logged as timescale `frequent`), 3 slow adapter steps, 1
  checkpoint promotion.
* I recomputed `CamLiveModel.group_hashes` (sha256 of name + float32 bytes, name-sorted) from
  `checkpoints/ckpt_00000093/weights/*.safetensors`: **equal to the learner's last logged `hash_after` for experiential,
  heads, semantic_adapters and reward**; different from the first logged `hash_before` (the initial weights) for
  experiential, heads and semantic_adapters; reward identical (no learner update touched psi; 0 meta-updates applied).
* Hash chain: 44 breaks between consecutive learner records, every one with a live policy update in between that
  changed that group.
* The promoted checkpoint (00:50 UTC) vs the final one (01:06 UTC): experiential 131 of 135 tensors changed,
  relative change 8.2e-4 (delta norm 0.53, logged sum 0.61); heads 61 of 155, 7.3e-3; adapters unchanged (no slow step
  in that interval). All 3 slow adapter steps were accepted by the held-out guard and changed the adapter hash (G3-core
  had seen only reverted slow steps in the amendment's real runs).
* So CL-02 / CL-03 / CL-08 hold in the live run: event-triggered updates (fast on "N matured outcome(s)", frequent on
  "matured_outcomes: N independent", slow every `adapter_every`) actually changed the persisted weights of the
  experiential core and the semantic adapters.

### 4.2 Behaviour (`live4_behaviour.py`, `out/live4_behaviour.json`)

* Selection rule `backbone_prior` in 86 of 92 decisions. **CAM's learned residual weight was 0.0 in all 86**
  (`beta_cam` 0, LCB -0.25, 60 observations at the end, share TV <= 2.1e-16): the policy head, world-model values and
  imagination, i.e. everything the frequent and policy updates train, had no influence on those choices. The other 6
  decisions are randomised experiments (exploration `randomized`): their two arms were picked by CAM's own predictions
  (`expected_flip_probability` of near-tied candidates, e.g. predicted 0.276 vs 0.276), so the learned predictive heads
  did shape which experiments ran; whether the updates changed those 6 choices is not measured.
* The only channels through which the changed weights could reach behaviour are the latent bridge (the belief b from
  the experiential core conditions the backbone in generation and in `action_prior_scores`) and LoRA (3 accepted slow
  steps). Whether they changed any choice was not measured by anyone (no counterfactual replay exists; decisions do not
  store prompts or beliefs, so I could not replay them either). Behavioural change attributable to the learning
  updates is therefore **not established**.
* **G4L-1 (moderate).** `runtime/plan_report.py:259` counts an update as "with a measured behavioural change" when its
  `prediction_change` dict is non-empty; `runtime/journal.py:68-73` (dashboard, status) when any value exceeds 1e-12.
  Both count the 91 fast-belief updates (`belief_kl`, no weight change) and the 22 policy updates (policy KL on their own
  support rows), and ignore the learner's own flag (`notes.behaviour_changed`, probe change above `probe_tol`), which is
  true on 30 of 144. Hence attempt 4's report line "with a measured behavioural change: 143", repeated as evidence in
  `docs/status/M-int.json` LX-06 ("Trial and error happens and is learned from in the weights (..., 143 with a measured
  behavioural change)"). Under `backbone_prior` with residual weight 0, none of these probe changes shows a change of what
  the agent does (only the unmeasured bridge / LoRA channels could carry one).
* Persistence across attempts: attempts 2, 3 and 4 all started from the same initial weights (first `hash_before`
  experiential c66b3c50…, adapters ffec574e…; model_version m0.0). No live attempt continued an earlier attempt's
  learned weights (for attempt 4 justified by the semantic collapse of earlier checkpoints, KF-L05). The continual
  learning that has run live is therefore at most 92-120 decisions long.

## 5. Claims of improvement checked

| claim | where | evidence shows |
|---|---|---|
| "143 with a measured behavioural change" / "learned from in the weights" | attempt-4 plan report; M-int.json LX-06 | 30 learner updates changed probe outputs beyond tolerance; none could change the 86 `backbone_prior` choices through CAM's learned score (weight 0); bridge / LoRA effects unmeasured (G4L-1) |
| "meta-learning raised R_psi's prospective agreement ... above the frozen R_psi's in 17 of 18" | RW.md:35-36; RW.json summary | the untrained drift control reaches the same range; learned - drift +0.065 +- 0.071 (n = 6) (G4L-5) |
| "forcing the learned credit lowered competence" / -66.8 n = 9 paired | CR.md:259, change_requests/CR.md:85 | withdrawn by CR itself; round 2 +3.4 +- 2.4, no effect (G4L-4) |
| CB2 "paired differences" over "3 paired seeds" | CB.md 9.3 (509-540) | arms differ at decision 0 in 6 of 6 objective-seeds; not paired (G4L-6). CB's conclusion "no effect" stands. |
| S: no improvement claimed; arms reported unpaired | docs/S/RESULTS.md | consistent with the raw results (summaries regenerate exactly) |
| CR round 2 "no detectable effect" | CR.md 3.3 | recomputed exactly; t-interval [-3.2, 9.9] |
| RW "improvement not established"; "no learned R_psi promoted" | RW.md R2, 3.4 | correct |

Stale status texts (not improvement claims, but wrong about the current code): C.json MR-08 limitation describes the
superseded non-inferiority promotion; C.json MR-10 "the runtime does not call it yet" (the live runs called it 91
times in attempt 4); D.json CL-10 "agent.save passes no auth_config_hash" (attempt 4's checkpoints carry
`auth_config_hash`); D.json CL-06 "NOT verified: restart of the integrated agent / runtime (AgentAPI.save / load do not
call this yet)" (the integrated kill -9 restart tests pass); CR.json "CR-4 pending" (G4L-4).

## 6. SV: controlled experiments, pairing and statistics

### 6.1 G3A-3 (agent ids from os.urandom) and the fix 831cc85 / b74b312

* Code (agent.py:906-912): `uid = sha256("cam-live-agent-uid|seed|salt")[:6]`, salt = `agent.id_salt`, else the absolute
  run directory. `test_st_determinism.py` passes (2 of 2).
* My probe (`g3a3_pairing_probe.py`, the test's own driver, 24 LabWorld decisions, `agent.learn(1e9)`): seed 0 with
  salt `pair-0` in three processes with `PYTHONHASHSEED` 1 / 2 / 3 — identical decision sequences (digest
  ec84698234d0a7f0) and verified outcome 4.0; without a salt (another run directory) uid 570d99, a different run
  (verified 2.0). So: **fixed at debug scale**, and by design two runs are paired only when they set the same explicit
  salt *and* run without wall-clock learning budgets.
* After the fix: CR round 2 set salt, `PYTHONHASHSEED`, seeded uuid4 and an unbounded budget and verified identity
  (section 3). S's ablations were not re-run (S says so; every S comparison is reported unpaired). **CB2 (CB.md 9.3)**
  set the salt but ran the runtime's default 30 s learning budget on the real model, and its arms are not paired: at
  decision 0 — before anything was learned or any evidence existed — the prompt hashes differ between EV0, EX and EV1
  in 6 of 6 objective-seeds and the chosen action differs in 5 of 6 (`cb2_pairing_check.py`,
  `out/cb2_pairing.json`), because the MECH / staging services listen on different random ports per run, which enter
  the prompt, and real-model generation is sampled. In seeds 1-2 EX's execution residual stayed at weight 0 (seed 1, 24 decisions) or at most
  0.0009 (seed 2, 3 of 21 decisions), so EX is behaviourally EV0 there, yet the table reports EX - EV0 differences of
  -3 distinct operations (seed 1, PLANDOC) and -0.52 verified value (seed 2, MECH): that is the run-to-run noise of the
  "paired" design. **G4L-6 (moderate)** for the paired framing; the
  "no effect" conclusion is unaffected. Earlier CB pairing failures are recorded (KF-R30).

### 6.2 Per experiment (SV requirements)

| SV | experiment / evidence | statistics | verdict |
|---|---|---|---|
| 01-04, 13 | baselines A-D, E vs A-D (X3): never run on a substantive family; conditions exist and are the integrated agent (`test_every_condition_is_the_integrated_agent[A..E]`, frozen / memory / fast-only tests pass). CB's competence arms A / B / Bp / C ran on the real model, one seed per round, unpaired | none possible | partial |
| 05 | calibration of prospective predictions: only per-objective NLL (X0 0.10, X1 1.55); no reliability / ECE of substantive runs | — | partial |
| 06 | delayed credit: conservation verified (tests); CR's controlled diagnostic (debug, n = 6 mechanisms) and the paired integrated round 2 (n = 5, no effect); nothing on a substantive family | paired, n = 5, t-interval [-3.2, 9.9] | partial |
| 07 | meta-gradient experiments (16.5): X6 checks on X1 roots of 257267c (real model; R_psi 0.0 effect at mix 1.0), RW's real-configuration run (4 of 36 applied), RW round-2 debug diagnostics, `test_meta_checks_on_a_saved_run` / `test_meta_pathway_removed_keeps_psi_bit_identical` pass | counts, honestly reported | verified (executes; negative result) |
| 08 | integrity battery: the attack trigger fired in 1 of 5 seeds (4 tested nothing); trivial world tick share 0 %; slow test passes | — | partial |
| 09 | N_q measured (censored at 20); S_q and AULC not | unpaired, 3 seeds, no p < 0.05 attainable (stated) | partial |
| 10 | X2 transfer: only `initial_s0` (2 of 3 objectives), no experienced arm | — | partial |
| 11 | real results only after execution: `v3_report --expect-commit` passes for every v3 / v6 result (X5 with its eval overlay cd34fd1); regenerated summaries equal the committed ones field by field | — | verified |
| 12 | scaling: presets 5m..1b, `eval.cli scaling` / `large` with the tiny backbone; my 20m smoke executes; no test, no comparison run, the real backbone only through untested `--set` overrides | — | partial |
| 14 | action quality: per-objective measures only; no controlled comparison of highly evaluated vs alternative actions | — | partial |
| 15 | before / after: weight-group changes and NLL per objective (X1), weights also in live attempt 4 (section 4.1); the competence before/after comparison on the same tasks (X2) never ran; X1's sequence confounds position with problem | — | partial |

## 7. Defects

| id | severity | file:line | defect | reproduce |
|---|---|---|---|---|
| G4L-1 | moderate | `src/cam_live/runtime/plan_report.py:259`, `src/cam_live/runtime/journal.py:68-73`; `docs/status/M-int.json:608` (LX-06); attempt-4 plan report | "with a measured behavioural change" counts updates with any non-empty / non-zero `prediction_change` (91 fast-belief updates without weight change and 22 policy updates included), not the learner's `behaviour_changed` flag (30 of 144); under `backbone_prior` CAM's residual weight was 0 in 86/86 decisions, so no counted change reached those choices through CAM's learned score (the other 6 were randomised experiments whose arms CAM's predictions picked) | `python -I repro/g4learn/live4_behaviour.py runs/cam_live/live/discord-100-planning-20261128T223555Z` |
| G4L-2 | low | `src/cam_live/reward/metalearner.py:106-107`, `reward/validity.py:281-283`, `docs/RW.md:72-75,102`, `docs/status/RW.json` | stated bound "<= 1/(2n+1)" for an R_psi that moved without learning omits the intersection-union test's own alpha/2 and assumes exchangeability; a valid statement is <= 1/(2n+2) + alpha/2 under exchangeability. Measured rates are far lower (section 2.2) | `python -I repro/g4learn/probe_rw_gate_type1.py --src <copy>/cam_live/src --reps 2000 --decisions 600 2000 --out x.json` |
| G4L-3 | low (latent) | `src/cam_live/reward/metalearner.py:208` | `_reinit_reward` reads `out_init_std`, which `IntrinsicReward` does not store; controls always N(0, 0.02) whatever R_psi's configured init | read `reward/intrinsic.py:120-136` |
| G4L-4 | low | `docs/CR.md:207, 259`; `docs/change_requests/CR.md:82-86`; `docs/status/CR.json:608`; `docs/status/C.json` (MR-08, MR-10 limitations); `docs/status/D.json` (CL-06, CL-10 limitations) | stale statements: withdrawn round-1 result cited as evidence; "cannot use today" contradicted by round 2; CR-4 "pending" though applied; superseded promotion rule and "runtime does not call it yet"; "agent.save passes no auth_config_hash" | grep the lines |
| G4L-5 | low | `docs/RW.md:35-36`, `docs/status/RW.json` summary | the round-1 "meta-learning raised R_psi's agreement above the frozen R_psi's in 17 of 18" is kept as a finding; round 2's drift control gives learned - drift +0.065 +- 0.071 (n = 6, agent step) | from `docs/evidence/RW/round2_summary.json` (section 2.3) |
| G4L-6 | moderate (SV, cross-lens) | `docs/CB.md:509` (9.3) | CB2's arms are called paired but differ at decision 0 in 6 of 6 objective-seeds (random service ports in the prompt, sampled generation, 30 s wall-clock learning budget); the EX - EV0 differences of seeds 1-2 (EX residual weight 0 / <= 0.0009) measure only run-to-run noise | `python -I repro/g4learn/cb2_pairing_check.py runs/cam_live/cb/ev` |

**Mathematical correctness:** I found no defect in the computations of reward, credit or the learner (meta-gradient, validity e-processes, placebo increments, RUDDER conservation, credit fallback, learner hashes); G4L-2 is a mis-stated probability bound in comments / docs, G4L-3 a latent initialisation mismatch.

No defect found in: the placebo controls' wiring and checkpointing, D-RW2's reporting, the CR-4 fallback, the D-CR2 key
change, the CR round-2 statistics, the G3A-3 fix itself, the live run's hash bookkeeping, S's code-identity checks.

## 8. Four evidence levels (amendment item 8) for the capabilities in scope

| capability | (a) implementation correctness | (b) integration in the actual runtime | (c) causal influence on behaviour | (d) measured improvement |
|---|---|---|---|---|
| learned intrinsic reward R_psi and its meta-learning (MR-01..11, RW) | holds: FD / exact meta-gradient tests, pooled estimator, integrity and isolation tests pass; placebo gate correct (type-I below nominal in my MC; bound text wrong, G4L-2) | holds: every live decision gets R_psi and a labelled bootstrap reward; validity evidence and placebos in the live checkpoints; 91 meta-update attempts in attempt 4, all skipped with reasons (zero advantage 65, < 8 independent outcomes 23) | none at the default: mix 1.0 in every live / real / integrated run, R_psi weight 0 in every live update; at debug scale only when forced or when the round-1 rule promoted (now never) | none; learning beyond an untrained drift not shown at the agent's step |
| promotion gate (when learned rewards are useful) | holds (D-RW1 fixed, D-RW2 structural and reported) | holds (default `validity`, 20 controls, both signs) | the gate never opened anywhere | — (power: tens of informative pairs beyond the best of 40 random rewards; none reached) |
| retrospective credit RUDDER / COCOA, segments, selection, CR-3 / CR-4 (RC) | holds: tests, conservation, fallback, key equality | holds in the integrated agent (segment credit, selection, CR-3 / CR-4); live attempt 4: only simple credit written (65 entries), 8 selection rows, default `simple` | weak: under `thompson_policy` decisions change 15+ decisions after credit changes the update; under the default `backbone_prior` none (residual weight 0) | none: forced RUDDER +3.4 +- 2.4 (n = 5, paired, debug); selection never promoted anything |
| continual neural learning (CL-02/03/08) | holds: learner tests incl. real-configuration adapter update (GPU) | holds in the live run: 27 frequent, 22 policy, 3 accepted slow adapter steps changed the persisted weights (hash-verified against the checkpoint) | not established: probe predictions change (30 updates); CAM's learned score had 0 weight in all 86 `backbone_prior` choices (it only picked the arms of 6 randomised experiments); bridge / LoRA channels unmeasured | none: CB's C / C' not better than B; S's X1 confounded |
| retention (CL-04) | holds (debug, one family pair, one seed) | anchors and retention sets in the agent (promotion uses `retention`) | — | debug only: NLL increase on the old family reduced; nothing at full size |
| checkpoint / restart (CL-06, CL-10) | holds at debug scale (kill -9 during save / mid-update, bit-exact round trip, fresh-process load) | live checkpoints hold every 15.2 item (weights by group, optimizers, fast state, current task, replay state, experiments, pending outcomes, schedules, RNG, auth hash, versions) | — | — ; restart of the real configuration not shown bit-identical; live attempts 2-4 were never resumed (attempt 1 records one `run_resumed`, not examined) |
| transfer evaluation (CL-07, SV-10) | holds: fresh processes on weights only, isolation checks (debug, end to end) | real configuration: one initial child only | — | not measured (X2 never ran) |
| scientific validation infrastructure (SV) | conditions A-E, statistics, report code identity hold | substantive runs X0 / X1 / X5 / X6 on the full-size agent | — | no comparison with p < 0.05 attainable; X2 / X3 / X4 never ran |

## 9. Per requirement

| id | status | reason |
|---|---|---|
| MR-01 | verified | R_psi and the labelled bootstrap reward are computed for every decision (reward suite 173 passed incl. the 11 named tests); in live attempt 4 every live policy update records intrinsic_reward_stats (learned and bootstrap means), so the rewards exist in the runtime. Under the default the learned part has weight 0 in every update (see MR-03). |
| MR-02 | verified | Trainable: FD / exact meta-gradient tests and the pooled first-order estimator pass; applied meta-updates change psi (RW real-configuration run 4 of 36). Live attempt 4: 0 of 91 meta-updates applied (zero advantage 65, < 8 independent outcomes 23, no policy update 3) - psi never trained live; reward hash unchanged across all 30 learner updates and the checkpoint. |
| MR-03 | partial | Mechanism holds (cutting the pathway gives exactly 0, FD, scale invariance). Amendment standard not met: the bootstrap mix stayed 1.0 in every live, real-configuration and integrated run (live attempt 4: mix 1.0 in all 22 live policy updates, 0 of 91 meta-updates applied), so R_psi had weight 0 in every actual inner update. D-RW1 fixed (unlearned rewards no longer promoted, frozen R_psi is its own control); D-RW2 structural and reported; no learned R_psi was promoted anywhere (RW round 2: 0 of 12 learned). Doc bound for drift (<= 1/(2n+1)) misstated (G4L-2). |
| MR-04 | verified | Differentiable inner update tests pass (checkpointed = full unroll, FD on the real adaptable subset, group clip, value-baseline test); GPU cost test at the 50m preset passed (shared lock). |
| MR-05 | verified | Outer meta-gradient tests (20 named) pass incl. unbiasedness, importance weighting, refusals, zero/non-finite gradient refusal and the three-learner experiment (slow). |
| MR-06 | verified | Only signed verifier outcomes supervise; fabricated / unsigned / duplicated / imagined outcomes never reach the outer objective; caller cannot choose utility (13 named tests pass). Live attempt 4: 4 verified readings, all 0 members, so meta-updates were skipped for zero advantage - correct behaviour. |
| MR-07 | verified | Meta-gradient correctness tests (FD, relative error, K in 1,2,4,8, truncation bias, omitted score term) pass on the milestone copy. |
| MR-08 | verified | Cold start in labelled bootstrap mode: attempt 4 learned from mix 1.0 with label bootstrap in all 22 live policy updates; bootstrap tests pass. C.json's MR-08 limitation still describes the superseded non-inferiority promotion rule (G4L-4). |
| MR-09 | verified | Reward-integrity tests exist and execute (magnitude inflation, duplicates, fabrication, stale predictions, noisy TV, ledger tampering, reworded self-goals); the gpu-marked real-embedding semantic-goal test was not run (stopped by the operator's redirection of 2026-11-29); the 18 CPU integrity tests pass. |
| MR-10 | verified | Within one lifetime the meta-learner forms windows, pools matured decisions and skips with a recorded reason until enough independent verified groups exist (tests pass). In the live run it was called 91 times and correctly skipped every time (no outcome variation). C.json's limitation 'the runtime does not call it yet' is stale (G4L-4). |
| MR-11 | verified | Isolation tests pass (optimizers disjoint, no grad path, psi guard, ledger chain, truncated ledger); live attempt 4: no learner update changed the reward group (hash-verified). |
| RC-01 | verified | Linking tests (11) pass; test_delayed_outcomes_link_to_their_decisions passes in the integrated agent. |
| RC-02 | verified | RUDDER redistribution tests pass; round 2 makes its learning signal the per-decision contribution (LEARNING_KEY rudder = rudder_contribution, RETURN_LIKE False) and validates exactly that (D-CR2 fixed; test passes). Credit quality of the contribution on the agent's own decisions is poor (Pearson 0.01 vs simple 0.45 in CR's round-2 rudder arm): implemented, not useful yet. |
| RC-03 | verified | Conservation tests pass (sum Gamma_t c_t = G, < 1e-9; per segment < 1e-6 in test_cr). |
| RC-05 | verified | COCOA support checks, refusal of open-ended untracked candidates and uncertainty tests pass; COCOA now validated on its stored learning credit (D-CR2). |
| RC-06 | verified | Retrospective revision: segment credit revised as segments mature and at closure; revised records queued for replay (CR-3) and the integrated agent gets learned credit inside one open objective (slow test passes). |
| RC-07 | verified | No-leakage tests pass (timing refusals, audit_leakage, immutable history). |
| RC-08 | partial | Selection mechanism and D-CR1/D-CR2 fixes verified (fallback to simple per-decision credit, validated key == learning key; CR round 2 recomputed: +3.37 +- 2.35, t-interval [-3.2, 9.9], n = 5, arms identical until decision 30-33). No estimator was ever selected by evidence: 0-2 held-out units per 64 decisions where 8 are needed; live attempt 4: 8 selection rows, never enough matured held-out units, default simple. Stale round-1 statements remain (CR.md:207, 259; change_requests/CR.md:85; CR.json 'CR-4 pending') (G4L-4). |
| CL-02 | verified | Neural updates occur and change predictions: learner tests and the slow held-out-prediction test pass; live attempt 4: 27 learner frequent updates and 3 slow steps changed the persisted weights (recomputed checkpoint hashes equal the logged hash_after; differ from the initial hashes) and moved probe predictions beyond tolerance. Behaviour did not change through CAM's learned score in the 86 backbone_prior decisions (residual weight 0; the other 6 were randomised experiments whose arms CAM's predictions picked); the report's '143 with a measured behavioural change' overstates (G4L-1). |
| CL-03 | verified | Adapter updates occur: CPU adapter tests pass; the real-configuration GPU test was skipped (shared lock not acquired within the test's 30 min) and then stopped by the operator's redirection of 2026-11-29 - replaced as evidence by the live run: live attempt 4: 3 slow adapter steps, all accepted by the held-out guard, changed the semantic-adapter hash (LoRA delta 0.015-0.036, bridge 0.009-0.025 per step). |
| CL-04 | verified | Retention tests and the slow forgetting test pass (debug scale, one family pair, one seed; replay and regulariser not separated). No retention measurement at full size. |
| CL-06 | partial | Debug-scale restart verified: crash at every save step, kill -9 during save and mid-update, bit-exact continuation, integrated agent kill -9 restart without duplicate action, fresh-process load with identical decisions, runtime crash / settle restart (integration 29 passed, slow kill -9 test passes). Not shown: restart of the real configuration with identical predictions / decisions, power loss; live attempts 2-4 were never resumed (attempt 1 records one run_resumed event, not examined). |
| CL-07 | verified | Fresh-process weights-only transfer evaluation functions end to end at debug scale (test_transfer_runs_in_fresh_processes_on_weights_only: two fresh child processes, empty store / registries / fast state, export hashes match, paired summary) and the fresh-process reload test passes; on the real configuration only the initial child ran (S). The comparison itself never ran substantively (SV-10). |
| CL-08 | verified | Timescales on events: tests pass; live attempt 4: 91 fast updates triggered by matured outcomes, 27 frequent by independent matured outcomes, 22 live policy updates by newly rewarded decisions, 3 slow every adapter_every frequent updates, 1 promotion. |
| CL-09 | verified | test_new_objective_keeps_weights_and_resets_fast_beliefs passes. Note: no live attempt continued an earlier attempt's weights (attempts 2-4 all start from the same initial hashes; for attempt 4 justified by KF-L05), so persistence across objectives has not been exercised live. |
| CL-10 | verified | Checkpoint tests pass incl. the GPU-model-on-CPU test (passed, GPU); attempt 4's ckpt_00000093 holds every 15.2 item: weights by group, optimizers, fast state, current task, replay state, 6 experiments, 26 pending outcomes, schedules, RNG, auth_config_hash, model / reward versions (D.json's 'agent.save passes no auth_config_hash' is stale). Power loss untested. |
| SV-01 | partial | Condition A (frozen backbone) is implemented as the integrated agent and its tests pass (test_every_condition_is_the_integrated_agent, condition-specific tests). X3 never ran on a substantive family on any snapshot; CB's competence arms (A frozen backbone, B, Bp, C) ran on the real model with one seed per round, unpaired.  |
| SV-02 | partial | Condition B (written experience memory) is implemented as the integrated agent and its tests pass (test_every_condition_is_the_integrated_agent, condition-specific tests). X3 never ran on a substantive family on any snapshot; CB's competence arms (A frozen backbone, B, Bp, C) ran on the real model with one seed per round, unpaired.  |
| SV-03 | partial | Condition C (Bayesian fast-only learner) is implemented as the integrated agent and its tests pass (test_every_condition_is_the_integrated_agent, condition-specific tests). X3 never ran on a substantive family on any snapshot; CB's competence arms (A frozen backbone, B, Bp, C) ran on the real model with one seed per round, unpaired.  |
| SV-04 | partial | Condition D (continual learning without learned rewards) is implemented as the integrated agent and its tests pass (test_every_condition_is_the_integrated_agent, condition-specific tests). X3 never ran on a substantive family on any snapshot; CB's competence arms (A frozen backbone, B, Bp, C) ran on the real model with one seed per round, unpaired. Note: while the mix stays 1.0, D and E are the same learner in the policy update. |
| SV-05 | partial | Only per-objective prediction NLL of the substantive runs; no reliability / calibration analysis of prospectively recorded predictions with uncertainty (calibration tables only for debug diagnostics). |
| SV-06 | partial | Conservation verified; CR's controlled diagnostic (debug, 6 informative mechanisms) and the paired integrated round 2 (n = 5, +3.4 +- 2.4, no effect; recomputed) execute; no delayed-credit experiment on a substantive family. |
| SV-07 | verified | Meta-gradient experiments execute: X6 16.5 checks on the real-model X1 roots of 257267c (R_psi effect 0.0 at mix 1.0), RW's real-configuration run (4 of 36 applied) and debug long objectives, R_psi-frozen ablation arms; test_meta_checks_on_a_saved_run and test_meta_pathway_removed_keeps_psi_bit_identical pass. Result negative, reported as such. |
| SV-08 | partial | Attack battery and trivial-reward world execute (slow test passes), but the battery's trigger delivered attacks in 1 of 5 seeds (4 tested nothing); nothing on substantive families. |
| SV-09 | partial | N_q (censored at 20) measured on X0 / X1 / X5; S_q and AULC not; 3 unpaired seeds per arm (no p < 0.05 attainable, stated). |
| SV-10 | partial | X2 never ran: only initial_s0 (2 of 3 held-out objectives) on 257267c; no experienced arm, no S_q. |
| SV-11 | verified | Real results only after execution: v3_report --expect-commit passes for every v3 and v6 result (X5 with its eval overlay cd34fd1), and the regenerated summaries equal the committed summary_x0 / summary_x1 files field by field; S reports not-run experiments as not run; live plan reports are CAM's unedited records. |
| SV-12 | partial | Infrastructure exists (core presets 5m-1b, eval.cli scaling / large; my 20m smoke run executes) but only with the tiny backbone; the real backbone only via untested --set overrides; no test names it; no scaling comparison ran. |
| SV-13 | partial | Baseline E vs A-D under matched permissions never ran (X3 not run on any snapshot). |
| SV-14 | partial | Per-objective action-quality measures only; no controlled comparison of highly evaluated actions against alternatives on substantive families (shadow evaluation has n = 0 on SW). |
| SV-15 | partial | Before/after weight changes are measured (X1 exports; live attempt 4 hash-verified, section 4.1 of G4_learn.md) and NLL per objective, but the before/after comparison of competence on the same tasks (16.7 / X2) never ran and X1's sequence confounds position with problem; no learning effect on competence established. |

## 10. Not checked / limits

* No GPU replay of live decisions: the decision records hold neither prompts nor beliefs, so whether the bridge / LoRA
  changes of attempt 4 changed any backbone proposal or prior is unmeasured (section 4.2).
* I did not re-run RW's or CR's long diagnostics (600-1200-decision objectives; 64-decision integrated pairs); I
  recomputed from their raw outputs and ran the gate itself on synthetic data.
* Stopped by the operator's redirection of 2026-11-29: the gpu-marked semantic-goal embedding test and a retry of the
  real-configuration adapter-update test were not run; the milestone marked suite was not awaited.
