# G4-core — independent verification of CAM Live's core intelligence at milestone 2f55078 (NA, PI, SE, AE)

Verifier G4-core (lens `core`). I wrote none of the code I checked. Milestone commit **2f55078**
(`2f550789e0600d78ea82a1347e75e30d7f8e3d71`). Everything below was read or executed on my own `git archive 2f55078`
copy (`scratchpad/G4/core/cam_live`, `PYTHONPATH=<copy>/cam_live/src`). Live runs were only read; the two real-model
measurements ran on **copies** of attempt 4's final checkpoint and learner directory. GPU: 2 holds of the shared lock
(86 s and 97 s inside the lock), each with a 13-minute watchdog. Probes and outputs:
`docs/verification/repro/g4core/` (`out/` holds every number quoted here).

The live run analysed is **attempt 4** (`runs/cam_live/live/discord-100-planning-20261128T223555Z`, code 7b9f026,
92 decisions). Its default decision path is the one at 2f55078: `git diff 7b9f026 2f55078 -- src configs` touches
`agent.py`, `policy.py` and `eval/competence.py` only, and every change in the first two is behind a flag that is off by
default (`prior_exec_residual`, `proposer_evidence_chars`, `proposer_resources`) or is recording only (`z_exec`, the
execution calibration is fed but never read with the flag off, extra keys in `objective_ops` that
`_memory_digest` does not print).

Levels (amendment 2026-11-28 item 8): (a) implementation correctness, (b) integration into the actual runtime,
(c) causal influence on behaviour, (d) measured improvement in learning or competence.

## 0. Summary

**What decides at 2f55078.** In attempt 4, 86 of 92 decisions used rule `backbone_prior` and 6 were randomised
experiments. In all 86, CAM's learned residual had weight **exactly 0** (share TV <= 2.1e-16): 60 calibration
observations, every verified progress value 0, so the regression's scale is undefined and the posterior stays the
prior (beta_cam 0, LCB -0.25). The distribution was therefore `0.98 softmax(backbone log-preference + outcome
novelty) + 0.02 uniform`. 77 of 92 chosen actions were written by the backbone.

**CAM's experiential network still decided four things** (NA-06):

1. **The 6 randomised experiments (6.5 % of the live decisions)** bypass `backbone_prior` and its evidence gate
   (`agent.py:2284-2287`). CAM's *uncalibrated* world model picks both arms (`DecisionMaker.propose_experiment`; I
   recomputed all 6 arm pairs exactly from the recorded values), and a coin picks between them. The arms were always
   schema-walker candidates. The backbone's preferred candidate was never an arm. The chosen actions had backbone
   prior probabilities of 4e-23 to 0.13. These experiments produced 5 of the 6 blank-tab browser actions
   (`open_tab {}`, `scroll`, `select_tab`) that the attempt-4 README lists under "web navigation: none". The sixth was
   drawn at the floor's probability of 0.0013. They cannot inform
   anything: each has one unit, compares tied predictions (0.0345 against 0.0343) on a metric that is 0 at every
   reading, and none of the 5 that matured reached a conclusion. Across CB's own `backbone_prior` evaluation runs, 47
   of 511 decisions (9.2 %) were such experiments. CB.md and `policy.py:31-33` ("an untrained or poorly trained
   controller therefore has no say") do not account for this. **Defect D-G4C-1.**
2. **Composition of C_t.** The trainable policy ranks 6-7 of the 13-16 non-backbone slots (`_offer`). In the 86
   `backbone_prior` decisions those policy-ranked candidates received **0.8 %** of the probability mass, and none was
   chosen (0 of the 84 decisions whose slot roles I could reconstruct).
3. **Tool order in the proposer prompt.** This is ranked by the same policy. I did not measure its effect.
4. **The latent bridge into the backbone.** Its output weights moved from 0 to norm 0.014 per layer in 3 slow steps.
   Read through it, the backbone prior of a decision's candidates changes by a median of 0.56 nats (max 0.99) when the
   decision's own belief is replaced by another decision's. The argmax changed in 1 of 10 decisions, with TV of
   0.0006-0.086. A control in a second hold shows that this is **not learned conditioning**:
   * the scorer is deterministic (repeat: 0.0);
   * zeroing the bridge's output weights reproduces the no-latent prior exactly;
   * yet perturbing the decision's own belief by 1e-3 of its norm moves the prior as much (median 0.53 nats, TV
     0.012) as replacing it by another decision's belief (0.56 nats, TV 0.004; beliefs 1-30 % apart).

   The bridge adds 3e-6 to 1.5e-4 of the residual stream, and bf16 rounding through 36 layers turns any change of it
   into ~0.5-nat noise in the prior. What reaches the decision from CAM's belief through the bridge is numerical
   noise, not information (D-G4C-7).

Everything else that is learned has **no causal influence on the default decisions**: the world model's value
samples, the calibrated policy preference and imagination all enter only through the weight-0 residual. CAM's own
`thompson_policy` distribution differs from the one used by TV 0.89 on average, and its argmax agreed with the
prior's in 1 of 86 decisions. Under the configured default, CAM is therefore a frozen-LLM selection with three
additions: a count-based novelty factor (which changed the argmax in 12 of 86 decisions), uncalibrated world-model
experiments (6 of 92), and information-free bf16 noise passed through the bridge.

**Does CAM's learned machinery work at full size, from the live records?**

* **Execution predictions have no skill.**
  * CAM's prospectively registered `action.succeeded` predictions scored AUC **0.43** (n = 97) and Brier 0.230,
    against 0.2175 for the in-sample base rate.
  * The calibration slope from the project's own report was -0.82 [-2.23, 0.59].
  * The first half scored AUC 0.42 and the second half 0.47.
  * A one-line rule that uses only the previous write's result reaches AUC **0.83** (writes only: 0.79 vs CAM 0.52).
  * The refusals (a write rate limit of 10 per hour) were predictable from the history CAM had. CAM did not learn
    them in 92 decisions and 97 supervised outcomes.
* **The context is still ignored after F1 and F2.** G3-act's measurement on attempt 4's final checkpoint (real
  model; F1 and lr 1e-4; fresh agent) gives:
  * removing a decision's items moves later beliefs by a median of **5.1e-4** relative (G3-act's pre-F1 checkpoint:
    3.3e-4);
  * keeping only the newest 3 items changes the world-model NLL by **-4.1e-5** nats;
  * beliefs move by a median of only 0.016 between consecutive decisions.

  F1 itself holds in the live run: the semantic projection is bit-identical to its seeded initialisation after 92
  decisions. It did not make the predictions context-sensitive, which PS §7.5 says it had not established.
* **Success estimation is flat.** P(success) stayed at 0.4957-0.5011 over 93 updates, and the candidates of a
  decision differed by a median of 0.002.
* **No revision of approach.** There were 56 identical repeats in 92 decisions, and the same operation mix and
  refusal rate in every third of the run (denied 9 / 6 / 10). After a refused action, the next action was the same
  operation and was refused again 8 times out of 25.

**Re-checked fixes.**

* D-IMP1, D-IMP2 and D-IMP3 hold (§3). One G3-core probe was cache-confounded: a variant with a fresh target confirms
  the D-IMP2 fix (target change 0.0 while the adapted embedding moves 2.4 % / 23 %).
* PS's F1 is correct and active in the live run. F2 is in `configs/cam_live.yaml`.

**Verdicts (35):**

| status | count |
|---|---|
| verified | 24 |
| partial | 10 |
| failed | 1 (AE-02) |
| unverified | 0 |

Details are in §6.

## 1. The decision path at 2f55078 (read, then measured on attempt 4)

### 1.1 As implemented

* `configs/cam_live.yaml` sets `agent.selection_rule: backbone_prior` and `proposer_memory_chars: 2400`, and sets
  nothing about experiments. The `AgentSettings` default `experiment_rate` 0.1 and `experiment_min_flip` 0.2
  (`agent.py:91-92`) therefore apply. The `AgentSettings` default rule stays `thompson_policy` (`agent.py:86`), which
  is what the integration tests use.
* `CamLiveAgent.propose` (`agent.py:1438-1540`) builds the candidate set in this order:
  * the pool is formed from walker, grounded and skill candidates;
  * `policy_distribution` ranks it, and that ranking orders the tools in the proposer prompt (`agent.py:1484-1491`);
  * the backbone proposes from that prompt with `latent=b`;
  * `_offer` takes up to max(`backbone_slots`, `backbone_share` x k) = 8 backbone proposals and fills half of each
    remaining group by the policy's ranking, the rest uniformly at random (`agent.py:1680-1730`);
  * `action_prior_scores(model, prior_prompt, cands, latent=b)` gives the backbone's log-preference of every offered
    candidate (`agent.py:1519-1529`).
* `evaluate` (`agent.py:2231-2270`) adds the world-model and evaluator predictions, the novelty factor
  (`prior_logp = prior_raw + novelty_logp`, `agent.py:2247-2254`) and the planner's imagined continuations when
  `allowed >= 1`.
* `select` (`agent.py:2273-2328`): with probability `experiment_rate`, `propose_experiment` takes the pair of the
  top-6 candidates by UCB whose order is most uncertain. If its flip probability is >= 0.2, the decision is a
  **randomised assignment between those two arms**, and `backbone_prior` is not consulted (`agent.py:2284-2287`,
  `policy.py:1179-1260`). Otherwise `DecisionMaker.select(mode="backbone_prior")` runs.
* `DecisionMaker.backbone_prior` (`policy.py:1029-1077`) computes `p = mean_s softmax((l + w sd(l) zc_s) / T)`,
  floored at eps 0.02 (`apply_floor`):
  * `zc_s` is the complete `thompson_policy` score (`policy.py:977-1027`: world-model value samples, the calibrated
    policy preference and the calibrated imagined preference), standardised per sample;
  * `w = max(0, LCB(beta_cam)) / max(beta_bb, 0.05)` from `PriorResidualCalibration` (`policy.py:519-570`);
  * the calibration is fed in `update_beliefs` with `reward.inner.verified_progress` (`agent.py:2118-2139`).

  This matches CB.md §2 except that CB.md does not mention the experiment branch.
* **The gate cannot open while verified progress is constant.** `SelectionCalibration.scale` is None while every
  observed y is 0 (`policy.py:409-415`), and the posterior is then the prior. On the planning objective (members = 0 at
  every reading) the gate therefore cannot open, however many observations accumulate (60 in attempt 4). CB.md §9.2
  documents this.

### 1.2 Measured on attempt 4 (`repro/g4core/decision_share.py`, `out/attempt4_decision_share.json`)

| | value |
|---|---|
| rule applied | `backbone_prior` 86, `randomized` 6, fallback 0, prior errors 0 |
| CAM residual weight (all 86) | 0.0; share TV max 2.06e-16; last calibration n 60, beta_cam 0.0, LCB -0.25 (scale undefined: all y = 0) |
| chosen candidate written by | backbone 77, schema walker 15 (6 experiments, 8 randomly-included walker candidates, 1 of unknown slot role) |
| mass under `backbone_prior` | backbone-written 0.883, randomly-included walker 0.096, policy-ranked walker 0.008, unknown role 0.013 |
| chosen from a policy-ranked slot under `backbone_prior` | 0 of 84 (roles reconstructed from `diagnostics.offer` in 88 of 92 decisions) |
| outcome novelty (non-neural, count-based) | non-zero in 84 / 86; changed the argmax in 12 / 86; TV to the novelty-free prior 0.079 mean, 0.39 max |
| CAM's own `thompson_policy` distribution vs the one used | TV 0.89 mean; same argmax in 1 / 86 |
| inside CAM's (weight-0) score | policy share TV 0.057, imagination share TV 0.032 (horizon 1, 2 from decision 85; imagination calibration scale undefined) |
| floor | decision 82 was drawn at probability 0.0013 (eps / 16) |

**Experiments.** I recomputed each pair from the recorded `q_goal - net_cost` and `q_goal_epistemic_std`:

| decision | arms (both walker) | flip prob. | backbone prior rank of the arms | prior prob. of chosen | result |
|---|---|---|---|---|---|
| 9 | `browser.scroll {nth 1}`, `browser.open_tab {}` | 0.500 | 10, 13 | 4.2e-23 | ok |
| 25 | `browser.scroll`, `internal.inspect {results}` | 0.499 | 13, 4 | 2.7e-16 | ok |
| 49 | `browser.open_tab {t1}`, `browser.scroll` | 0.498 | 4, 14 | 4.5e-10 | ok |
| 66 | `browser.select_tab {t1}`, `browser.read {t1}` | 0.496 | 10, 12 | 1.6e-11 | ok |
| 74 | `browser.select_tab {t1}`, `browser.scroll {t1}` | 0.496 | 6, 9 | 2.0e-11 | ok |
| 87 | `browser.scroll`, `discord.modify_guild {...notifications 1}` | 0.500 | 10, 1 | 0.13 | denied |

The registered experiments (`experiments.jsonl`) each ask "which gives more of: the objective metric", have 1 unit
and `supported: None`. 5 matured, 1 is still running, and 20 of 25 experiment outcomes are `unobservable`. CB runs
(`repro/g4core/cb_rules.py`, `out/cb_runs_rules.txt`, `runs/cam_live/cb/{gpu,ev,pl}`): 47 of 511 decisions were
randomised. CAM's goal residual weight was 0 in every run. The CB2 execution residual (off by default) reached 0.295
in EX seed 0 only.

## 2. Does the learned machinery work at full size? (live records and two real-model measurements)

### 2.1 Execution predictions (`repro/g4core/exec_prediction_skill.py`, `registry_score.py`)

* The learner's own prediction registry checks out:
  * the hash chain verifies (7,873 entries);
  * all 381 resolutions are later than their registration;
  * the project's prospective calibration report runs on it (`PredictionRegistry.score`: 366 scored).
* `action.succeeded` (n 97, 66 executed):

  | | value |
  |---|---|
  | AUC | 0.435 |
  | Brier | 0.2299 [0.184, 0.276] |
  | Brier of the in-sample base rate | 0.2175 |
  | calibration slope | -0.82 [-2.23, 0.59] |
  | ECE | 0.089 |
  | AUC by half | 0.420 / 0.474 |
  | Brier by half (base rate) | 0.216 (0.207) / 0.243 (0.227) |

* Over the 91 chosen actions with a prediction, CAM's AUC is 0.43. The rule "a write right after a refused write is
  refused" gives 0.83. On the 55 writes (30 refused), CAM scores 0.52 against the rule's 0.79.
* The information was in the history, and the world model, which these outcomes supervised for 91 fast and 49
  frequent updates, did not acquire it.

### 2.2 Context use after F1 / F2 (GPU hold 1; `repro/g4core/live_probe.py`, `out/live_probe_attempt4.json`)

G3-act's `iv_sensitivity.measure`, unchanged, on attempt 4's final checkpoint `ckpt_00000093` (copied), the
2f55078 code and the default configuration (Qwen3-4B + 50m, F1 active, `lr_experiential` 1e-4). The agent was fresh;
F1's projection is bit-identical to its seeded initialisation:

| measure (40 records) | attempt 4, F1 + F2 | G3-act, ST long run (pre-F1) |
|---|---|---|
| relative change of later beliefs when a record's items are removed | median **5.1e-4** (max 8.3e-3) | 3.3e-4 |
| relative change between consecutive decisions | median 0.016 (bimodal: 3e-4 to 7e-3 and 0.22-0.25) | 0.19 |
| world-model NLL, newest 3 items minus full context | **-4.1e-5** nats | 7e-5 |
| realised information value, recomputed with the final weights | median 5.5e-6 nats | 3e-6 |

PS §7 established that the full-size core *can* learn an older cue under F1 / F2 when a target needs it (probe
targets). It did not establish this for the real experience (PS §7.5). I find the real experience unchanged: the
live run's predictions do not use the context. Together with §2.1, the redirection's first bottleneck ("CAM's
experiential intelligence appears largely insensitive to the actual semantic content of its experiences") is
**still present at the milestone** in the default runtime. F3, a content-dependent target, is not active
(`history_cpc` off).

### 2.3 F1 in the live checkpoint (`repro/g4core/f1_projection_check.py`, `out/f1_projection_attempt4.json`)

* I built the experiential net from the configuration's seed on CPU and compared it with `ckpt_00000093`:
  * `tokenizer.sem_proj.{0,1}.weight` are **bit-identical** to their initialisation;
  * every other group moved, by 0.02 % (name buckets) to 3.3 % (core blocks) relative.
* So F1 is active and did not stall learning elsewhere, and attempt 4 started from a fresh agent.
* The implementation (`nn/tokens.py:222-226`) applies `F.linear` with detached weights, so gradients still reach the
  embeddings and the LoRA adapters. `tests/nn/test_ps_context.py` passes.

### 2.4 The latent bridge (`repro/g4core/bridge_magnitude.py` on CPU; GPU holds 1 and 2: `live_probe.py`, `bridge_control.py`)

* **Weights.** `xattn.*.out.weight` moved from 0 to Frobenius norm 0.0138-0.0144 per hooked layer (max |w| 3.8e-5).
  All 72 LoRA B tensors are non-zero (max norm 0.0091).
* **CPU proxy.** With standardised hidden states and random beliefs, the bridge's injected residual is 1.6e-3 to
  6.3e-2 per token, or 3e-6 to 1.5e-4 of the hooked layers' hidden-state norm. The belief-dependent part is 1e-6 to
  3.4e-5.
* **Real model, prior of a decision's recorded candidates**, read with that decision's belief against another
  decision's belief (10 decisions; prompt rebuilt from the decision's operations and newest items):
  * max abs. change 0.23-0.99 nats per candidate (median 0.56);
  * TV of softmax(prior) 0.0006-0.086 (median 0.0036);
  * argmax changed in 1 of 10 decisions;
  * against no latent: 0.36-1.48 nats.
* **Control (GPU hold 2).** Same 10 decisions, same rebuilt prompts (`out/bridge_control_attempt4.json`):

  | comparison | max abs. change per candidate (nats), median (max) | TV of softmax(prior), median (max) | argmax changed |
  |---|---|---|---|
  | own belief, scored twice | 0.000 (0.000) | 0 (0) | 0 / 10 |
  | bridge output weights zeroed vs no latent | 0.000 (0.000) | 0 (0) | 0 / 10 |
  | own belief vs own belief + 1e-3 relative noise | 0.53 (1.16) | 0.012 (0.065) | 1 / 10 |
  | own belief vs another decision's belief (1-30 % apart) | 0.56 (0.99) | 0.0036 (0.086) | 1 / 10 |
  | own belief vs no latent (= vs zeroed output weights) | 0.72 (1.48) | 0.0077 (0.067) | 0 / 10 |

  A smooth, learned dependence would make the 1e-3 perturbation's effect about 10-300x smaller than that of a
  1-30 % different belief. The two are the same size, so the belief-dependence of the prior is bf16 rounding noise
  triggered by any change of the bridge's tiny injection. It carries no information from b. CB's own prior check found
  the same scale of bf16 noise between the cached and the full forward (0.42-0.84 nats, `docs/evidence/CB/prior_check.json`).

## 3. Re-check of D-IMP1, D-IMP2, D-IMP3 (G3_core.md §2.2, fixes in 19579a4 / 64e2686 / 5eb7ad9)

| defect | what I ran on 2f55078 | result |
|---|---|---|
| D-IMP1 (paired ablation not paired) | `analyse_imp_b2_pairing.py` (G3-core's) on IMP's B4 raw rows (`docs/evidence/IMP/g3/ablation_B4_paired_raw.tar.xz`) and `test_imp_g3.py::test_paired_runs_are_identical_until_imagination_can_act` | **fixed**. At decision 0 all 10 pairs have bit-identical inputs (max difference 0.0 in one-step values and imagined continuations), and 0 of 10 executed actions differ (expected 0.44 if only imagination acted). The test passes (`out/imp_b4_pairing_decision0_g4.txt`). |
| D-IMP2 (content target moves with LoRA) | read `predict/content.py:79-112` (adapters at scale 0 for the call, cached by text; standardisation statistics from build time, `backbone.py:577-603`); G3-core's probe; **my variant with a fresh `ContentTarget` after each adapter step** (`probe_imp_content_target_fresh.py`) | **fixed**. Target change 0.0 / 0.0 for adapter steps 1e-3 / 1e-2, while the adapted embedding moves 2.4 % / 23.2 %. Note: G3-core's probe reuses one instance whose text cache returns the first values whatever the adapters do, so IMP's `probe_imp_content_target_after.json` (0.0 / 0.0) does not by itself show the fix. The regression test does use a fresh instance and is valid. |
| D-IMP3 (overlapping windows) | read `policy.py:710-777` (`obs_weight = 1/(h+1)`, also on load); G3-core's `probe_imp_overlapping_windows.py`, 200 reps | **fixed, conservatively**. At h = 4 with AR 0.9 and overlapping windows, 0.5 % of runs exclude 0 and 0.5 % are confidently positive (before the fix: 18 % / 9.5 %). The empirical / posterior sd is 0.57, and every configuration is now at or below 0.69, i.e. over-wide (iid at h = 4: 0.30-0.33). Evidence for imagination therefore accumulates about (h + 1) times more slowly than for an exact correction. This is a cost, not a validity defect. |

IMP's own tests pass on my copy: `test_imp_g3.py`, `test_imp_agent.py`, `test_imp_planning.py`, `test_imp_content.py`.
The fixes concern rule `thompson_policy`. Under the configured `backbone_prior`, imagination reaches decisions only
through CAM's weight-0 residual, so in the default runtime it has **no causal influence** (§1.2). It is still
computed for every candidate of every decision.

## 4. Autonomous exploration and strategy (AE-02, AE-03, AE-08), from attempt 4 and CB.md §8-9

* **AE-02, revising the approach.**
  * The run made 56 identical repeats in 92 decisions (36 distinct actions). The longest identical run was 5.
  * The operation mix was the same in each third: `modify_guild` / `create_channel` / reads, with 9 / 6 / 10
    refusals.
  * After a refused action, the next action was the same operation and was refused again 8 of 25 times.
  * The novelty factor changed the argmax in 12 of 86 decisions, which is local anti-repetition and not a change of
    approach.
  * The prediction-error change detector flagged `changed_conditions` twice, and nothing reads it in the selection.
  * CB2 (§9.3, 3 paired seeds) found no effect of showing the generator its own outcome evidence.
  * Every full-size measurement shows the capability absent.
* **AE-03, self-directed learning end to end.**
  * The loop runs end to end: 91 fast, 49 frequent and 3 slow updates. Weights moved (§2.3) and 6 experiments were
    registered.
  * What it learned is not measurable as improvement:
    * prediction skill did not rise (§2.1);
    * beliefs ignore the context (§2.2);
    * the experiments compare tied predictions on a constant metric and never conclude (§1.2);
    * C / C′ in CB.md §4.4 and §8 show no gain after experience.
* **AE-08, obstacles.**
  * `obstacles.jsonl` holds 30 distinct obstacles (136 revisions): 24 resource-limit, 4 missing-permission, 2
    invalid-argument.
  * Each has Dirichlet explanations, the 15-16 alternatives on offer, the chosen alternative and learning-update ids.
  * `strategy_changed` is true for 22 of 30, but it means only that the next decision's operation differed
    (`runtime/obstacles.py:84`).
  * The rate-limit obstacle was not resolved. In 12 of 24 resource-limit obstacles the chosen alternative was refused
    by the same limit, and the run made 21 writes inside a stated retry-after window (README).
  * Nothing learned had a say in the response (§1.2).

## 5. Defects

| id | severity | where | finding | reproduce |
|---|---|---|---|---|
| D-G4C-1 | **moderate** | `agent.py:2284-2287` with `AgentSettings.experiment_rate` 0.1 / `experiment_min_flip` 0.2 (`agent.py:91-92`) not set in `configs/cam_live.yaml`; `policy.py:1179-1209`; claims at `policy.py:31-33` and CB.md §2, §4.3, §5; `tests/integration/test_cb_loop.py:48-49` skips such decisions ("a randomised experiment decision") | Under `backbone_prior` the randomised-experiment branch bypasses the backbone prior and the verified-evidence gate. CAM's uncalibrated world model picks both arms, and the trigger is satisfied by tied predictions (flip ~ 0.5). Live: 6 of 92 decisions, all walker arms, with chosen backbone prior probabilities of 4e-23 to 0.13; they produced 5 of the run's 6 blank-tab browser actions. CB runs (gpu, ev, pl): 47 of 511. "An untrained or poorly trained controller therefore has no say" and "Bp's choices are the backbone's preference ... plus the novelty factor" are false as stated. The experiments are also uninformative by construction: 1 unit each, the objective metric constant at 0, no conclusion. The redirection (§2) asks that a poorly trained controller not override the competent prior; this path does so in 6-9 % of decisions. | `python -I repro/g4core/decision_share.py <attempt-4 run dir>`; `python -I repro/g4core/cb_rules.py runs/cam_live/cb` |
| D-G4C-2 | **high (scientific; not a code defect)** | world model + experiential core at full size, default configuration | In the live run the prospective execution predictions have no skill (AUC 0.43; Brier above the base rate; slope <= 0), and they did not improve over 97 supervised outcomes, while a one-line history rule reaches AUC 0.83. Beliefs barely depend on the context (5.1e-4 relative; NLL change -4e-5 nats when everything but the newest 3 items is dropped). F1 / F2 do not change this in the real experience. The redirection's §8 criterion "meaningfully incorporates historical experiences into its internal predictions" is **not met**. | `exec_prediction_skill.py <run>`; `registry_score.py <copy of learner/prediction_registry.jsonl>`; `live_probe.py` (GPU, see header) |
| D-G4C-3 | low-moderate | `tests/integration/test_agent_runtime.py:227-250` (NA-06's only acceptance test) | The test measures the trainable policy's distribution (`HeldOutProbe`) under the test configuration's rule (`AgentSettings` default `thompson_policy`). Under the configured `backbone_prior` that distribution only ranks slots that received 0.8 % of the mass in attempt 4. The test therefore cannot detect that the default runtime's decisions do not depend on the experiential weights, and passes regardless. | read the test; `decision_share.py` |
| D-G4C-4 | low | `docs/verification/repro/g3core/probe_imp_content_target.py:36-48` (G3-core's probe) and IMP's `probe_imp_content_target_after.json` | The probe reuses one `ContentTarget`, whose text cache makes "target unchanged" hold whatever the adapters do. The fix is real (fresh-instance variant: 0.0 while the adapted embedding moves 23 %), but the cited "after" evidence does not show it. | `python repro/g4core/probe_imp_content_target_fresh.py --out O.json` |
| D-G4C-5 | low | `predict/predictor.py:800-802` before `:821` | Unobserved outcomes are skipped as `not_matured` before `classify_error`, so the runtime never assigns the "missing observation" attribution of PI-11 (it exists in `classify_error` and its test). In the live run, 340 misses were attributed (`within_noise` 323, `model_wrong` 8, `model_uncertain` 7, `changed_conditions` 2), and the missing ones appear only as skip counts. | `learning_updates.jsonl` notes of the 91 fast updates |
| D-G4C-6 | low | `runtime/obstacles.py:84` | `strategy_changed` = "the next decision's operation differs". It is true for 22 of 30 live obstacles while the rate-limit obstacle persisted. It is a weak proxy and should not be read as obstacle resolution (AE-08). | `obstacles.jsonl` |
| D-G4C-7 | low-moderate | `agent.py:1524` (`action_prior_scores(..., latent=b)`), `agent.py:1497` (`propose(..., latent=b)`), `nn/backbone.py:216-247` (bridge added to bf16 hidden states) | At attempt 4's trained bridge weights the belief reaches the backbone's prior and generation only as bf16 rounding noise. A 1e-3 relative perturbation of b changes the prior as much (median 0.53 nats, TV 0.012) as another decision's belief (0.56 nats, TV 0.004); the scorer is deterministic, and zeroed output weights reproduce the no-latent prior exactly. The default decision rule therefore carries ~0.5 nats per candidate of information-free, belief-triggered noise (argmax changed in 1 of 10). NA-12's "conditioning from CAM's latent state" is not informative at the only real weights ever trained. Fix directions, not mine: score without the latent until the bridge's measured effect exceeds the bf16 floor, or compute the injection and the following residual add in float32. | `bridge_control.py` (GPU, see header; `out/bridge_control_attempt4.json`) |

No hardcoded strategy, tool-specific penalty or task knowledge was found in the decision path I read: `backbone_prior`,
the novelty factor, `_offer`, `propose_experiment` and the planner.

## 6. Verdicts (`docs/verification/verdicts_g4core.json`, commit 2f55078, supersedes all)

| status | ids |
|---|---|
| verified | NA-01, NA-02, NA-04, NA-08, NA-09, NA-10, NA-11, PI-02, PI-03, PI-04, PI-05, PI-06, PI-08, PI-09, PI-10, PI-11, SE-01, SE-02, SE-03, SE-04, SE-05, AE-01, AE-04, AE-05 |
| partial | NA-05, NA-06, NA-12, PI-01, PI-07, SE-06, AE-03, AE-06, AE-07, AE-08 |
| failed | AE-02 |

"verified" means the mechanism the title names holds at 2f55078: its acceptance tests re-run and pass, it is on the
runtime path, and the live records show it operating. It does **not** mean that the mechanism improves behaviour.
None of the capabilities in this lens shows measured improvement at full size (§7). Notes per id are in the JSON.

## 7. The four evidence levels (amendment item 8)

| capability (ids) | (a) correctness | (b) runtime integration | (c) causal influence on behaviour | (d) measured improvement |
|---|---|---|---|---|
| backbone prior + evidence-gated CAM residual (`backbone_prior`; NA-06) | holds: `test_cb_prior.py` and `test_cb_loop.py` pass; w = 0 gives the floored softmax of the prior, recomputed from the records (share TV <= 2e-16) | default (`configs/cam_live.yaml`); 86 / 92 live decisions | the backbone's preference decides (77 / 92 backbone-written); CAM's residual weight is **0 in every live and CB decision**; it cannot open while verified progress is constant | CB: SW in 1 decision vs 3-5 (one seed per round), 0 operator requests; live: no research, 56 / 92 identical repeats |
| CAM's experiential network in decisions (NA-06, NA-12) | policy / world / bridge tests pass | on path: slot ranking, prompt tool order, bridge, experiments | experiments 6 / 92 (ungated, D-G4C-1); policy-ranked slots 0.8 % of the mass and 0 chosen; bridge prior moves ~0.5 nats, but as much under a 1e-3 perturbation of b as under another decision's b: bf16 noise, not conditioning (D-G4C-7); residual 0 | none |
| self-generated experiments (AE-01, AE-03, PI-08) | arms recomputed exactly; registration before assignment | default rate 0.1 | 6.5 % of live actions, 9.2 % of CB decisions, against the backbone's preference | none: 1 unit each, constant metric, 0 conclusions |
| action-conditioned prediction, supervision, calibration (PI-01..06, SE-04) | tests pass; registry chain and prospective order verified on live data | every candidate predicted; 381 resolutions | only through the weight-0 residual and the experiments | **none**: live AUC 0.43, slope <= 0, no improvement between halves (history rule 0.83) |
| imagination / planner (PI-07, PI-10) | D-IMP1-3 fixes hold; imagined values refused by every outcome API | planner runs every decision (horizon 1 -> 2) | **none in the default runtime** (only inside the weight-0 residual); under `thompson_policy` share TV 0.056 (paired debug B4) | none (IMP B4 +0.019, CI -0.052 to 0.097) |
| experience-sensitive latent representations, F1 / F2 (NA-05) | F1 correct; projection bit-identical in the live checkpoint | default | beliefs move 5.1e-4 when a record's items are removed; NLL -4e-5 nats without the context | **not established** in real experience (probe targets only, PS §7) |
| success estimation (SE-01..03, SE-05) | tests pass | on path | none observed (live P(success) 0.496-0.501, candidate spread 0.002) | none |
| outcome novelty / revision (AE-02) | `test_cb_loop.py` passes | default, in every prior | argmax changed in 12 / 86, TV 0.079 | none: repeats 56 / 92, the same mix in every third, CB2 evidence no effect |
| obstacle records (AE-08) | records complete | runtime `obstacles.py` | next operation differs in 22 / 30 (proxy) | none: rate limit unresolved, 12 / 24 alternatives refused by the same limit |

## 8. Tests executed (my copy of 2f55078, CPU unless marked)

| run | result |
|---|---|
| the 179 tests named by my 35 requirements (`junit/G4core_named_2f55078.xml`) | 265 collected: **241 passed, 0 failed, 24 skipped** (15 `-m gpu`, 9 `-m slow`), 1,476 s |
| the 9 slow ones, `-m slow` | **9 passed** (723 s) |
| `tests/predict/test_imp_g3.py`, `tests/predict/test_cb_prior.py` | 14 passed, 1 skipped (gpu) |
| `tests/integration/test_cb_loop.py`, `tests/nn/test_ps_context.py`, `tests/predict/test_imp_{agent,planning,content}.py` | 29 passed |
| G3-core probes on 2f55078: overlapping windows (200 reps), content target (as written + fresh variant), B4 pairing | §3 |
| GPU hold 1: `live_probe.py` (context sensitivity + bridge) on attempt 4's checkpoint copy | 86 s in the lock (731 s waiting) |
| GPU hold 2: `bridge_control.py` | 97 s in the lock |

The 15 gpu-marked named tests (real Qwen3-4B: parameter counts, embeddings, bridge no-op at init, adapter gradients,
fp32 finite differences, real-configuration predictor and proposer, the real slow adapter update) were not run by me.
They are in the milestone's marked suite (`scratchpad/M/milestone_2f55078/MILESTONE_marked_2f55078.xml`). It had not started when this report was committed: the default suite was at 59 % at 02:45 UTC, and the marked suite runs after it.
For NA-01 / NA-02 / NA-04 / NA-09 the live checkpoint supplies the real-configuration facts independently:

* the manifest's arch signature is Qwen/Qwen3-4B at the pinned revision, 36 layers, bf16;
* the group counts are exactly the claimed experiential 50,953,773, adapters 16,713,856, heads 6,339,785 and reward
  949,121 (total 74,956,535);
* the LoRA B and bridge weights moved from zero.

## 9. Not checked / limits

* One live run (attempt 4, 92 decisions) and CB's runs. Every difference I quote is one sample path, not a
  significance claim.
* The effect of the policy-ordered tool list in the proposer prompt was not measured.
* The bridge measurement uses a rebuilt prompt, because the decision's real prompt is not recorded: it gives the size
  of the effect, not the decision's exact prior.
* The context measurement is G3-act's metric on 40 records, with one checkpoint and one seed.
* AE-06 / AE-07 were judged from the code, the tests and the owners' evidence; I ran no multi-actor or shadow run.
