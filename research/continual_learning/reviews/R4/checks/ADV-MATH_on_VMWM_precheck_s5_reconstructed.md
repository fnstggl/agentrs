## 5. Pre-registered predictions (written before any check touches a benchmark family)

### 5.0 Protocol for every prediction

- **Evaluation.**
  - Through `clr.evalx` (separate learner process; mixed-context randomised queries; purity probe; kill-restart).
  - Families from `clr.bench`, with presets as named.
  - Final runs on **5 sealed seeds**. Hyper-parameters are fixed on dev seeds {0, 1, 2} and tuning seed 100, as
    **one configuration shared by all families** (no per-family noise prior).
- **Statistics.** Mean and 95% t-interval over seeds. Comparisons against baselines are **paired by seed**.
- **Decision rule.**
  - A prediction is **supported** when the point estimate meets it *and* the paired difference against the named
    baseline has a 95% CI on the predicted side.
  - It is **refuted** when the row's refutation clause holds. These usually concern the upper end of the CI.
  - Otherwise it is **inconclusive**.
- **Named baselines** (all at matched interactions; all model-based agents at identical planning budgets in model
  rows; persistent bytes reported for everyone):
  - **B-MLP**: monolithic MLP + reservoir replay. Supervised families use `clr.neural_replay.Replay` (128-128,
    buffer 1,000), as calibrated by BENCH. RL uses `clr.planning.MLPLearner` with a reservoir + CEM.
  - **B-MLP-H**: B-MLP with the input augmented by the last k = 4 public transitions the learner itself observed.
    This is the history-conditioned comparator R2-ROUTE asked for.
  - **B-RIDGE**: cumulative RF ridge (`clr.analytic.AnalyticLearner`, 512 ReLU RF, γ = 1).
  - **B-X3**: X3 VFML **end-to-end without windows**. X3's code is used read-only; predictions come from the online
    active versions (`current` mode) or from `identify()` on the query's own cue and embedded history only
    (`independent` mode); no evaluator window.
  - **B-OA**: LosseFTL + the same CEM (E-B10).
  - **B-FQI**: model-free `clr.planning.FQIAgent` (E-B10; compute reported).
  - **ORACLE-CTX**: VMWM with true version ids, a labelled diagnostic and never a baseline to beat.
- **Baseline numbers** quoted below are BENCH dev-seed calibration values
  (`results/bench_calibration/CALIBRATION.md`; [EMP-ours: BENCH], dev seeds, n = 3). They locate the thresholds; the
  actual comparison is against baselines rerun on the same sealed seeds.
- Every [HYP] below is a pre-registered prediction about VMWM; none has been run.

### 5.1 E-B4 hidden recurring mechanisms (calib: K = 6 mechanisms, 3 slots, noisy cue σ = 0.2, 40 tasks) — §15 Level 2-3 (block layout public, identity hidden, cue observable)

| id | metric | VMWM prediction [HYP] | calibration (ridge / MLP+replay; ceiling) | refuted if |
|---|---|---|---|---|
| P-B4-1 | final mean sealed R² over `assign_*` | ≥ 0.80, and ≥ best baseline + 0.10 | 0.577 / 0.616; Bayes 0.899 | upper CI < 0.70, or the paired difference CI vs the best baseline lies below +0.10 |
| P-B4-2 | `novel_*` (unseen compositions of trained (slot, mechanism) pairs), zero-shot | ≥ 0.75 | 0.069 / 0.067 | < 0.50 |
| P-B4-3 | `novelslot_*` (a mechanism in a slot where it was never trained), zero-shot | ≥ 0.60; B-X3 ≤ 0.10 (no cross-slot sharing) | −0.259 / −0.214 | < 0.30 |
| P-B4-4 | templates; ARI of (slot, task) → template vs the truth | 6 ≤ templates ≤ 9; ARI ≥ 0.80; slope ≤ 0.02 templates/task once all K were seen | — | templates > 12 or ARI < 0.60 |
| P-B4-5 | §11 C forgetting on `assign_*` (mean / worst) | ≤ 0.01 / ≤ 0.05 | 0.078 / 0.305; 0.085 / 0.395 | mean > 0.03 |
| P-B4-6 | per-slot query routing accuracy (single cue) | ≥ 0.93 (Bayes single-cue ≈ 0.95) | — | < 0.88 |
| P-B4-7 | `no_cue` control | not significantly above Bayes (−0.002) | −0.172 / −0.208 | significantly above Bayes ⇒ leak flag |
| P-B4-8 | `hard_cue` (σ = 0.35, Bayes routing ≈ 0.76) | ≥ Bayes ceiling − 0.10 | — | < Bayes ceiling − 0.20 |

### 5.2 E-B5 contextual conflict, by level

| id | level (§15 analogue) | VMWM [HYP] | calibration (ridge / MLP; Bayes) | refuted if |
|---|---|---|---|---|
| P-B5-1 | observable (L2-3) | ≥ 0.98; **no advantage claimed** | 0.983 / 0.984; 0.997 | < 0.95 |
| P-B5-2 | noisy (L3) | ≥ 0.93 | 0.872 / 0.861; 0.957 | < 0.89 |
| P-B5-3 | missing (L4) | ≥ 0.53 | 0.500 / 0.480; 0.573 | < 0.48 |
| P-B5-4 | history (L4: regime only from action-outcome evidence) | ≥ 0.85; `switch` split ≥ max(baselines) + 0.30 and not above Bayes_switch | 0.317 / 0.457; 0.996; switch −0.279 / −0.517 | < 0.65, or switch < max(baselines) + 0.10 |
| P-B5-5 | indistinguishable (control, Thm R1) | within 0.05 of Bayes (0.229), not significantly above it | 0.216 / 0.205; 0.229 | significantly above Bayes (leak) or < Bayes − 0.10 |
| P-B5-6 | version-posterior ECE vs the evaluator's regime | ≤ 0.05 (noisy), ≤ 0.10 (history) | — | > 0.15 |

### 5.3 E-B6 revision and recurrence (A→B→C→A→B, silent switches, prequential) — §15 Level 4-5 without delay

| id | metric | VMWM [HYP] | calibration (ridge / MLP) | refuted if |
|---|---|---|---|---|
| P-B6-1 | current-regime final R² (calib) | ≥ 0.90 | 0.234 / 0.730 | < 0.80 |
| P-B6-2 | savings = 1 − preq_mse_recurrence / preq_mse_first_appearance | ≥ 0.80; within 0.05 of B-X3 or above it (X3 is strong at exact recurrence: no superiority claimed) | 0.308 / 0.033 | < 0.60 |
| P-B6-3 | `final_on_same_regime_old_phases` | ≥ 0.90 | 0.212 / 0.723 | < 0.80 |
| P-B6-4 | versions per channel (truth 3); ARI | exactly 3 in ≥ 4/5 seeds, ≤ 4 in all; ARI ≥ 0.90; versions ≤ B-X3's versions | — | > 5 in any seed or ARI < 0.75 |
| P-B6-5 | re-identification latency after a recurrence | median ≤ 1 event (16 samples) | — | median > 3 events |
| P-B6-6 | `sparse` preset: unchanged channels | 1 version in ≥ 4/5 seeds; retention ≥ 0.95 | ridge 0.734, MLP 0.898 overall | unchanged channel spawns in ≥ 3/5 seeds |
| P-B6-7 | `long` preset (12 phases): plasticity | savings at the last recurrence ≥ savings at the first − 0.05; versions ≤ 4 per channel | — | savings drop > 0.15 |

### 5.4 E-B9 novel causal compositions, sealed evaluation worlds (calib: noisy codes) — §15 Level 3 (codes) / Level 4 (`no_context`)

| id | metric | VMWM [HYP] | calibration (ridge / MLP) | refuted if |
|---|---|---|---|---|
| P-B9-1 | `novel_zero_shot` (sealed pool) | ≥ 0.70 | 0.263 / 0.315 | < 0.50 |
| P-B9-2 | `novel_dev_zero_shot` | ≥ 0.70 | 0.331 / 0.357 | < 0.50 |
| P-B9-3 | `novelslot_zero_shot`; separately on the untrained-pair variable | ≥ 0.45 overall; ≥ 0.30 on that variable **when an alignment anchor exists** (diagnostic reported, §1.6) | 0.189 / 0.245 | overall < best baseline + 0.10 |
| P-B9-4 | few-shot (k_shot = 2): cumulative vs fresh VMWM | cumulative ≥ 0.85 and ≥ fresh + 0.10 (positive transfer) | ridge 0.419 vs fresh 0.841 (negative transfer); MLP 0.634 vs 0.177 | cumulative < fresh |
| P-B9-5 | `unseen_region` (held-out state shell) | ≥ 0.65; **not** claimed better than the baselines (RFF extrapolation) | 0.754 / 0.787 | < 0.55 |
| P-B9-6 | `codes` preset (exact codes) novel zero-shot / `no_context` preset | ≥ 0.85 / zero-shot ≤ 0.45 (no information), few-shot ≥ 0.70 | — | codes < 0.75 |
| P-B9-O | `observational` preset (behaviour policy on observed state, no hidden variable: S4 holds) | novel zero-shot ≥ 0.9 × VMWM on `iid` (G7(a)) | — | < 0.8 × iid |
| P-B9-7 | templates vs library size M = 8 | ≤ 12 templates; ARI ≥ 0.8 | — | > 16 |

### 5.5 E-B10 continual RL — **levels 1-5 reported separately**

Offline transition proxy (sealed R² of the one-step delta; oracle = full hidden state):

| id | level | VMWM [HYP] | ridge / MLP; oracle | refuted if |
|---|---|---|---|---|
| P-B10-1 | L1 (parents and ids given: PRIVILEGED diagnostic) | ≥ 0.95 | 0.859 / 0.893; 0.996 | < 0.92 |
| P-B10-2 | L2 (parents given, no context, history 1) | ≥ 0.75 | 0.382 / 0.313; 0.996 | < 0.55 |
| P-B10-3 | L3 (unknown parents, codes) | ≥ 0.92 | 0.858 / 0.868; 0.996 | < 0.88 |
| P-B10-4 | L4 (hidden confounders, obs noise, noisy codes, history 1) | ≥ 0.75 | 0.582 / 0.598; 0.954 | < 0.65 |
| P-B10-5 | L5 (delay 1, noise 0.08, confounders, no context, history 2, sparse shifts) | ≥ 0.68 | 0.559 / 0.504; 0.902 | < 0.60 |
| P-B10-E | parent recovery and edge labels | edge AUROC ≥ 0.90 (L3), ≥ 0.80 (L4, L5); ≤ 10% of spurious edges labelled causal; with the p_do = 0.2 do-data, confounded children's true edges do-identified | — | > 25% of spurious edges labelled causal |
| P-B10-V | versions per variable vs distinct mechanisms visited | ≤ 1.5× at L2-L5 | — | > 2× |

Interactive continual control (normalised return; every model-based agent uses CEM pop 80, H 8, iters 3 = 1,920
model rows per decision and environment; matched interactions):

| id | level | VMWM final / unseen objectives [HYP] | smoke calibration ridgewm (1 seed) | refuted if |
|---|---|---|---|---|
| P-B10-6 | L1 | ≥ 0.80 / ≥ 0.80 | 0.704 / 0.786 | final < 0.70 |
| P-B10-7 | L2 | ≥ 0.65 / ≥ 0.65 | — | < 0.50 |
| P-B10-8 | L3 | ≥ 0.78 / ≥ 0.80 | 0.664 / 0.768 | < 0.68 |
| P-B10-9 | L4 | ≥ 0.55 / ≥ 0.55 | — | < 0.40 |
| P-B10-10 | L5 | ≥ 0.30 / ≥ 0.40 | 0.050 / 0.302 | < 0.15 |
| P-B10-11 | vs baselines | ≥ best of {ridgewm, B-MLP, B-OA, B-X3} + 0.08 at each of L3, L4, L5 (paired over tasks × seeds); vs B-FQI on unseen objectives ≥ +0.30 (FQI zero-shot ≤ 0.35); forgetting mean ≤ 0.03 at every level | — | VMWM ≤ the best baseline at 2 of L3-L5 |
| P-B10-R | online all-variable routing accuracy 0-5 steps after a variant change (from `diagnostics()`, scored by the evaluator) | ≥ 0.60 (X3 on MechWorld: 0.44 [EMP-ours: R2-ROUTE]) | — | < 0.45 |
| P-B10-P | separated metrics (§22): planning-given-model gap = return(true model, same planner) − return(VMWM model) | ≤ 0.15 at L3; ablating the particles (MAP, P = 1) loses ≥ 0.03 at L4-L5 | — | ablation gains ≥ 0.03 at both L4 and L5 |

### 5.6 Other families (where relevant)

| id | family | VMWM [HYP] | calibration | refuted if |
|---|---|---|---|---|
| P-B8-1 | E-B8 h100/h1000/h10000: the single output is a stationary f(x, e), so **every spawn is false** (a long-horizon false-spawn null under misspecification) | ≤ 2 versions at every horizon; false spawns ≤ 1 per 10^4 steps | — | > 5 versions at h10000 |
| P-B8-2 | E-B8 acquisition | acq_late ≥ ridge (h1000 0.751, h10000 0.551) and ≥ MLP − 0.10 (0.874, 0.910); acq_new_mech ≥ 0.55 | as left | acq_late < ridge |
| P-B1-1 | E-B1 compatible stream | 1 version in ≥ 4/5 seeds (≤ 2 in all); final within 0.03 of B-RIDGE on the same features; late low-energy directions **not** improved (no claim) | ridge 0.735 | ≥ 3 versions in any seed |
| P-B2-1 | E-B2 random associations | ≤ 3 versions (memorisation must not fragment); recall ≤ B-RIDGE at equal bytes + 0.02 (no advantage claimed) | ridge 0.605 | > 10 versions |
| P-B3-1 | E-B3 | within ±0.05 of B-RIDGE on every split (not targeted) | ridge 0.934 → 0.457 | — |
| P-B7-1 | E-B7 feature expansion (calib, zero) | phase-1 final ≥ 0.85 (copy-on-write + support routing); phase-2 final ≥ 0.75 (feature growth) | ridge −0.442 / 0.805; MLP −0.852 / 0.715 | phase-1 final < 0.60 |
| P-B7-2 | E-B7 `overlap` (Case 2) | exact backfill beats a zero-fill ablation on phase-1 retention by ≥ 0.05 | — | zero-fill ≥ exact |
| P-B11-1 | E-B11 kill-restart | 100% of rows bitwise equal, filter state included (pinned environment) | ridge/MLP bitwise | any non-bitwise row without an environment change |
| P-B12-1 | E-B12 (base E-B4, strict bytes, mode C) | ≥ 0.75 at 1 MiB and 4 MiB; ≥ MLP at 256 KiB; **below** MLP at ≤ 64 KiB | MLP 0.633 / 0.660 / 0.532 / 0.444 / 0.154 | < MLP at 1 MiB |
| P-S-1 | scaling (synthetic clr.worlds families, J = 6, 12, 24, 48; well-specified, no change) | per-step cost slope ≤ J^1.3; per-version persistent bytes independent of J; 0 false spawns in ≥ 90% of variables over 3,000 steps | X3 J^2.6 | slope > J^2 |
| P-R-1 | R2-ROUTE's indistinguishable construction (versions coinciding on s0 ≤ 0.1; window confined to s0 ∈ [−1, 0]) | mean posterior on the wrong version ≤ 0.70 at n = 200 (X3: 0.99); ECE ≤ 0.10 | — | ≥ 0.90 |

### 5.7 Directive §29 levels targeted

| level | targeted? | how / where | expected verdict |
|---|---|---|---|
| 1 protected computation | **partially, cheaply**: sealed templates only | closure digests + copy-on-write, evaluator-recomputed (`integrity_manifest`) | pass for sealed templates; routing state explicitly out of scope (RI Cor R1.2) |
| 2 numerical cumulative learning | **yes** | G1: weighted NIG = batch weighted NIG; exact backfill = training from the start on the expanded stack (tolerance, float64) | pass within declared tolerance |
| 3 behavioural continual learning | **conditional** | E-B4 / E-B6 / E-B9 on routing-identifiable streams: mean old-capability degradation ≤ 0.005 and worst ≤ 0.02 *measured where the evaluator's information bound permits* | likely pass on E-B6 recurring regimes and E-B4 `assign_*`; fails by necessity on indistinguishable regimes |
| 4 cumulative intelligence | **primary** | E-B4 novel / novel-slot, E-B9 novel + few-shot, E-B10 unseen objectives, against strong matched baselines | the main claim |
| 5 efficient lifelong learning | **primary** | templates track mechanisms (ARI, slope per task); all state counted incl. log; E-B8 null growth | main claim; mode-A log is O(N) and reported |
| 6 CAM decision usefulness | later (§7) | Stage C on camrehab | — |
| 7 long-horizon integrity | yes | E-B11 restart bitwise + continued learning; E-B8 h10000 | pass expected |

### 5.8 Synthetic change-detection suite (CD-SUITE) — the feasibility check

This suite uses the well-specified generator of `reviews/R2/checks/R2-CAUSAL_on_X3_change_detection.py` (X3's
feature bank, J = 4, σ = 0.05, matched prior; only variable 0 manipulated) and the **identical random streams**.
X3-FML numbers from that check are the comparator [EMP-ours: R2-CAUSAL]. It is not a benchmark family. Predictions
for VMWM's change core (C2 only: filter + reliability + drift + contamination + candidate spawn test; no templates,
no feature growth, no sleep):

| id | scenario | VMWM core [HYP] | X3 FML (R2-CAUSAL, 3 seeds) |
|---|---|---|---|
| P-CD-1 | heavy tail (t₃, same variance) | 1 version in 3/3 seeds | 1, 1, 1 |
| P-CD-2 | noise σ × 3 for 1,000 steps, mechanism unchanged | no spawn in ≥ 2/3 seeds | 2, 2, 2 (spawn in 3/3) |
| P-CD-3 | drift A → B over 500 steps | ≤ 2 versions; NMSE during drift ≤ 1.5 × ForgetRidge | 5, 4, 4; 0.09-0.14 vs 0.02-0.05 |
| P-CD-4 | drift over 2,000 steps | ≤ 2 versions; NMSE ≤ 1.5 × ForgetRidge | 5, 3, 5; 0.03-0.06 vs 0.003-0.007 |
| P-CD-5 | abrupt A → B → A | 2 versions; detection delay to B ≤ 5 steps; back to A ≤ 2 steps | 2, 2, 2; 2 and 1 steps |
| P-CD-6 | misspecified never-changing world (tanh mean of the true parents) | ≤ 1 spawn and ≤ 20 switches per 3,000 steps | measured in the same check |

---------------------------------------------------------------------------------------------------------------------

