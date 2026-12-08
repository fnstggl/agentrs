# SYN-WILD — pre-registered predictions (written 2026-12-08 ~23:00 UTC, BEFORE any SYN-WILD check touched an E-B family)

Design: **CRISP** — Certified-Region, Interference-driven Split-or-Pool evidence learner (full description in
`DESIGN.md`, written after this file). Variants (the SYN-WILD ladder, `DESIGN.md` §6):

- **W0** pooled exact evidence over an evidence-selected shared family (no regions, no certificates) — the ablation that
  equals joint ridge on that family;
- **W1** W0 + region ledger + credible-band certificates (anchoring / pinning of the deployed weights), no growth;
- **W2** W1 + growth: local blocks whose gates are exactly zero on every historical region (Case 1, no archive), triggered
  by certificate interference or by misfit outside historical regions — **the core design**;
- **W3** W2 + per-region dormant reservoir statistics (exact in-region refinement without an archive);
- **W4** W3 + MDL consolidation (merge local blocks into the shared family when every certificate still holds);
- **W5** W4 + a learner-internal latent-cause coordinate (change-point run length / history summary) in the region space.

All numbers below are [HYP] until run. "ridge" / "replay" = the BENCH calibration learners (RF ridge D = 512 tuned λ;
MLP 128-128 + 1,000-sample reservoir replay), whose dev-seed values are in `results/bench_calibration/CALIBRATION.md`.

## A. Feasibility-check predictions (CRISP-0 = minimal W0/W1/W2 in `checks/crisp0.py`; dev seeds 0, 1, 2; the in-process
calibration harness `clr.bench.calibrate.run_episode`; no tuning: every hyper-parameter is fixed a priori below)

A-priori settings: κ = 4 (credible-band width in posterior standard deviations); band floor ε₀ = 0.01 · running RMS(y);
ridge prior ratio λ chosen by exact log marginal likelihood from {1e-4, 1e-2, 1, 100} on the pooled statistics; regions
by leader clustering with box score s(x) = max_i |x_i − c_i| / h_i, h from the creating batch (floor 0.05), join slack
1.5; 32 seeded audit points per region box; interference → anchoring with doubling weight (≤ 12 doublings) then pinning;
growth when, after the constrained solve, the batch's in-sample MSE > 4 σ̂² and ≥ 4 of its points lie outside every
historical region and every local gate; local block = 128 ReLU random features drawn exactly like the calibration
ridge's (W ~ N(0, 1/d), b ~ N(0, 0.25)) but centred at the gate centre; gate = the box of those points dilated by
50 % of its half-widths, minus every historical region. E-B7 shared family = the declared initial map (affine).
E-B3 shared family chosen by evidence between concat-ReLU-RF([x, e], D = 512) and tensor e ⊗ ReLU-RF(x) (128 + 1).

| id | family / preset | prediction | refuted if |
|---|---|---|---|
| A7.1 | E-B7 calib (zero), W2 | phase-1 forgetting_max ≤ 0.005 in every seed; **100 %** of phase-1 fresh inputs (dev_anchor ∪ sealed) give bitwise-identical predictions at the end of phase 1 and at the end of the run | any seed > 0.005, or any bitwise mismatch |
| A7.2 | E-B7 calib, W2 | phase2_final_mean ≥ 0.70 and shell_final ≥ 0.70 (seed mean) [ridge 0.805 / 0.807; replay 0.715 / 0.715] | either < 0.70 |
| A7.3 | E-B7 calib, W2 | 1 ≤ local blocks ≤ 24 per seed; 0 blocks at the end of phase 1; 0 raw training rows stored | outside the range, or a block during phase 1 |
| A7.4 | E-B7 overlap, W2 | phase-1 forgetting_max ≤ 0.005 every seed (bitwise as A7.1); phase2_final_mean ≥ 0.70 [ridge phase-1 final 0.061] | as A7.1 / A7.2 |
| A7.5 | E-B7 calib + overlap, W1 (no growth) | phase2_final_mean ≤ f0_ceiling_phase2 + 0.05 (the plasticity comes from growth, not from the certificate) | phase-2 above that |
| A7.6 | E-B7 calib, ridge D = 1,536 (λ = 10, bytes ≥ CRISP-0's) | phase-1 forgetting_max ≥ 0.2 (more pooled capacity does not remove the interference) | < 0.2 |
| A3.1 | E-B3 calib | exact log evidence prefers the tensor family over concat RF by > 10 nats at the end of the stream, 3/3 seeds | any seed not |
| A3.2 | E-B3 calib, W2 (tensor) | novel_zero_shot (seed mean) ≥ 0.61 [ridge 0.51, replay 0.40] | < 0.61 |
| A3.3 | E-B3 calib, W2 | forgetting_max ≤ 0.10 and forgetting_mean ≤ 0.02 [ridge 0.164 / 0.045] | either exceeded |
| A3.4 | E-B3 calib, W2 | **no fragmentation**: ≤ 1 local block per seed and ≤ 5 batches per seed in which a certificate forced anchoring | exceeded |
| A3.5 | E-B3 calib, W2 | dev_anchor final mean ≥ 0.867 (ridge) | below |
| A3.6 | E-B3 calib, W2 | ≥ 95 % of trained capabilities' dev_anchor inputs lie inside a certified region (empirical coverage) | < 95 % |
| A3.7 | E-B3 calib, W2 | mean (protected − dev_anchor) gap ≤ 0.03 [ridge 0.934 − 0.867 = 0.067] | > 0.03 |

**Pre-run amendment (~23:01 UTC, before the first check run at 23:04 UTC).** Working out the operator showed that a
region can be *bitwise* preserved only if every global (non-gated) block active on it is frozen: a non-zero change of an
affine block changes f on every full-dimensional box (the affine analogue of FORGETTING_THEORY Thm 2.8). The default
CRISP mode is therefore **banded** (|Δf| ≤ ε_k on the region; global blocks may move inside old credible bands) and the
bitwise grade belongs to the **sealed** mode (global blocks pinned permanently at the first certificate interference).
A7.1 and A7.4 are split accordingly; nothing else changes:
- A7.1-banded / A7.4-banded: phase-1 forgetting_max ≤ 0.005 every seed (no bitwise claim);
- A7.1-sealed / A7.4-sealed: phase-1 forgetting_max ≤ 0.005 every seed AND 100 % bitwise-identical predictions on
  phase-1 fresh inputs (dev_anchor ∪ sealed) between the end of phase 1 and the end of the run;
- A7.2 / A7.3 / A7.5 apply to both modes; A7.2 refuted if either mode is < 0.70.

## B. Design-level predictions for Round 5 (sealed seeds through `clr.evalx`; full design W2-W4 unless a variant is named;
matched experience; memory reported with E-B12 strict accounting)

| id | family | prediction (vs named baselines) | refutation criterion | §29 level |
|---|---|---|---|---|
| B1.1 | E-B1 calib | low_energy_final_mean ≥ 0.95 [ridge −0.32, replay −1.00]; ordinary ≥ 0.999; 0 local blocks. Not distinctive: follows from evidence-chosen λ on the affine family (minimum-norm LS does the same) | < 0.90, or any block | L2 |
| B2.1 | E-B2 calib | **no advantage**: at matched persistent bytes CRISP ≤ kNN-at-equal-bytes + 0.02 and its bytes grow ≥ N^0.8 with the number of facts (independent facts are incompressible, Fano) | CRISP > kNN + 0.05 at equal bytes (would signal leakage or a bug) | L5 (negative control) |
| B3.1 | E-B3 calib / full | novel_zero_shot ≥ ridge + 0.10; forgetting_max ≤ 0.10; protected − fresh gap ≤ 0.03; boundary ≥ ridge + 0.05; unseen_region: no claim (≥ ridge − 0.05) | any inequality fails on the sealed mean | L3, L4 |
| B3.2 | E-B3 | ≤ 1 local block per seed (compatible stream ⇒ pooling, not isolation) | more | L5 |
| B4.1 | E-B4 calib | with the slot-tied ψ(κ) ⊗ φ(x_j) family selected by evidence: novelslot_mean ≥ 0.40 [ridge −0.26, replay −0.21] and novel_comp_mean ≥ 0.40 [ridge 0.07] | either < 0.40 | L4 |
| B4.2 | E-B4 no_cue | no learner above Bayes (leak control) | CRISP above Bayes CI | control |
| B5.1 | E-B5 history | W2: within ±0.10 of cumulative ridge (no advantage; in-region conflicts are pooled = Bayes mixture); indistinguishable preset ≤ Bayes 0.229 + CI (RI §6.3 leak detector) | W2 > ridge + 0.10 (unexpected) or above Bayes on the control | — (declared non-target) |
| B6.1 | E-B6 calib | W2 current-regime score ≤ 0.40 (declared failure of the base design: pooled in-region evidence averages regimes); W5 recurrence savings ≥ 0.30 [ridge 0.31, replay 0.03] — low confidence | W2 > 0.40 (then the pooled-revision claim is wrong); W5 < 0.30 | L3 (W5 only) |
| B7.1 | E-B7 calib / overlap | phase-1 forgetting_max ≤ 0.005 (bitwise on fresh inputs); phase-2 ≥ 0.70 and ≥ ridge − 0.10; persistent bytes ≤ 4× ridge-512; **no archive** | any | L1, L3, L5 |
| B7.2 | E-B7 overlap | W3 lifts phase-1 above its phase-1 diagnostic by ≥ 0.02 (exact in-region refinement from dormant statistics) while keeping every other phase-1 certificate | < 0.02 | L3 (backward transfer) |
| B8.1 | E-B8 h1000 / h10000 | acq_new_mech ≥ 0.55 [ridge 0.48 / −0.05, replay 0.62 / 0.64]; acq_late ≥ 0.9 · acq_early; forgetting_mean ≤ 0.02 | any | L3, L5 |
| B8.2 | E-B8 | bytes(h10000) / bytes(h100) ≤ 1.1 (stationary global function ⇒ no growth with the number of shifts) and 0 local blocks | > 1.1 | L5 |
| B9.1 | E-B9 calib | novel_zero_shot ≥ 0.45 [ridge 0.26, replay 0.32]; few_shot_cumulative ≥ few_shot_fresh − 0.05 [ridge 0.42 vs 0.84: no negative transfer, because misfitting adaptation data outside historical regions go to a local block instead of being averaged into pooled statistics] | either fails | L4 |
| B10.1 | E-B10 L1, L3 | CRISP world model + CEM ≥ ridge world model − 0.05 at the same planning budget; no claim at L2 / L4 / L5 | below | L4 |
| B11.1 | E-B11 | save → SIGKILL → fresh process → load: bitwise-identical predictions (same thread count); the integrity manifest detects 20/20 single-ulp tampers of region boxes, bands, reference weights, gates, block seeds and statistics | any mismatch or undetected tamper | L7 |
| B12.1 | E-B12 (E-B4 calib) | CRISP dominates RF ridge by ≥ 0.10 at every budget ≥ 256 KB and is ≥ replay − 0.05 at ≥ 1 MB; at ≤ 64 KB below replay (declared) | either dominance claim fails | L5 |
| BC.1 | all regression families | for regions with an exact certificate (pinned blocks + Case-1 gates), 0 bitwise changes on every fresh in-region evaluation input | any change | L1 |
| BC.2 | E-B3 / E-B7 / E-B8 | ≥ 95 % of trained capabilities' fresh inputs fall in certified regions | < 95 % | L3 (scope of the guarantee) |
| BC.3 | E-B3 / E-B7 / E-B8 | for sampled-audit regions, realised sup |Δf| over fresh in-region inputs ≤ 2 ε_k in ≥ 99 % of regions | < 99 % | L3 |

## C. Post-hoc confirmation predictions for CRISP-0b (written 23:16 UTC, after CRISP-0b had run on E-B7 calib seeds 0-1
(banded) only and BEFORE any CRISP-0b cell on seeds 3-5 ran). CRISP-0b = CRISP-0 + fixes F1-F4 of `checks/crisp0b.py`,
motivated by the refutations in §A. Exploratory: these test whether the fixes generalise to fresh dev seeds.

| id | E-B7 calib, CRISP-0b, dev seeds 3, 4, 5 | refuted if |
|---|---|---|
| C7.1 | banded and sealed: phase-1 forgetting_max ≤ 0.005 in every seed | any seed > 0.005 |
| C7.2 | sealed: 100 % of fresh phase-1 inputs bitwise identical (end of phase 1 vs end of run) | any mismatch |
| C7.3 | phase2_final_mean ≥ 0.60 and shell_final ≥ 0.55 (seed mean, each mode) [CRISP-0: 0.32 / 0.38; ridge-512 0.805] | below |
| C7.4 | 1 ≤ local blocks ≤ 24 per seed, 0 at the end of phase 1, persistent bytes ≤ 8.5 MB | outside |

**C-addendum (23:27 UTC, after CRISP-0b sealed seeds 3-5 ran and BEFORE any CRISP-0c cell ran).** CRISP-0b sealed
missed C7.2 (0 % bitwise; max change 0.003-0.008 on fresh phase-1 inputs) because the first phase-2 batch moved the
affine block inside its band before growth sealed it in the same batch. CRISP-0c (`seal_revert=True`) restores the
global weights to their batch-start values at the seal. Prediction C7.5 for CRISP-0c sealed, E-B7 calib, dev seeds 0-5:
100 % of fresh phase-1 inputs bitwise identical in every seed, phase-1 forgetting_max ≤ 0.005, phase-2 ≥ 0.60 (seed mean).
