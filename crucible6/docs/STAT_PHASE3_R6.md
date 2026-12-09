# Bimodal-seed disclosure numbers on the Family A v2 banks (WS-STAT round 6)

Status: **DONE** (section 5). Sections 1-4 are the pre-specification (f19154b95). Disclosure only (D6-111); DEVELOPMENT data.

## 1. What and why

* **D6-111.** FASTER/SLOWER is registered as a distributional claim: the exact test is valid for "the distributions
  differ", and the direction is given by the mean difference. The mean-direction error under unequal shape is
  disclosed as NOT bounded.
* **This round.** It measures bank-based examples for that disclosure, with the construction of WS-REV2's
  `click_family_sim.py` (REV_PHASE3_FINAL item 3, origin/c6/rev-2 e01c8f657), so the numbers are comparable.

## 2. Construction (REV2's, on the banks)

**Per-seed competence factor c_s.**
* Homogeneous: c_s = 1.
* "click(q, c)": c_s = c with probability q, else 0. So E[c_s] = 1, and the expected learning equals the
  homogeneous arm's; the truth delta is 0 for every contrast.

**Caused rates.**
* REV2: synthetic, Binomial(8, 0.02 + c_s x scale x profile_k).
* Here: the round 3-5 bank model, with competence pi[s, k] = c_s x x_k.
  * x_k = scale x profile_k / (o - r), with profile = (0, 0.5, 0.8, 1, 1), and o, r the intake bank's reference-v2
    and random means. So the homogeneous arm's expected gain equals REV2's scale x profile_k exactly.
  * A competent agent-episode is a uniformly drawn reference-v2 outcome of that world and slot. Otherwise it is a
    random-pool outcome; the intake random mean is 0.020, REV2's base.
  * E 4 x 2 agent-episodes per (seed, world, checkpoint), W 64 shared worlds, S 6.

**The rule.** The final registered rule, `p3_contrast.evaluate_family` (API v3, cross-tested bit-exact against
WS-P3B's build), with the registered m* (intake 0.233). F1 = A2-intake, CAM vs 3 competitors, Holm over 3.

**Labels.** `crucible6/statval/p6/v1/<cell>/<i>`.

| cell | CAM | competitors (3) | scale | n |
|---|---|---|---|---|
| control | homogeneous | homogeneous | 0.30 | 4,000 |
| cam_click_q1_3 | click(1/3, 3) | homogeneous | 0.30 | 4,000 |
| competitors_click_q1_3 | homogeneous | click(1/3, 3) each | 0.30 | 4,000 |
| cam_click_q1_4_near_mstar | click(1/4, 4) | homogeneous (gain 0.24, just above m* 0.233) | 0.24 | 4,000 |

## 3. Reported (no bar; disclosure)

Per cell:
* the F1 family directional error P(any FASTER/SLOWER, including within the margin) with its Clopper-Pearson 95%
  interval;
* the x0 verdict counts;
* the family directional error by the number of seeds that click in the bimodal arm (CAM cells).

## 4. Budget and operations

* Measured round-5 unit cost: about 0.02 s per F1 family, so 16,000 families are about 0.1 CPU-h. The hard cap is
  0.5.
* CPUs 34 and 35, with taskset outside every wrapper; explicit PIDs only.

## 5. Results (code f19154b95; runs 20:14-20:15Z, 2026-12-09; evidence `evidence/raw/STAT-P3-R6-20261209`)

The F1 family directional error at a true delta of 0 (the final rule; S 6, W 64, d3 floor at the registered m*;
Clopper-Pearson 95%):

| cell | family directional error | WS-REV2 (synthetic) | x0 verdicts of 4,000 |
|---|---|---|---|
| control (homogeneous seeds) | **4.00 [3.41, 4.65]** (160/4,000) | 4.6 [3.4, 6.1] | ND 3,160, INC 767, F 13 + 26 within, S 19 + 15 within |
| CAM bimodal, click(1/3, 3) | **11.10 [10.14, 12.11]** (444/4,000) | 11.1 [9.7, 12.5] | S 368, F 76, INC 3,556 |
| CAM bimodal near m*, click(1/4, 4); homogeneous gain 0.24 | **17.88 [16.70, 19.10]** (715/4,000) | 17.9 [16.0, 19.9] | S 661, F 18, NA 173, INC 3,148 |
| competitors bimodal, click(1/3, 3) each | **28.68 [27.28, 30.10]** (1,147/4,000) | 27.3 [25.0, 29.6] | F 383, S 61, INC 3,556 |

**Mechanism (CAM cells), as REV2 found.** Every false verdict comes from samples in which none, or at least 5, of
CAM's 6 seeds click:
* click(1/3, 3): 0 clicking seeds in 368 families, all directional; 5-6 seeds in 76, all directional; 1-4 seeds in
  3,556, none directional.
* click(1/4, 4): 0 seeds in 697, all directional; 5-6 seeds in 18, all directional.

**Reading for the disclosure (D6-111).**
* On the banks, with the registered rule, the mean-direction error under bimodal seed outcomes is 2.8-7 times the
  homogeneous control: 11-29% per F1 family.
* The exact test remains valid for "the distributions differ", and here the distributions do differ.
* The numbers agree with WS-REV2's synthetic model to within 1.4 points.

CPU: 0.045 CPU-h (cap 0.5).
