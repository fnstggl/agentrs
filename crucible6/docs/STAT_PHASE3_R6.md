# Bimodal-seed disclosure numbers on the Family A v2 banks (WS-STAT round 6)

Status: **PRE-SPECIFICATION**, committed before any run. Disclosure only (D6-111); DEVELOPMENT data.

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
