# Results on the A40 (batched engine)

Development results unless a section says *registered*. Lower loss is better; 1 = untrained network. "near": unknown rows of known tables and new functions of known kinds. "develop": tables and kinds of functions nobody practised on. Records: `/workspace/runs/fleet` (private storage), numbers below by `experiments/swm3/fleet/summary.py`, `probe.py`.

## 1. Researchers on varied networks (family `wide`)

| On the same 1024 problems per pool | near | develop |
|---|---|---|
| AdamW, best of 9 step sizes (chosen on practice problems) | 0.851 | 0.880 |
| Searched fixed rule, best of 393 (12 numbers, chosen on practice problems) | 0.822 | 0.847 |
| Researcher 48 wide, plain meta-gradient, 256 steps: median of 32 seeds | 0.813-0.816 | 0.841-0.845 |
| the same, mean over all 32 seeds | 0.833-0.835 | 0.860-0.861 |

**Failure found, with its cause.** With a constant step size researchers jump between good and useless from one check to the next; with a decaying one 4-6 of 32 end useless (0.90-1.04). Measured cause: the learned step size creeps to the edge of stability; there a single diverging network sends back a gradient of norm up to 10^9 (or not a number), which after clipping is the whole lesson of 16 problems, and a training whose every later state is rejected by early stopping sends back nothing at all.

**Repair (`engine.Guard`, learning signal only, never in judging):** the part of the meta-gradient that reaches one network's rules in one chunk is limited to 0.3 (typical: 0.03), parts that are not finite count as zero, and a small extra loss (0.1) counts kept-row losses that rose above their start. With it, 256 steps, 32 seeds at each of two step sizes (the same seeds and practice streams, so 32 independent units, not 64), compared with the searched fixed rule on the same problems:

| Researcher 48 wide, guarded | near | develop | seeds better than the searched rule |
|---|---|---|---|
| step size 0.003 (32 seeds) | -0.0127 [-0.0136, -0.0117] | -0.0105 [-0.0115, -0.0094] | 32 of 32 |
| step size 0.01 (32 seeds) | -0.0152 [-0.0163, -0.0141] | -0.0148 [-0.0162, -0.0135] | 32 of 32 |

The intervals are over training seeds; the 1024 problems per pool are the same for all, so they do not include the choice of problems. That needs the pool `unseen` and is not done yet. This replaces the tie of ledger V8 (narrower family, unguarded signal, 4 seeds). Which of the three parts of the guard matters is not known yet (ablation running).

## 2. Do they need what they see? (`probe.py`)

*Corrected after review R000007/F20.* A first version of this section said that the whole lead comes from looking. That did not follow: it used averaged weights, left out failed seeds, and judged on other draws than the comparison with the fixed rule. What it showed is that being shown another problem's training costs 0.012 to 0.016 on its own draws. The repeated test (identical 1024 problems for everybody, one checkpoint, all seeds, both step sizes of a seed averaged into one unit, the lead that remains reported directly) is below.

| Pool | Lead of the researcher over the searched rule | Lead that remains when it sees another problem's training | ... when it sees only the schedule |
|---|---|---|---|
| near | 0.0139 [0.0133, 0.0146] | -0.0002 [-0.0016, 0.0012] | 0.0006 [-0.0015, 0.0027] |
| develop | 0.0127 [0.0119, 0.0135] | -0.0010 [-0.0022, 0.0002] | 0.0014 [0.0002, 0.0027] |

32 seeds, last weights, none left out, both step sizes averaged per seed, development problems, record `probe_wide_48_push`. On `develop` the remaining lead lies wholly within +-0.005, the margin fixed in the script before the run.

### What the trained researchers write (`behaviour.py`, 16 seeds, 128 problems, two hidden layers)

Found by practice, not written by hand; the starting point was plain AdamW with step size 0.001.

- **Step size:** made smaller during a training (coordinate 0.49 to 0.34 over 32 steps, 0.50 to 0.23 over 64). 59% of all variation of the written step size (32 steps) belongs to the problem at hand, not to seed or time; it follows the loss on kept rows (correlation -0.6: where the kept loss is high, the step is made smaller).
- **Constant traits of all seeds, decoded:** less momentum than AdamW (0.70 instead of 0.9); weaker division by the gradient's size (exponent 0.43 at the start, 0.39 to 0.40 at the end, Adam has 0.5); later layers slower than early ones; biases about 2.4 times faster than weights; hardly any warm-up.
- **Early stopping is used:** in 38% of the trainings of 32 steps the last state is the chosen one, in 8% the start.

## 4. Registered confirmation r1 (2026-12-27 10:27 UTC, one look, `PREREG_CONFIRM.md`, manifest `manifests/confirm_r1.json`)

64 new seeds, each judged on 480 problems of its own (tables and kinds of functions nobody practised on, new judging rows only). Loss relative to the start; positive = the researcher is better; 95% t interval over seeds, margin 0.005.

| The trained researcher (0.8369) against | Loss | Difference | Seeds won | Verdict |
|---|---|---|---|---|
| the best of 393 fixed rules | 0.8483 | +0.0114 [0.0103, 0.0124] | 64 of 64 | SUPPORTED |
| **a researcher that practised as long but never observed anything** | 0.8402 | **+0.0032 [0.0023, 0.0042]** | 48 of 64 | **UNSUPPORTED** (below the margin) |
| AdamW with the best of nine step sizes, picked per seed in hindsight | 0.8789 | +0.0420 [0.0407, 0.0433] | 64 of 64 | SUPPORTED |
| tuned AdamW | 0.8799 | +0.0430 [0.0416, 0.0444] | 64 of 64 | SUPPORTED |
| itself before practice | 0.9084 | +0.0714 [0.0696, 0.0732] | 64 of 64 | SUPPORTED |
| itself, shown the training of another problem | 0.8530 | +0.0160 [0.0147, 0.0174] | 64 of 64 | SUPPORTED |

With the 22 tables and kinds as units: +0.0107 [0.0075, 0.0139] against the searched rule (21 of 22), +0.0024 [0.0004, 0.0044] against the blind one.

**Registered conclusion: a better schedule or rule; use of observation not shown.** Meta-learning found training rules that beat the best fixed rule of the same form, on unfamiliar data, with every seed. About three quarters of that lead is available to a controller that never looks at the training: a schedule per kind of tensor and time. What observing adds is above zero and smaller than the margin fixed beforehand.

**Correction of section 2.** There, researchers trained with sight lost their whole lead when shown another problem's training. That measures how much they rely on what they see, not how much seeing is worth: a researcher trained without sight does better (0.840) than a seeing one with wrong sight (0.853). Section 2 must not be cited for the value of observation.

