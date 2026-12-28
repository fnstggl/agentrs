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

## 4. Registered confirmation r1 (2026-12-27 10:22 UTC, one look, `PREREG_CONFIRM.md`, manifest `manifests/confirm_r1.json`)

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

Budget: nominal lengths 32 and 64 are 48 and 80 updates per network, the same for every arm (correction in the registration, R000009/F28).

**Registered conclusion: a better schedule or rule; use of observation not shown.** Meta-learning found training rules that beat the best fixed rule of the same form, on unfamiliar data, with every seed. About three quarters of that lead is available to a controller that never looks at the training: a schedule per kind of tensor and time. What observing adds is above zero and smaller than the margin fixed beforehand.

**Limits found later (ledger G24, development, 2026-12-27 19:04 UTC).** (1) "Tuned AdamW" here has a weight decay of 0.0001; only its step size was tuned. With tuned decay it gains 0.013 to 0.018 on development problems of this kind. (2) The best fixed rule is the best *of the given form of 12 numbers*. With two more terms (gradient/sqrt(v) and weight/rms(weights)) no lead of these researchers over the best fixed rule is shown, and no equality either: +0.0020 [-0.0049, 0.0089]. The registered sentence, "better than the best fixed rule of the same form", stands. "Better than any fixed rule" was never tested and is now unlikely. (3) In the two unfamiliar conditions no researcher of any kind is shown to beat a fixed rule that is tuned for the condition; written functions lose clearly in `changed` (-0.0366 [-0.0508, -0.0224]). What seeing is worth there is a comparison between researchers, not an advantage over a tuned rule. (4) A fixed rule with relative decay and a step size tuned together gains 0.007 [0.002, 0.013] over the searched rule at its own best step size; nothing shows that a gradient term adds to it (+0.0022 [-0.0007, 0.0051]). This is the gain of a tuned family of rules, in which step size and decay changed together (corrected after R000020/F59). Switched on and off at one step size (ledger G29, fresh problems), relative decay gains +0.0160 [0.0106, 0.0214] at step 1.35 and +0.0050 [0.0027, 0.0073] at 0.75, and it does not need longer movement of the weights in use: with every update held to the length it had without decay and the state after the same update imposed, +0.0140 [0.0090, 0.0190] remain (if the held rule may choose its own state the ways differ by 10%, and nothing is read).

**Correction of section 2.** There, researchers trained with sight lost their whole lead when shown another problem's training. That measures how much they rely on what they see, not how much seeing is worth: a researcher trained without sight does better (0.840) than a seeing one with wrong sight (0.853). Section 2 must not be cited for the value of observation.

## 5. Transfer to other kinds of training problems (development, `transfer.py`)

*All columns named AdamW in sections 5 to 9 have a weight decay of 0.0001 and a tuned step size only; ledger G24 shows that this opponent is too weak.*

32 researchers of section 2, frozen, no further learning. Each kind changes the networks or their training, on the same held-out tables and functions for everybody. The searched rule is carried over like the researchers (no tries on the new kind); the last three columns were allowed to tune on practice problems of the NEW kind (64 tries, 9 step sizes, and three networks trained instead of one). Positive = the researcher is better; intervals over researchers, so they do not cover other tables.

| Kind | Researcher | Searched rule, carried over | Rule searched anew there | AdamW re-tuned there | Best of three AdamW, triple cost |
|---|---|---|---|---|---|
| as practised | 0.8195 | +0.0129 [+0.0120, +0.0138] | +0.0128 [+0.0119, +0.0138] | +0.0494 [+0.0485, +0.0503] | +0.0478 [+0.0468, +0.0487] |
| deeper | 0.8662 | +0.0152 [+0.0130, +0.0173] | -0.0023 [-0.0044, -0.0001] | +0.0287 [+0.0265, +0.0308] | +0.0421 [+0.0400, +0.0443] |
| wider | 0.8347 | +0.0119 [+0.0109, +0.0130] | +0.0077 [+0.0067, +0.0088] | +0.0337 [+0.0327, +0.0348] | +0.0485 [+0.0474, +0.0495] |
| longer | 0.8187 | +0.0097 [+0.0084, +0.0110] | +0.0091 [+0.0079, +0.0104] | +0.0350 [+0.0337, +0.0363] | +0.0329 [+0.0316, +0.0341] |
| much shorter | 0.8515 | +0.0120 [+0.0101, +0.0139] | +0.0049 [+0.0030, +0.0068] | +0.0426 [+0.0407, +0.0445] | +0.0387 [+0.0367, +0.0406] |
| worse scaled | 0.8446 | +0.0166 [+0.0151, +0.0180] | +0.0122 [+0.0107, +0.0137] | +0.0497 [+0.0482, +0.0512] | +0.0417 [+0.0402, +0.0432] |
| noisier steps | 0.8461 | +0.0067 [+0.0053, +0.0081] | +0.0022 [+0.0008, +0.0035] | +0.0353 [+0.0339, +0.0367] | +0.0262 [+0.0248, +0.0276] |
| few rows | 0.9118 | +0.0094 [+0.0078, +0.0110] | +0.0059 [+0.0043, +0.0075] | +0.0251 [+0.0235, +0.0268] | +0.0468 [+0.0452, +0.0485] |
| all of it | 0.8603 | +0.0259 [+0.0207, +0.0310] | -0.0106 [-0.0157, -0.0054] | +0.0113 [+0.0062, +0.0164] | +0.0190 [+0.0139, +0.0242] |

- **Holds:** on every kind the frozen researchers beat the rule carried over with them and AdamW tuned for the new kind.
- **Does not hold:** where the kind is far away (deeper; everything at once) 64 tries on the new kind find a fixed rule that is better than the frozen researcher. The researcher needs no tries there; whether that saves anything depends on how its practice is paid for, which is not shown here.
- **Limits:** `develop` was used many times before, and all networks are small dense ones. Whether seeing the training is what carries over: section 6.

## 6. What seeing is worth away from home (development, `transfer.py ... blind=`)

The 64 pairs of the confirmation (seeds 1000-1063: same start, same practice; one saw every training, the other never any), frozen, on the kinds of section 5. All pairs share the problems, so the intervals are over researchers only.

| Kind | Sees | Never saw any | Worth of seeing | Pairs won | Lead over a rule searched there |
|---|---|---|---|---|---|
| as practised | 0.8191 | 0.8247 | +0.0055 [+0.0049, +0.0062] | 62 of 64 | +0.0132 [+0.0127, +0.0137] |
| deeper | 0.8652 | 0.8674 | +0.0022 [+0.0003, +0.0041] | 41 of 64 | -0.0012 [-0.0025, +0.0002] |
| wider | 0.8346 | 0.8379 | +0.0033 [+0.0024, +0.0042] | 52 of 64 | +0.0078 [+0.0071, +0.0085] |
| longer | 0.8192 | 0.8228 | +0.0036 [+0.0021, +0.0052] | 47 of 64 | +0.0087 [+0.0078, +0.0095] |
| much shorter | 0.8497 | 0.8591 | +0.0094 [+0.0076, +0.0111] | 58 of 64 | +0.0068 [+0.0058, +0.0077] |
| worse scaled | 0.8443 | 0.8506 | +0.0063 [+0.0048, +0.0078] | 59 of 64 | +0.0125 [+0.0114, +0.0136] |
| noisier steps | 0.8455 | 0.8449 | -0.0006 [-0.0020, +0.0009] | 25 of 64 | +0.0027 [+0.0018, +0.0036] |
| few rows | 0.9115 | 0.9109 | -0.0005 [-0.0021, +0.0010] | 33 of 64 | +0.0062 [+0.0050, +0.0075] |
| all of it | 0.8611 | 0.8817 | +0.0206 [+0.0162, +0.0250] | 57 of 64 | -0.0113 [-0.0145, -0.0082] |

- **Everything changed at once:** seeing is worth 0.021, about four times what it is worth on the practised kind and far above the margin of 0.005. The schedule of a sightless researcher does not fit there any more.
- **Noisier steps, few rows:** worth nothing.
- **Reading, not yet tested on new problems:** what the confirmation could not show at home may be real where the training goes differently from what was practised. This is the claim for the next registered look, with new seeds and a new bank.
- **Still true:** 64 tries on the new kind find a fixed rule that beats the frozen researcher there.

## 7. Researchers that write their own update function (development, `learn.py ... write`)

Instead of 12 numbers of a fixed form the researcher writes the weights of a small function with a memory for every tensor and every 8 steps; what the function computes from gradient, moments, memory and weights is its own. 64 seeds, 256 practice steps, same start and same practice for the pair; one saw every training, the other never any. Values are means over the four judged settings of a seed.

| `develop`, median of 64 seeds | Loss |
|---|---|
| Written function, sees the training | 0.8134 |
| Written function, never saw any | 0.8163 |
| 12 numbers, sees (section 1) | 0.832 to 0.834 |
| Best searched fixed rule | 0.8468 |

- **The richer form is worth more than anything the 12 numbers can say:** about 0.02 less loss than the 12-number researchers for the same number of network updates (more machine time per update: 2787 s against 523 s for the 64 seeds).
- **Seeing, all 64 pairs:** +0.0053 [-0.0032, +0.0138] on `develop`, +0.0063 [-0.0036, +0.0161] on `near`. **Not shown.** One failed seed in each arm (loss near 1) makes the interval wide. 47 of 64 pairs are won, median +0.0055, sign-rank p = 0.001; without the two pairs with a failure +0.0054 [+0.0024, +0.0084], but that selection was made after the look.
- **Failures are real:** 1 of 64 seeds in either arm ends without a working rule. The 12-number form had none. A registered test must count them.
- **Status:** development. A registered look needs new seeds, a new bank, and a measure fixed beforehand that says what a failed seed counts.

### Written functions on other kinds of training (`transfer.py`, 18:16 UTC, seeds 0-63, frozen, record `transfer_wide_48_write`)

Positive = the written function that sees is better; intervals over researchers, all on the same problems.

| Kind | Loss | Searched rule, carried over | Rule searched anew there | AdamW re-tuned there | Best of three AdamW | The same without sight | 12 numbers on this kind (section 6, other seeds) |
|---|---|---|---|---|---|---|---|
| as practised | 0.8043 | +0.0281 [+0.0214, +0.0348] | | | | +0.0057 [-0.0041, +0.0154] | 0.8191 |
| longer | 0.8056 | +0.0228 [+0.0160, +0.0295] | +0.0222 [+0.0155, +0.0290] | +0.0481 [+0.0413, +0.0548] | +0.0459 [+0.0392, +0.0527] | +0.0034 [-0.0074, +0.0142] | 0.8192 |
| all of it | 0.8939 | **-0.0077** [-0.0122, -0.0032] | **-0.0441** [-0.0486, -0.0396] | **-0.0223** [-0.0268, -0.0178] | **-0.0145** [-0.0190, -0.0100] | +0.0129 [+0.0056, +0.0202] | 0.8611 |

**What was invented for the practised trainings does not carry far.** On longer trainings the lead stays. Where depth, width, scale, minibatch and data all change at once the written functions lose to everything that is allowed to tune there, even to the fixed rule that was carried over with them, and are 0.033 behind researchers that write only 12 numbers. More freedom of form gave more fit to the practised kind, not more generality. Two explanations with different consequences: practice was too uniform (then written functions with varied practice, G21, close the gap), or the form is too free for signals outside the practised range (then they do not).

**Which part carries it** (`parts.py`, 64 seeds, the same researchers with one part switched off; ledger G23). Function off costs at home +0.0293 [0.0189, 0.0396] (sees) and +0.0386 [0.0267, 0.0506] (never saw any); in `changed` -0.0129 [-0.0294, 0.0035] and +0.0187 [-0.0015, 0.0388]; in `other` +0.0070 [-0.0034, 0.0173] and +0.0245 [0.0108, 0.0383]. Memory off costs less than 0.005 in all six cells (upper bounds at most 0.0034): the memory is not part of what practice invented.

## 8. Investigator: width, reasoning depth, learning steps (development, one seed each, `capacity.py`)

Log loss (nats) on 128 judged problems per row, after 6000 practice steps with 256 problems each; depth 2 and 8 learning steps unless said otherwise. Intervals are over tables or kinds of functions (their number in brackets), because problems of one table are not independent. With one seed per width they say nothing about other seeds. Forest: a random forest with settings chosen on the rows of the problem.

| Exam | Rows | d = 192 (3.4 M numbers) | d = 384 (11.3 M) | 192 - 384 | Gain from depth 1 to 8 (d = 384) | Gain from 0 to 8 learning steps (d = 384) | Forest | d = 384 - forest |
|---|---|---|---|---|---|---|---|---|
| known (96) | 16 | 1.044 | 1.043 | -0.000 [-0.003, +0.003] | -0.002 [-0.004, +0.000] | -0.001 [-0.006, +0.005] | 1.101 | -0.055 [-0.079, -0.031] |
| known (96) | 64 | 0.958 | 0.954 | +0.002 [-0.003, +0.007] | +0.001 [-0.001, +0.003] | +0.013 [+0.002, +0.024] | 0.953 | +0.004 [-0.016, +0.025] |
| tables (87) | 16 | 1.008 | 1.007 | -0.000 [-0.005, +0.005] | +0.001 [-0.001, +0.003] | -0.001 [-0.008, +0.005] | 1.062 | -0.046 [-0.067, -0.026] |
| tables (87) | 64 | 0.885 | 0.885 | -0.000 [-0.005, +0.005] | +0.001 [-0.001, +0.004] | +0.026 [+0.012, +0.039] | 0.914 | -0.028 [-0.050, -0.005] |
| mech (7) | 16 | 1.074 | 1.071 | +0.003 [-0.000, +0.007] | +0.001 [-0.004, +0.005] | +0.011 [+0.001, +0.022] | 1.125 | -0.056 [-0.075, -0.036] |
| mech (7) | 64 | 0.885 | 0.876 | +0.009 [+0.004, +0.014] | +0.001 [-0.001, +0.003] | +0.098 [+0.057, +0.139] | 0.881 | -0.013 [-0.102, +0.075] |
| newmech (6) | 16 | 1.122 | 1.122 | +0.000 [-0.004, +0.004] | +0.001 [-0.000, +0.002] | +0.011 [+0.003, +0.018] | 1.163 | -0.042 [-0.068, -0.015] |
| newmech (6) | 64 | 0.962 | 0.962 | -0.001 [-0.009, +0.007] | -0.001 [-0.008, +0.006] | +0.063 [+0.022, +0.105] | 0.884 | +0.080 [+0.050, +0.109] |

- **Width is not what limits it:** 3.3 times as many numbers change no exam by more than 0.01.
- **Reasoning longer brings no average gain:** eight rounds instead of one change the mean loss by less than 0.005 on every exam. The rounds do change single answers (new kinds of functions, 64 rows: 0.011 on average, up to 0.2), as often for the worse as for the better (513 answers better, 511 worse over the eight exams). So the repetition is active and not useful; that it is unused is not shown (corrected after R000012).
- **Learning by gradient on the problem's own rows** is what helps, clearly with 64 rows of generated functions. More is not better: 32 steps instead of 8 lose 0.032 on new kinds of functions with 64 rows.
- **Against a forest, 16 rows:** better on all four exams, 0.04 to 0.06 less loss, new kinds of functions included. It is also better than tuned logistic regression, boosting and a tuned small network there.
- **Against a forest, 64 rows:** better on new tables, undecided on known tables and known kinds of functions, clearly worse on new kinds of functions (+0.080). It does not use additional rows as well as a forest does.
- **Open:** training length (18 000 steps), number of hypotheses, slots and a flat control are queued; width 512 is unfinished.

## 9. Registered confirmation r2: seeing a training that is unlike the practised ones (*registered*, one look, 2026-12-27 14:20 to 15:56 UTC, `PREREG_CONFIRM2.md`, manifest `manifests/confirm_r2.json`)

64 new pairs (seeds 3000-3063; same start, same practice, same number of steps; one saw every training, the other never any), 480 problems of their own per pair from a bank nobody had read, three conditions. No further learning. Loss relative to the start, lower is better; interval over 64 pairs; margin 0.005.

| Condition | Sees | Never saw any | Worth of seeing | Pairs won | Verdict | Tables and kinds as units (22) |
|---|---|---|---|---|---|---|
| **changed:** deeper, wider, longer, worse scaled, noisier (where it was found) | 0.8636 | 0.8866 | **+0.0230 [0.0194, 0.0267]** | 60 of 64 | **supported** | +0.0237 [0.0207, 0.0267], 22 of 22 |
| **other:** shallow, very wide, tanh, up to 272 updates (never tried before) | 0.8271 | 0.8317 | +0.0046 [0.0027, 0.0065] | 50 of 64 | inconclusive | +0.0068 [0.0023, 0.0112], 15 of 22 |
| home: as practised | 0.8404 | 0.8440 | +0.0036 [0.0026, 0.0046] | 54 of 64 | below the margin | +0.0027 [0.0004, 0.0050], 14 of 22 |

**The registered sentence:** supported only where it was found: seeing is worth something when everything is changed at once; not shown for the other combination.

- **Confirmed as registered:** in the changed condition the researcher that sees is better than its sightless twin by 0.023, 0.019 [0.015, 0.023] more than at home. The development value was 0.021 on other pairs and problems. **This does not show that sight is needed there:** the sightless twin is weak in that condition, no better than AdamW with the constant step size 0.0003 (-0.0020 [-0.0050, +0.0010]), and in development (64 pairs of r1) one constant factor on its step size, tuned on other problems of that condition, did more than sight: against that control seeing costs 0.0126 [0.0055, 0.0196] (ledger G21).
- **Not confirmed:** that this holds for unfamiliar trainings in general. In the other combination the registered mean is above 0 but not shown to reach the margin, and not shown to be larger than at home (+0.0010 [-0.0013, +0.0032]).
- **Repeated from r1 with new seeds and problems:** at home the researcher beats the searched fixed rule by 0.0116 [0.0104, 0.0127], all 64 pairs, and what seeing adds there stays below the margin (r1: 0.0114 and 0.0032).
- **Against fixed rules away from home:** better than AdamW with the best of nine step sizes picked in hindsight by 0.021 (changed) and 0.042 (other); better than the carried-over searched rule by 0.032 [0.028, 0.036] (changed), and by 0.0041 [0.0023, 0.0058] (other: inconclusive). In development, 64 tries on the changed condition itself found a fixed rule that was better than the frozen researcher by 0.011. This look did not repeat that comparison, and nothing here contradicts it.
- **Worst units** (with sight, without, seeing another training): changed 0.906, 0.935, 0.914; other 0.856, 0.866, 0.867; home 0.870, 0.866, 0.878. No unit ends above the start.

**Added after an independent check of the raw record (2026-12-27 17:26 UTC; own code of a separate reader, all numbers above reproduced; the points below were missing here and were recomputed).**

| | home | changed | other |
|---|---|---|---|
| Registered arm that this section had left out: shown *another* training instead of its own, loss | 0.8574 | 0.8799 | 0.8411 |
| ... better than the one that never saw any | -0.0134 [-0.0148, -0.0120] | **+0.0067 [0.0029, 0.0104]**, 45 of 64 | -0.0095 [-0.0114, -0.0075] |
| ... worse than the one that sees its own | +0.0170 [0.0156, 0.0184] | +0.0164 [0.0142, 0.0186] | +0.0140 [0.0128, 0.0152] |
| Worth of seeing if every loss worse than the start counts as 1 | +0.0034 [0.0024, 0.0043] | +0.0080 [0.0038, 0.0122] | **-0.0029 [-0.0048, -0.0010]** |
| Problems that end worse than they started, with sight and without | 13.6%, 13.6% | 17.6%, 24.1% | 12.5%, 15.4% |

- **What the mean rests on.** About two thirds of the worth in the changed condition, and all of it in the other one, comes from trainings that end worse than they started: sight prevents some of the bad endings. With bad endings counted as no better than no training it is worth 0.008 in the changed condition and costs 0.003 in the other; on the problems where both end below the start (71% and 83%; a selection by outcome, only descriptive) +0.005 and -0.005. With origins as units the other condition would have been called supported (+0.0068 [0.0023, 0.0112]); real tables +0.0084, made-up functions +0.0008. The registered verdict stands on pairs and is not changed.
- **In the changed condition even the readings of a wrong training help the mean** (+0.0067). What is learned there is partly caution, not a reaction to the training at hand; the other 0.0164 needs the right one.
- **Details that were not said.** "AdamW in hindsight" has a constant step size, without warm-up or decay; its lead at home is 0.041. Losses above 2 are compressed to 2 + log(loss / 2) before averaging (43 values with sight, 151 without; undone, the worth in the changed condition is 0.0250). The sightless one also gets place and size of every tensor. Problems are never shared, but the 22 tables are finite, so rows of a table return in several problems: the claim is about these tables and kinds. The engine changed between practice and freeze; the audit below shows the same numbers. Which arms got which draws was not stored.
- **A start before the registration.** A first job with the same command and seeds began at 13:45:45 UTC, three minutes before the registration was committed (13:48:44), and was stopped after 31 seconds, before its first judging. The 64 pairs were practised by a new job from 13:50:47. Nothing could be read from the first; it should have been said.

**Audit (R000013/F38, `audit_confirm2.py`).** Judged again on the public development pools, all 128 frozen researchers reproduce the curves stored in practice with difference 0. The record holds the registered 183,500,800 updates, and no arm or condition is a copy of another, with one exception that is so by construction: an untrained researcher writes exactly AdamW 0.001, so "before practice" is no opponent of its own. The first version of the audit refused the record for that pair; it was corrected after the look and now demands this equality. Draws per arm were not stored. **Replay (R000014, 17:09 UTC, `public/audit_replay_r2.json`):** 16 of the 64 pairs judged again from the frozen checkpoints on their own problems, both arms, all three conditions: 46,080 of 46,080 numbers equal the record of the same arm. The arms were not exchanged.

## 10. Registered confirmation r4: update functions that a researcher writes itself (*registered*, one look, 2026-12-28 00:37 to 03:46 UTC, replay until 04:48, `PREREG_CONFIRM3.md`, manifest `manifests/confirm_r4.json`)

64 new seeds (4000-4063), three researchers each with the same practice problems and number of steps, 480 problems of their own per seed from a bank nobody had read, three conditions. The first attempt (r3) was lost to an out-of-memory error before anything was stored or printed; its bank stays spent, the same plan was judged once on a new one (amendment 6). Loss relative to the start, lower is better; intervals of the claims cover 99%; margin 0.005.

| Claim, in the registered order | Mean and 99% interval | Seeds won | Verdict | Losses capped at the start | 22 tables and kinds as units |
|---|---|---|---|---|---|
| 1. home: writes a function against 12 numbers | **+0.0174 [0.0151, 0.0198]** | 63 of 64 | **supported** | +0.0174 | +0.0158 [0.0066, 0.0250] |
| 2. home: against the best fixed rule of 15 numbers (2,769 entries searched) | **+0.0209 [0.0185, 0.0233]** | 64 of 64 | **supported** | +0.0219 | +0.0174 [0.0060, 0.0289] |
| 3. changed: against 12 numbers | **-0.0310 [-0.0371, -0.0248]** | 3 of 64 | unsupported, the sign is reversed | -0.0391 | -0.0236 [-0.0421, -0.0051] |
| 4. other: against 12 numbers | -0.0020 [-0.0044, 0.0004] | 18 of 64 | unsupported | -0.0021 | -0.0009 [-0.0087, 0.0069] |
| 5. changed: seeing against one tuned factor without sight | **-0.0491 [-0.0545, -0.0437]** | 0 of 64 | unsupported, the sign is reversed | -0.0471 | -0.0443 [-0.0622, -0.0264] |

**The registered sentence:** writing is better at home, also than the best fixed rule; not shown to carry over to unfamiliar conditions; that seeing is worth more than one tuned number is not shown.

| Mean loss | home | changed | other |
|---|---|---|---|
| writes, sees | **0.8201** | 0.8913 | 0.8266 |
| writes, never saw any | 0.8221 | 0.9018 | 0.8257 |
| the same, all step sizes times one tuned factor (1.0 / 0.1 / 0.3) | 0.8221 | **0.8423** | **0.8206** |
| 12 numbers, sees | 0.8375 | 0.8604 | 0.8246 |
| best fixed rule of 15 numbers | 0.8410 | 0.8702 | 0.8358 |
| searched fixed rule of 12 numbers | 0.8493 | 0.8945 | 0.8288 |
| best of nine constant AdamW steps, picked for each unit with knowledge of the result | 0.8794 | 0.8812 | 0.8680 |

- **What is confirmed.** On the kind of training it practised, a function that practice wrote itself, from a start that adds nothing to AdamW, trains fresh networks better than anything of the given forms that we could find, on new seeds and new problems. No seed failed (worst 0.842). The gain does not come from avoiding bad endings.
- **What is refuted.** The invention does not carry over as it stands. Where depth, width, length, scale and minibatch all change it is clearly worse than the less free form, and worse than the carried-over fixed rule (-0.0212 [-0.0250, -0.0173], 95%).
- **What the third row says, and what it does not.** In both unfamiliar conditions the lowest loss of all arms belongs to the *sightless* writer with one number tuned for the condition on other problems. So what these researchers write is usable there once its steps are made ten times (`changed`) or three times (`other`) smaller. Whether the function itself, or only the 12 numbers beside it, does the work after this correction was not part of the look (ledger G33, test 2). This tuning is help from outside that the fixed rules of this table did not get in these conditions: that the written function is better than a fixed rule tuned for the condition is **not** shown (in development it was not, ledger G24 and G26).
- **Seeing** adds +0.0020 [-0.0003, 0.0043] at home and nothing shown in `other`; in `changed` +0.0104 [0.0063, 0.0146], against 0.0594 for the tuned factor. These researchers do not find out from what they see that their steps are ten times too large.
- **What it does not say:** nothing about larger networks, other data than these 22 tables and kinds, or recursion. Practice of the written form takes about four to five times the machine time for the same number of updates (3534 s and 4523 s against 900 s for 64 seeds).
- **Predictions:** 1 and 2 supported (right; the lead over the strong opponent is twice what was expected), 3 fails with the sign reversed (right), 4 supported with probability 0.4 (it is not), 5 not supported (right).

Published: mean loss of every unit, arm and condition, per table and kind, all seals, the replay and the frozen report in `public/confirm_r4.json`; `test_confirm3_rows.py` computes the five verdicts from these numbers alone. Replay in another process: batches 2 and 3 of every arm and condition, all seals the same. 

**Added after an independent check of the raw record (2026-12-28 05:06 UTC; own code of a separate reader who had not seen these numbers; all five claims, all arms, 360 seals, weights, problems, replay and number of updates come out the same; no error found).** What it found missing here:

- **Claims 1 and 2 are not about seeing.** The sightless writer has nearly the same lead at home: +0.0154 [0.0129, 0.0180] over the 12 numbers and +0.0189 over the best fixed rule. Seeing adds +0.0020 [-0.0011, 0.0050] (99%). What practice found is a good way to train this kind of network by the clock and the place of the tensor, not a way to react to a training.
- **Equal updates, not equal machine time.** No 12-number arm got four times the practice, so claim 1 is open at equal machine time. Test: ledger G34.
- **The 64 seeds share one order of lessons.** Depth and length of the networks in each of the 256 practice steps are the same for every seed, in development too, and all draw from one pool of practice problems. The intervals hold for other seeds, not for another order of lessons. Test: ledger G34.
- **New problems are not new tables.** Real tables give the same 30% of their rows to every bank, so rows return (300 such rows of `quakes` stand in 863 problems); the written form was also chosen on `develop`, which has the same 22 tables. The column with tables and kinds as units is the safer interval. Made-up kinds of functions are 51% of the problems and carry more of the effect (claim 2: +0.028 against +0.014 on real tables). Leaving out any one table keeps claims 1 and 2 at or above +0.0144 and +0.0173.
- **Claim 4 depends on the unit:** unsupported over seeds, *inconclusive* over tables and kinds.
- **Losses above 2 are compressed** to 2 + log(loss / 2) before averaging, as in r2; the registration did not repeat it. Undone, claims 1 and 2 are +0.0173 and +0.0207.
- **The factor 0.1 for `changed`** beat 0.18 by only 0.0003 on the problems that picked it. Claim 5 does not hinge on it.
- **Checked against leaks:** 15 of 12 million practice rows and none of `near` equal a judged row in 4,000 sampled problems of the bank.

## 11. Registered recursion from weak first editors (*registered*, one look, 2026-12-28 12:04 UTC, `PREREG_RECURSION.md` amendments 7 to 15, all 48 lineages, every generation replayed)

**Sentence of the reader, for both outcomes: NO RECURSIVE IMPROVEMENT SHOWN: the evolved editor is not shown to be better than its frozen ancestor.**

Relative loss reduction, 97.5% intervals over 48 lineages (in brackets over the 6 practice schedules), margin .005.

| | as improver | as trainer of networks |
|---|---|---|
| **evolved against frozen editor** (generations 2 and 3) | +.0000 [-.0008, +.0009] ([-.0015, +.0015]) unsupported | +.0021 [+.0007, +.0036] ([-.0012, +.0055]) unsupported |
| generation 2 alone / generation 3 alone | +.0004 / -.0004 | +.0041 [+.0018, +.0064] / +.0002 [-.0019, +.0023] |
| **self-edited against equally practised editor** | +.0005 [-.0005, +.0016] unsupported | +.0007 [-.0007, +.0020] unsupported |
| edit against no edit, generation 1 | +.0074 [+.0057, +.0092] supported | +.0511 [+.0477, +.0544] supported |
| edit against no edit, generations 2 and 3 | +.0005 [-.0007, +.0016] unsupported | +.0084 [+.0069, +.0099] supported |
| third descendant against first editor | +.0084 [+.0067, +.0100] supported | +.0679 [+.0654, +.0703] supported |
| against tuned AdamW as the editor | -.0003 [-.0014, +.0008] unsupported | +.0041 [+.0019, +.0063] inconclusive |

- **What it says.** A weak editor makes a much better editor once. The better editor does not make better editors than its ancestor would have made from the same place: in generation 3 the lead is gone. What looks like progress along the line (.068 as trainer) is practice, which the frozen ancestor gives as well, and nearly all of it is the first edit.
- **What it does not say.** Nothing about other editors, longer generations or the integrated researcher of v3. The small lead as trainer in generation 2 is below the margin, does not hold over schedules and does not last.
- **As a positive control it fails for the first outcome** (corrected after the independent check; my first text said its intervals were narrow enough). As improver the best searched rule itself is only +.0002 [-.0008, +.0011] better than the frozen editor in generations 2 and 3: an untrained editor of this form starts as AdamW with step .001 and is nearly as good there as anything known. An evolved editor would have had to beat the best known rule by the whole margin. So this null says little about whether an improving line would be noticed. As trainer there was room in generation 1 (+.0084 for the best fixed rule over the first editor), none in generations 2 and 3 (-.0019 [-.0041, +.0003]).
- **Predictions** (amendment 13, item 8): evolved against frozen within +-.002 as improver (right), between 0 and .005 and below the margin as trainer (right), no recursive sentence (right); generation 1 about +.009 and +.03 (+.007 and +.051: the second was too low).
- **Checks.** Start and all generations of all 48 lineages were replayed in other processes and compared before the reading; the reader refuses 20 of 20 kinds of damaged records. All numbers: `verify_weak.json`. **Recomputed** from the raw records by a separate agent with its own code that had not seen these numbers (12:25 UTC): the contrasts it shares with the table (evolved against frozen, in each generation too; against the practised editor; generation 1; third descendant) agree to five decimals; all 24 replays, 48 distinct lineages, 23040 distinct problems confirmed. Its further remarks: the lead as trainer is positive for these six schedules (their means -.0019 to +.0058, correlation within a schedule about .24), so "below the margin, not shown for other schedules, not repeated in generation 3" is the right wording, not "no effect"; the scale of the margin for this outcome (relative to the first editor's loss) stands in the reader, not in the registration, and the verdict over lineages is the same on the plain scale; the zero as improver averages -.0016 [-.0030, -.0002] on young and +.0017 [-.0001, +.0034] on mature recipients (exploratory); every generation is judged on the same 480 problems of its lineage, by design. Not checked by anybody: losses from the weights by other code. The main experiment (48 lineages from prepared editors) is running and unread.
