# Second registration: is it worth something to see a training that is unlike the practised ones?

Written 2026-12-27 13:48 UTC, before the seeds of this test were trained and before anything read the bank `bank_second`.

**Why.** The first registered look (r1) did not show that observing is worth more than the margin where researchers are at home: +0.0032 [0.0023, 0.0042]. In development (`RESULTS.md`, section 6; the 64 pairs of r1, pool `develop`) the worth of seeing was +0.021 [0.016, 0.025] when everything about the training was changed at once, and smaller or absent for most single changes. That condition was picked after looking at nine. This test repeats it with new researchers and new problems, and adds a combination that no researcher has ever been tried on.

**Object.** Pairs of researchers as in r1 (recurrent controller, 48 wide, writes a 12-number update rule per tensor every 8 steps; 256 practice steps, step size 0.01 with warm-up and linear decay, guard 0.3 / 0.1). The two of a pair have the same start weights, the same practice problems, the same number of steps. One saw every training; the other never saw anything but time, horizon and the kind of tensor. No further learning in the test.

**Units.** 64 new seeds, 3000-3063. Every pair owns 480 problems of `bank_second` (held-out tables and kinds of functions, the same 22 as in all banks, problems of its own; only judging rows that are new count) and trains fresh networks on them under three conditions, 80 problems for each of six settings:

| Condition | Hidden layers | Hidden width | Nominal length (16 more updates are made) | Start scales | Minibatch | tanh |
|---|---|---|---|---|---|---|
| home | 1, 2, 3 | 8-32 | 32, 64 | exp(+-2.0) | 16 | half |
| changed | 4, 5 | 48-64 | 128, 160, 192 | exp(+-3.0) | 4 | half |
| other | 1, 2 | 96-128 | 96, 160, 256 | exp(+-1.0) | 8 | all |

`other` was chosen from the description of the family, not from any result. Only four fixed AdamW rules were run on it, on the pool `near`, to see that such networks can be trained (best step size 0.001, against 0.005 at home).

**Arms on the same problems:** sees; never saw any; sees the training of another problem; before practice; the searched fixed rule of r1; nine AdamW step sizes, the best picked for each unit with knowledge of the result.

**Claims**, 95% t interval over the 64 pairs, margin 0.005 in loss relative to the start; SUPPORTED = interval above 0 and mean at least 0.005; UNSUPPORTED = whole interval below 0.005; otherwise INCONCLUSIVE:
1. Primary: never saw any - sees, in `changed`. 2. Primary: the same in `other`. The sentence for each of the four outcomes is fixed in `confirm2.py`.
3. Reported whatever they say: the same at home; whether the worth is larger in `changed` and in `other` than at home; tables and kinds as units; leads over the other arms; the worst unit of either kind. Failed units count as they are; nobody is left out.

**One look.** `confirm2.py freeze` binds checkpoints, seeds, sight, recipe, bank, problem numbers, conditions, rules and code; the manifest is committed before `confirm2.py run`; the bank is marked spent before the first judging. The reader uses numpy and json only.

**What a positive result would not show:** that the researcher is the best way to train such networks. In development a fixed rule searched for the changed condition itself (64 tries there) was better by 0.011. Nor transfer to other kinds of networks than small dense ones, nor anything about recursion.
