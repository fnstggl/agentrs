# Third registration: are update functions that a researcher writes itself better than twelve numbers of a given form, and what of it carries over?

Written 2026-12-27 17:40 UTC, before the seeds of this test were trained and before anything read the bank `bank_third`. No job with these seeds has been started.

**Why.** Until now a researcher filled in 12 numbers of an update rule whose form was given by people (`rule.py`). In development (64 seeds, 0-63, pool `develop`, `RESULTS.md` section 7) researchers that instead write the weights of a small function with a memory, for every tensor and every 8 steps, stood at 0.8168 on average (median 0.8134) against 0.8322 of the older form and 0.8468 of the best of 393 searched fixed rules; one of 64 did not work at all (0.991). What such a function computes from gradient, moments, memory and weights is found by practice alone. This is the program's best candidate for a means that was invented and not given, so it gets its own test, with new seeds and new problems. The second look has shown how easily "seeing" is credited for what one tuned number does (ledger G18, G21); that control is built in here.

**What people gave and what practice found.** Given: that there is a function per tensor with 4 hidden units and one memory number per weight, its five inputs, its start (it adds nothing to AdamW with step size 0.001), the recurrent controller that writes it, the practice problems, meta-gradients as the way to learn. Found: every weight of the functions, how they change during a training and between tensors, what the memory holds.

**Units.** 64 new seeds, 4000-4063. For every seed three researchers with the same practice problems (family `wide`), the same number of steps (256), of updates of practice networks, and the same recipe as in r1 and r2 (width 48, step size 0.01 with warm-up and linear decay, guard 0.3 / 0.1, last weights):

| Name | Writes | Saw trainings |
|---|---|---|
| writes, sees | 47 numbers per tensor: the 12, and a function with a memory | yes |
| writes, never saw any | the same 47 | no: only time, horizon, kind, place and size of the tensor |
| 12 numbers, sees | the older form | yes |

Equal are data and number of network updates, not wall time: a practice step with written functions takes about five to nine times as long, and applying one costs about twice an AdamW step on these small networks. The records state both.

**Test.** Every seed owns 480 problems of `bank_third` (the same 22 held-out tables and kinds as in all banks, problems of its own, only judging rows that are new) and trains fresh networks on them under the three conditions of `PREREG_CONFIRM2.md` (home, changed, other; none but home was practised), 80 for each of six settings. No further learning.

**Other arms on the same problems.** `one factor, never saw any`: the sightless one with all step sizes times one constant per condition. The constants are the picks of `why.py` for the development pair `48_write` / `48_writeblind` (record `why_written`: 8 factors from 0.06 to 3, problems of the pool `near`, first 16 pairs, lowest mean loss); this rule is fixed now, the run is still in the queue, and `confirm3.py freeze` copies the picks into the manifest. The searched fixed rule of r1; nine constant AdamW step sizes without warm-up or decay, the best picked for each unit with knowledge of the result.

**Claims**, in this order. Loss relative to the start, mean over 480 problems, pairs of the same seed; margin 0.005; five chances, so every interval covers 99%. SUPPORTED = interval above 0 and mean at least 0.005; UNSUPPORTED = whole interval below 0.005; otherwise INCONCLUSIVE.
1. home: writes, sees better than 12 numbers, sees.
2. home: writes, sees better than the searched fixed rule.
3. changed: writes, sees better than 12 numbers, sees.
4. other: the same.
5. changed: writes, sees better than `one factor, never saw any`: is seeing worth more than one number that anybody can tune?

The sentence for every outcome is fixed in `confirm3.py`. Without claim 1 it says NOT CONFIRMED, whatever the others show.

**Reported whatever they say:** every arm in every condition with mean, median, worst unit, units above 0.95, share of problems that end worse than they started; every claim once more with such endings counted as 1, and a clause in the sentence if a supported claim falls by it; tables and kinds as units; the sightless one without a factor; the best AdamW in hindsight. Failed units count as they are.

**Prediction.** 1 and 2 supported (about +0.015 and +0.03; one or two failed units cost 0.002 each). 3: positive, supported with probability 0.6. 4: 0.5; the step sizes that suit very wide networks were never practised. 5: not supported (0.8); in r1's pairs one factor beat sight by 0.013.

**One look.** `confirm3.py freeze` binds checkpoints, seeds, sight, form, factors, recipe, bank, problem numbers, conditions, rules, claims and code; the manifest is committed before `confirm3.py run`; the bank is marked spent before the first judging; draws of every arm are recorded; the reader uses numpy and json only, and a separate reader recomputes the result from the raw record.

**What a positive result would not show.** That such functions are better than what people have found for larger networks; transfer beyond small dense networks on tables; anything about recursion; that seeing is the reason (claim 5 is about that).
