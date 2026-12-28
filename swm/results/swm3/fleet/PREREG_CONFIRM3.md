# Third registration: are update functions that a researcher writes itself better than twelve numbers of a given form, and what of it carries over?

Written 2026-12-27 17:32 UTC, before the seeds of this test were trained and before anything read the bank `bank_third`. No job with these seeds has been started.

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

## Amendment 1 (2026-12-27 18:13 UTC, before any seed of this test was trained and before anything read `bank_third`): after review R000016/F47 and F48

1. **Where the constant factors come from.** Not from the record `why_written`, which keeps only means, but from `confirm3.py tune wide 48_writeblind`: the same rule (8 factors from 0.06 to 3, pool `near`, the first 16 of the 64 sightless development researchers that write, 32 problems per setting, lowest mean loss for each condition), with every researcher's number stored. Freezing checks form (47 numbers), sight, seeds in order, recipe, weights, pool, settings and candidates, takes the lowest mean itself and puts all numbers into the manifest; reader and runner repeat that. A factor that its own numbers do not pick is refused.
2. **Every number belongs to an arm.** Each judged batch of four units is sealed when it is scored: weights of its four researchers in their order, sight, factor, its six draws of problems, start weights and minibatches, every rule that was applied with the step size that came out of it, and the losses. The reader refuses exchanged arms, another order of researchers, shared or missing draws, two arms with the same rules, other code and any number of updates but 183,500,800.
3. **Replay.** After the look, four of the sixteen batches of every arm and condition are judged again in another process; which ones follows from the digest of the record. No reading without it. A replay that differs is not repeated until it fits.
4. **What "never saw any" means here.** The controller is blind; the function it writes is not. It is applied to gradient, moments, weights and memory like any optimiser. Claim 5 is about the controller's sight only.
5. **Which part does the work** is asked on the development researchers (`parts.py`), not here: the function switched off (then the researcher is exactly the 12 numbers it writes, tested), the memory switched off. A part carries something if taking it out costs at least 0.005 with an interval above 0. Whatever comes out, this test's sentence speaks of the written function as a whole, and says "with a memory" only if the memory carries something at home.
6. **Prediction revised** (18:19 UTC; claims, margins and sentences stay as they are). A development run that ended at 18:16 UTC (`RESULTS.md`, section 7) had the written functions of seeds 0-63 on a kind with the settings of `changed` (other problems and mix of depths and lengths): 0.894, behind the 12 numbers (0.861). Claim 3 is now expected to fail, probably with the sign reversed (0.8); claim 4: supported with probability 0.4; 1, 2 and 5 as before.

## Amendment 2 (2026-12-27 18:43 UTC, before any seed of this test was trained and before anything read `bank_third`): after review R000017/F50 and F51

1. **Weights and records belong together.** Practice now stores the weights before the record, and the record holds the step and a digest of every researcher's weights in order. Freezing refuses weights of another step than 256, in another order, or a record without digests. The one older record, `48_writeblind`, which picks the constant factors, is recognised by its losses instead: all 64 researchers are judged again on the 2 x 4 development settings of their record; each must repeat its own numbers within 0.002 and be closest to itself. The factors must have been picked by exactly this tag, on the pool `near` with its known digest, under the same engine and files as the look.
2. **All that is applied is traced.** The seal of a batch now covers all 47 numbers as they leave the researcher (before: 12), the decoded step sizes, for every update what the written function adds and how far every network moves after warm-up, cooling and scaling (one projection on a fixed random vector each), and which kept state each network ended with. A change that touches only the last chunk of a training whose earlier state wins, and so changes no loss, is noticed (tested).
3. **Batches of eight units** instead of four (half the time, the same networks); two of the eight batches, a quarter as before, are replayed, and the replay must have made 45,875,200 updates.

## Amendment 3 (2026-12-27 19:44 UTC, before anything read `bank_third`): a stronger fixed opponent, and review R000018/F53

*State of the runs.* One practice run of this test (`conf3w`) was started by the queue at 19:41:48 UTC, before this amendment was written, and stopped by me at 19:42:45 UTC. It had stored nothing (no weights, no record, an empty log). It starts again from the beginning with the same seeds after this amendment is published. Nothing was judged.

1. **New arm and new opponent in claim 2.** Written functions add terms that the 12-number form lacks: gradient/sqrt(v), and weight/rms(weights) (ledger G23). Fixed rules with these terms at constant strength are better than the searched rule (development, home: 0.8359 against 0.8413; G24). An opponent without them would be too weak. So claim 2 now reads: *home: writes, sees better than the best fixed rule of 15 numbers* (the 12, and the strengths of gradient/sqrt(v), weight/rms(weights), weight). That rule is searched by `decay.py search`: 14 rounds of 48 rules on the pool `near`, condition home, started from the 48 best of 260 rules already tried there; the winner is taken by its shrunken mean over all rounds it met. Its digest is written into `confirm3.py` (`RULE15`) before the constant factors are picked and before freezing; while the placeholder stands there, freezing is refused. The searched rule of 12 numbers stays as an arm and is reported.
2. **Number of updates.** With 15 arms the look makes 196,608,000 updates and the replay 49,152,000. These replace the numbers in Amendments 1 and 2.
3. **Everything else is checked before the bank is loaded** (F53). Freezing and the look call one `preflight`: code and engine, family `wide` for the manifest and for each of the three practice records, one digest of the practice problems and one of the learning program for all three arms, checkpoints on disk, and the pools `near` and `practice`, whose digests are computed from their tensors, with the count of usable rows computed again. Tests replace the bank by an object that cannot be constructed; eight kinds of damaged input are refused before it is touched, and the intact input reaches it.
4. **Prediction for the new claim 2:** supported with probability 0.55 (expected lead +0.010; margin 0.005, interval of 99%). The original registration expected about +0.03 against the weaker rule and gave no probability.
5. **What a supported claim 2 would say:** better than the best fixed rule *that this search found in this form*. Not: better than every fixed rule.

## Amendment 4 (2026-12-27 20:19 UTC, before the constant factors were picked, before any practice of this test had finished and before anything read `bank_third`): how the opponent of claim 2 was found

1. **The first search was too weak and was replaced.** As described in Amendment 3 it ended after 14 rounds on a rule it had started with; on other draws of `near` that rule was only 54th of 420 (ledger G26). The new search changes one to three of the 15 numbers or crosses two good rules, runs 28 rounds of 48 rules, and starts from the 24 best rules of each of two grids (260 and 420 rules). It tried 1,128 rules; with both grids, the first search (568) and the older search for 12 numbers (393) the count is 2,769 and goes into the manifest.
2. **The result:** gradient 0.30, relative decay 0.10, plain decay 0.05, and four of the 12 numbers changed. The four best rules, two of them from the start, stood within 0.0005 of each other after 26 to 28 rounds, so this form seems to offer little more on these problems. On `develop` at home it reaches 0.8352; the first search's rule 0.8359; the searched rule of 12 numbers 0.8413.
3. **`RULE15` in `confirm3.py` is now the digest of this rule** and of the number of rules tried. The bound files do not change from here on; practice of `writes, sees` runs under the same `learn.py`.
4. **Prediction for claim 2 stays:** supported with probability 0.55.

## Amendment 5 (2026-12-27 20:43 UTC, before the constant factors were picked under the final code, before any practice of this test had finished and before anything read `bank_third`): after review R000019/F56 and F58

1. **One look, also for two launches at the same time.** After all checks without the bank and before the bank is loaded, `run` makes a receipt `bank_third.taken.json` beside the bank itself, exclusively and synced to disk. It does not depend on the name of the look or on where results go. Of two simultaneous launches one is refused; a launch that dies after that has used the bank up; a launch refused by the checks has not. Tested with two processes that both had read "not spent", and with one killed while it opened the bank. The replay needs the receipt of its own manifest.
2. **What "2,769" in the manifest is:** the number of entries of all searches and grids together, repeats included; not the number of different rules and not a cost. The second search has 1,128 entries, 48 of them repeated from the grids, and gave 1,344 scores (survivors are scored again in every round).
3. **The search is repeated with every round stored.** It is deterministic; the repetition must end with the same rule, otherwise nothing is frozen. Entries, the losses of every round and the updates are published (`public/rows_fixed15_search.json`); `rows.py` finds the winner again from the losses alone. Of the first search only the best four of every round are known (its log); its scores were not stored.
4. `confirm3.py` and `decay.py` changed for this. The picking of the constant factors, which was running, was stopped and starts again under the final files.

## Amendment 6 (2026-12-28 00:05 UTC): the look r3 was lost, its bank is spent, and the same plan is judged once on a new bank

1. **What happened.** The look r3 began at 22:41 UTC on 2026-12-27 under the manifest published in `2ac11c374`. At 00:00 UTC it stopped with an out-of-memory error in its third condition (`other`). The mistake is mine: I gave it 5.5 GB because the rehearsal had shown 4.7 GB in use at one moment, instead of taking the highest use of the longest trainings.
2. **What was seen.** Nothing. The program prints only "home judged" and "changed judged", keeps all numbers in memory until the end, and stored no record. The log says no more than that.
3. **What follows by the rule of amendment 5.** An interrupted look has used up its bank. `bank_third` therefore stays spent; its receipt and its entry in `looks.json` stay; no claim will ever be read from it. That the numbers were not seen would make a second start harmless in fact, but the rule was written so that this need not be believed.
4. **The replacement r4.** The same 192 researchers, factors, fixed rules, arms, claims, margins, intervals and code, judged on `bank_fourth`: 35,840 problems drawn like those of `bank_third` from the same 22 held-out tables and kinds with a stream of its own, none of them shared with any other pool (checked problem by problem). `confirm3.py` is unchanged; `confirm3b.py` gives it the new name of the bank and refuses a plan that differs from r3 in anything but name, bank and the note about r3. No researcher was practised, picked or judged again in between.
5. **Against a repetition of the accident.** In the same process and with the same memory, the first batch of every researcher and fixed rule under every condition is judged on the development bank before the new bank is touched. If that fails, nothing is used up. The look gets 10 GB.
6. **One look.** Everything in amendment 5 holds for `bank_fourth`: receipt before loading, no second start, replay in another process before any reading. If r4 is lost too, there will be no further bank for these researchers without a new registration.

