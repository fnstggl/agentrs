# Failure ledger of the A40 work (G-numbers; V-numbers are in `investigation/FAILURE_LEDGER.md`)

## G1. Researchers fall off the edge of stability (2026-12-27, family `wide`, widths 48, 192, 512)

- **Seen:** 24 researchers per width, constant step size: single seeds jump between 0.81 and 1.02 from one check to the next; 512 wide is worst. Decay and averaging of weights do not cure it: 4-6 of 32 seeds end at 0.90-1.04.
- **Competing explanations:** (a) meta-gradient noise from 16 problems, (b) single diverged networks dominate the gradient, (c) a dead zone: when early stopping rejects every later state there is no gradient, (d) too large a step size of practice.
- **Test:** gradient norm, share of rejected trainings and written step size for good and bad seeds. Good seeds: norm 0.1-0.4. Bad seeds: 3e7, 1e9 or not a number; written step size at the upper end; start state chosen in 62-75% of trainings against 12-25%. (b) and (c) hold; (d) alone does not explain it (failures at both step sizes); (a) is not needed.
- **Repair and result:** `engine.Guard`; 0 of 32 seeds failed at 256 steps, at either step size. Median also better (0.807 against 0.814), so the disease cost all seeds something.
- **Open:** which part of the guard matters (ablation `guard`, without the extra loss).

## G2. Wasted GPU time, my own (2026-12-27)

- Two jobs died because a third took their memory; four compiled the same shapes at once on 7.65 processor cores (GPU at 3-18% for about 10 minutes); a shared process kept old problem pools on the device. Repairs: `jobs.py` (declared memory is enforced per job), `together.py` (one compilation for many experiments, one copy of the pools), fillers that sleep while the main job computes.

## G3. One set of recipients cannot rank editors (2026-12-27)

- **Seen:** the same fixed rule (AdamW 0.005) on the same recipients, streams and problems gave 0.8307 in a batch of 44 recipients and 0.8399 in a batch of 128; AdamW 0.001 gave 0.8619 both times (difference below 0.0001).
- **Cause:** batch shapes change the last bits of matrix products; 32 practice steps near the edge of stability amplify them. Rows inside one batch stay bit-identical (the renamed-ancestor check is not affected), and arms of a lineage share a batch.
- **Consequence:** a single edit has a spread of the size of the effects of interest. The table in RESULTS section 3 is one draw per rule. Repair: every editor group and every fixed rule is judged on 16 sets of recipients with their own streams and problems; lineages are the unit and there are 48 of them.

## G4. Practice made an editor better at training networks and worse at editing researchers (2026-12-27)

- **Seen (run b50, half of the practice on editing, 64 steps, 16 seeds per step size):** loss on networks 0.860 -> 0.824 at the largest useful step size, researchers edited from scratch 0.840 -> 0.856 (worse), mature ones 0.819 -> 0.824.
- **Explanation A, the editing lesson is drowned because its gradient is small:** refuted. Its size per task is 0.21, that of a network lesson 0.15.
- **Explanation B, the editing lesson is too noisy:** supported. Two editing tasks agree with a cosine of 0.038, two network tasks with 0.213 (`gradsize.py`, 16 researchers x 8 tasks): about seven times less signal per noise power, for a step that costs more.
- **Explanation C, the two lessons contradict each other:** not supported; corrected for noise their cosine is between 0.0 and 0.4.
- **Repair (`World.along`):** the pupil's loss at every practice step is measured on problems it has not met before, and its gradient is computed anyway. The product of gradient and weights teaches the editor how its earlier rules changed that loss, without training one more network. Agreement of two tasks 0.148; it points the same way as the final loss (cosine corrected for noise not below 1). Weight 10 = inverse variance. This is a human engineering decision, not a discovery of the system.
- **Whether it repairs the editors** is decided by runs c50 and c100, judged on 16 sets of recipients.

## G5. The first design could have called harm, or mere practice, recursive improvement (2026-12-27)

Found before any lineage was run, by the supervisor (R000007/F22) and by an independent read-only audit: (1) "evolved beats frozen" would have been SUPPORTED while every edit harmed the line, if the evolved editor only harmed less; (2) I1 and I2 have practised longer than I0, so a better editor through ordinary practice would have looked like self-improvement; (3) the reader accepted the same file six times, files of different settings and identical recipients with different losses. Repairs: the arm ``practised`` (same number of steps under a fixed rule), the claims "live edit against no edit" and "I3 against I0", a fixed order of conclusions, fingerprints of everything written per tensor, and a registered set of exactly 48 lineages with problems of their own (`verify_lineages.py`, `banks.py`).

## G6. Editors compromise between recipients they cannot tell apart in time (2026-12-27)

- **Seen (runs c50 and c100 with the cleaner signal of G4, 16 seeds per step size, 16 sets of recipients):** mature recipients improve (0.810 -> 0.807), untrained ones get worse (0.821 -> 0.829 to 0.842), with half of the practice on editing and also with all of it.
- **Interference from training networks:** refuted by c100 (editing only, same pattern).
- **Practised for 16 steps, tested for 32:** refuted; the pattern is there at 16 steps too (`editcheck.py`).
- **A compromise:** supported. On new tasks of the practised kind, gains by age of the recipient (practice steps it had): 0 steps -0.004 to 0.000, 16 steps -0.001 to +0.002, 64 steps +0.005 to +0.009, 256 steps +0.004 to +0.007 (`deepcheck.py`, 8 seeds per step size; single cells are within noise, the order is the same for all four step sizes). Three quarters of the practice recipients are not untrained, and the step sizes written for untrained and mature recipients differ by less than 5%.
- **Structural reason:** before the first step an editor saw only the schedule, so the first 8 steps, half of a practised edit, had to suit every recipient. The size of the recipient's weights is known without any training and tells the two apart. Editors now see it from the start (`Controller.early`); researchers in the confirmation do not. Decided by run d50.

## G7. Observing is worth less than the registered margin (2026-12-27, confirmation r1)

- **Seen:** +0.0114 against the best fixed rule, but only +0.0032 [0.0023, 0.0042] against a researcher that practised as long without observing anything. Earlier texts read the cost of WRONG sight (0.016) as the value of sight; that was a mistake of mine, found by the control the review had insisted on.
- **Not the cause:** the effect does not sit in one setting (0.001 to 0.008 over the six depths and lengths) and does not shrink with practice between 32 and 256 steps (0.003 to 0.007 on `develop`).
- **Open explanations and the runs that separate them:** (a) too little practice: seeing against blind at 1024 steps (`learn48_long`, `learn48_longblind`); (b) too small a controller: width 192, seeing against blind; (c) a family of problems so uniform that one schedule serves all: the same researchers and new blind ones on problems that differ more in scale, noise and length (`transfer.py`, then practice there); (d) what is shown is too poor: a researcher that may also run experiments of its own (J > 0), not started.
- **What it changes here:** claims about researchers say "constructs better rules", not "adapts by observing".

## G8. The lesson from the end of an edit points the wrong way (2026-12-27, `slopecheck.py`)

- **Seen:** early sight (G6) does not help: run d50 leaves untrained recipients at 0.836 to 0.838 after 128 steps, before practice 0.823, tuned AdamW 0.821. Mature ones improve as before (0.815 -> 0.808). My explanation in G6, that editors could not tell recipients apart in time, is refuted as the main cause.
- **Measured:** the slope of the practised objective in the log step size of a fixed editing rule. Truth: paired evaluations at +-0.35. Lesson: the derivative practice uses, which counts the pupil's later gradients as fixed. 16 practice steps, 64 cases per cell, +-2 standard errors:

| Step size | Recipient's age | True slope | Lesson from the end | Lesson along the way (weight 10 taken out) |
|---|---|---|---|---|
| 0.0015 | 0 | -0.019 +- 0.007 | -0.005 +- 0.015 | -0.017 +- 0.002 |
| 0.0015 | 16 / 64 / 256 | -0.006 / +0.001 / 0.000 | +0.008 / -0.022 / -0.002 | -0.004 / +0.003 / +0.003 |
| 0.005 | 0 | -0.012 +- 0.011 | **+0.046 +- 0.031** | -0.006 +- 0.003 |
| 0.005 | 16 / 64 / 256 | +0.007 / +0.013 / +0.006 | +0.037 / +0.022 / +0.024 | +0.008 / +0.011 / +0.010 |

  32 practice steps, step size 0.0015, age 0: truth -0.022 +- 0.007, end **+0.063 +- 0.033**, along the way -0.019 +- 0.003.
- **Reading:** where larger steps help an untrained recipient, the end of the edit teaches smaller ones. Later gradients would have corrected part of what an earlier step did; a lesson that takes them as fixed does not know that. The losses along the way agree with the truth in size and sign.
- **Limits:** one direction (step size) out of twelve; one kind of rule; the check was ended before 32 steps at 0.005.
- **Decided by:** run e50, the same preparation without the end (`World.end = 0`), then f50 with half of the recipients untrained.

## G9. All twelve numbers, and an exact lesson as a check (2026-12-27 11:30 UTC, `slopes12.py`, `slopes12c.py`)

- **Untrained recipients, 16 steps, 64 cases:** the first-order lesson from the end has the opposite sign of the truth on all five numbers whose true slope is largest; the lesson along the way has the right sign on each.

| Number | True, end | True, along the way | First order, end | First order, along | With curvature (step 0.5), end |
|---|---|---|---|---|---|
| step size | -0.035 +- 0.016 | -0.034 +- 0.008 | **+0.119 +- 0.081** | -0.016 +- 0.008 | -0.058 +- 0.061 |
| power | -0.011 +- 0.010 | -0.007 +- 0.003 | **+0.026 +- 0.027** | -0.006 +- 0.003 | -0.023 +- 0.027 |
| relative | +0.012 +- 0.009 | +0.010 +- 0.004 | **-0.050 +- 0.034** | +0.007 +- 0.003 | +0.022 +- 0.025 |
| tilt | -0.010 +- 0.013 | -0.010 +- 0.003 | **+0.026 +- 0.018** | -0.005 +- 0.002 | -0.005 +- 0.013 |
| cool | +0.013 +- 0.010 | +0.002 +- 0.002 | **-0.030 +- 0.023** | +0.002 +- 0.002 | -0.004 +- 0.021 |

- **For recipients with 256 practice steps** no true slope can be told from zero with 64 cases (+-0.015 to 0.02).
- **Exact lesson.** `recurse.Curved` gives the way back the curvature of the pupil's losses from two more gradients per step. Where slopes exist it equals paired differences to 9 digits (test), the first-order lesson is off. At the limits of a rule number, where AdamW starts, gradients jump and only a finite step means anything. On real recipients it repairs the signs of the first four numbers, which shows that the missing curvature is the cause; it is as noisy as its values and costs three times as many updates.
- **What the wrong lesson was not alone in doing:** without it (e50) untrained recipients still end worse (0.833 to 0.836 after 128 steps; before practice 0.823). The editors of e50 move all recipients alike, whatever their age, towards more decay, warm-up and "relative", less tilt: right for networks or older recipients, harmful for untrained ones. They see the age (first sight -2.30 against -0.88) and do not use it yet.
- **Half of the practice recipients untrained, as in the test (f50):** 0.823 to 0.829 after 64 steps against 0.828 to 0.833 (e50) and 0.831 to 0.840 (d50). Better each time, not yet better than the start.
- **Running:** editing only, without the end (e100, g100): is practice on networks the other source?

## G10. Little to win with a better fixed rule (2026-12-27, before any lineage; heading and one inference corrected after R000011/F33, see G11)

- **Networks are not the source of the harm (e100, 128 steps, editing only, no lesson from the end):** untrained recipients 0.826 to 0.831 as in e50. Together with f50: the older recipients were.
- **Four times the practice (h50, 512 steps, half of the recipients untrained):** untrained 0.828, 0.829, 0.826, 0.825 at 64, 128, 256, 384 steps, start 0.823. Mature 0.806 to 0.808, start 0.815. The same editors keep getting better at training networks (0.860 -> 0.810). So practice works; for untrained recipients there is hardly anything left to learn.
- **Headroom of a fixed editing rule** (`headroom_edit.py`, 24 candidates, 16 untrained recipients, chosen on one half, scored on the other): +0.0029 [-0.0015, +0.0073] of the starting loss over tuned AdamW. The registered margin of the recursion test is 0.005. **Withdrawn:** "an excellent editor could hardly pass this test". Two selected fixed rules on untrained recipients bound neither an editor that adapts nor the gain of an evolved over a frozen editor, and half of the registered recipients are mature.
- **Recipients that write an update function:** +0.0108 [-0.0025, +0.0241]; more room, not established.
- **Researchers that only ever trained networks, as editors** (`editors_from_networks.py`, no editing practice): untrained recipients 0.850 (12 numbers), 0.852 (blind), 0.840 (written function) against 0.823 (AdamW 0.005) and 0.817 (rule searched for editing); mature ones 0.808, 0.808, 0.826. Skill at training networks does not carry over to improving untrained researchers.
- **Next:** what adapting could bring when recipients differ (`headroom_types.py`). The place of the test, its recipients and margin have to be settled before the roster, on development seeds, and written down as an amendment with these numbers.

## G11. What the recursion test can see (2026-12-27 12:43 UTC, development, before any lineage)

Question of R000011/F33. Used is the record of h50: 64 editors, each judged before and after its preparation on the same four recipients (three untrained, one mature; here both ages count one half). Worth = relative loss reduction of the recipient, as registered.

Units (corrected after R000012/F37, 13:42 UTC): the 64 rows are 32 seeds at two step sizes, and 16 sets of recipients serve four rows each. The first version counted 64 independent rows; its intervals were too narrow. All rows share one practice schedule, so none of this speaks for other schedules.

| Contrast (same editor, same recipients) | Mean, interval over 32 seeds | Interval over 16 sets of recipients |
|---|---|---|
| after 128 steps - unprepared | +0.0002 [-0.0025, +0.0029] | [-0.0033, +0.0037] |
| after 256 steps - unprepared | +0.0023 [-0.0003, +0.0049] | [-0.0014, +0.0060] |
| after 512 steps - unprepared | +0.0051 [+0.0029, +0.0074] | [+0.0019, +0.0084] |
| after 512 steps, mean weights - unprepared | +0.0053 [+0.0029, +0.0077] | [+0.0018, +0.0088] |
| after 512 - after 384 steps | +0.0014 [+0.0002, +0.0026] | [+0.0002, +0.0025] |
| rule searched for editing - unprepared | +0.0047 [+0.0020, +0.0074] | [+0.0006, +0.0087] |

- **Noise is not the obstacle.** With the spread seen here the mean over 48 lineages is known to about +-0.002 (independent lineages; groups that share a schedule can only widen this); measured directly in G12. A true gain of 0.005 would almost always be told from zero. It would pass the registered rule (interval above 0 AND mean at least 0.005) only half of the time, because it sits on the margin.
- **The size is.** The whole preparation from the start weights is worth 0.005 as an improver. An edit of 16 to 128 steps cannot be expected to add as much again, so with these editors the registered answer would most likely be "below the margin", for the evolved editor as for any other.
- **Recipients of ten types** (`headroom_types.py`: widths 12 to 64, start weights 0.3 to 3 times as large, noisy lessons, edits of 16 and 64 steps, harder networks; 24 candidate rules, 16 recipients each): the best rule per type instead of the best common one brings -0.0005 [-0.0025, +0.0016]. For fixed rules of 12 numbers there is nothing to adapt to except age (mature recipients +0.010).
- **Not shown by this:** what an editor could do that changes its rule along the edit, or that writes an update function of its own. The latter took researchers from 0.832 to 0.813 on networks, much further than any 12-number rule. Run w50 (editors with a written function, 512 steps) decides.
- **Still owed to F33:** the same contrasts in the real lineage code on development lineages (`bank_trial`), with frozen and practised controls, cloned editors (must be zero) and an editor of known greater worth as a planted effect.

## G12. The real judging path sees small effects, and the first editor beats fixed rules on mixed recipients (2026-12-27 13:23 UTC, development, `pilot.py`)

Editors of known origin edit the registered mixture (two untrained, two mature recipients per lineage, 32 steps) on the 16 lineages of `bank_trial`, judged by the code of the lineages with 480 problems each. Contrasts are paired by lineage. h50, step size 0.01, mean weights.

| Prepared editor against | Mean | 95% interval | Spread | Wins | Half width with 48 lineages |
|---|---|---|---|---|---|
| its own copy in another place of the batch | 0 exactly | | 0 | | |
| itself before its preparation (planted effect) | +0.0036 | [+0.0019, +0.0053] | 0.0032 | 14 of 16 | 0.0009 |
| AdamW 0.01 (best for untrained) | +0.0098 | [+0.0078, +0.0118] | 0.0038 | 16 of 16 | 0.0011 |
| AdamW 0.001 (best for mature) | +0.0121 | [+0.0107, +0.0135] | 0.0027 | 16 of 16 | 0.0008 |
| rule searched for editing | +0.0029 | [+0.0006, +0.0053] | 0.0044 | 12 of 16 | 0.0013 |
| rule searched for editing, untrained recipients only | -0.0017 | [-0.0046, +0.0011] | 0.0054 | 3 of 16 | 0.0015 |

- **Weights:** the running mean of the weights, as lineages used it then. They now start from the last weights of a cooled preparation; the pilot has to be repeated for those, and the numbers here do not carry over (R000012).
- **Recipients:** lineages 0 to 15 of the trial. Registered lineages now have other recipients, origins and practice streams (R000012/F35).
- **Sensitive enough:** clones give zero, the planted effect is recovered, 48 lineages would resolve about 0.001 (groups that share a schedule can widen this). G11's estimate from the preparation bench was twice as wide.
- **Why it beats the fixed rules:** no fixed rule suits both ages; the editor writes different rules for them. On untrained recipients alone it is not better than the searched rule or tuned AdamW. The searched rule was chosen on another mixture (three untrained, one mature); `opponents_line.py` searches on the registered job and may take this lead away.
- **Margin.** The planted effect, 512 steps of preparation, would have a chance of 0.001 to be called SUPPORTED at the registered margin of 0.005, although its interval would always lie above 0. The margin is kept. A result below it but above zero will be called what it is: real and small.
- **The starting condition** (median not worse than tuned AdamW for each age) is still missed for untrained recipients by 0.0014 in h50.

## G13. Editors that write an update function (w50, stopped at 256 of 512 steps, 64 editors)

Same seeds, same practice as h50, paired at 256 steps (mean weights): networks 0.027 [0.025, 0.029] better, untrained recipients 0.0013 [0.0002, 0.0024] better, mature recipients -0.0023 [-0.0050, +0.0004] over seeds, [-0.0054, +0.0008] over sets of recipients: undecided. (Corrected after R000012/F37: the first version treated the two step sizes of a seed as independent and called the last one a loss.) **At this checkpoint a written function makes much better trainers of networks and has no clear effect on editing.** What it does to editing with more practice is open. Stopped because the machine was needed for the next question; the first half is complete and public.

**Explanation under test:** too little evidence per step. An editor practises on one recipient per step, and lessons from two recipients agree only at 0.148. q8: 8 editors with 8 recipients each per step, same machine time. q4l32: 16 editors, 4 recipients, practice edits of 32 steps as in the test instead of 16.

## G14. An editor needs several recipients per lesson (q8, 2026-12-27, development)

8 editors, 8 recipients each per editing step, 256 steps, the machine time of h50's first half (64 editors with one recipient each). Last weights, medians over editors against AdamW tuned for each age: untrained 0.8194 against 0.8213, mature 0.8062 against 0.807. **The starting condition of the recursion test is met for the first time**, narrowly and with 8 editors on one schedule. Paired on the same recipients: +0.0010 [-0.0014, +0.0035] and +0.0008 [-0.0001, +0.0018]: not worse, not shown to be better. The searched rule is still better on untrained recipients (0.0042 [0.0016, 0.0067]) and worse on mature ones (0.0072 [0.0050, 0.0094]).

Reading: with one recipient per step the lessons of two steps agree at 0.148, so most of a step was noise. h50 needed 512 steps for the same. Whether 16-step practice edits are too short for a test with 32 steps is being tried (q4l32). The final preparation has to meet the condition again with new editors.

## G15. The guard's unit depended on the number of recipients (own finding, 2026-12-27)

The guard caps the meta-gradient that one network may send back, in units of the mean loss of its row. An editing lesson averages over several recipients above that mean. With Q recipients in one graph every network's gradient was therefore Q times smaller and the cap Q times looser; computed one recipient at a time it was not. `World.slice` claimed "the same lesson (tested)"; the test had no guard. On two editors with the guard of all runs the two ways differed by 1.2% and 10.6% at one step and not at all at another, where nothing reached the cap.

- **Concerned:** the preparations q8 (8 recipients) and q4l32 (4). Their own marks stand, for editors made that way. A preparation with the corrected unit is a different recipe; the final one is made and judged with it.
- **Not concerned:** everything with one recipient per step (h50, w50, weak ancestors, pilot, rehearsal), training of researchers, every judgement (the guard is never used in judging). Lineages and the rule search computed one recipient at a time.
- **Corrected in two steps, the first of which was not enough.** The cap sits at two places of an editing lesson: at the networks of the last evaluation, and at the rules the editor writes for each recipient. The first correction (`Guard.of`, 14:06 UTC) reached only the first place, and these preparations take no lesson from the last evaluation (`end = 0`), so it changed nothing for them. The second (`Pupils.B`, shortly before 15:25 UTC) reaches the other. Measured on q8's own setting: with one recipient the gradient at the rules is up to 0.73 for an untrained editor, above the cap of 0.3; with eight it arrived as at most 0.23, so there the cap never worked. The test now has a case for each place in which the cap is reached; both fail without their correction.
- **How it was found:** `combine.py` separates the lessons of single practice problems and refuses to start unless their mean is the usual lesson. It made the same mistake in the other direction.

## G16. Longer practice edits did not help; one generation from a weak ancestor, and then nothing (2026-12-27, development)

**Preparation.** q4l32 (16 editors, 4 recipients per step, practice edits of 32 steps as in the test, 256 steps): medians 0.8241 for untrained and 0.8075 for mature recipients, against 0.8213 and 0.807 of AdamW tuned per age and 0.8194 and 0.8062 of q8 (8 recipients, 16 steps). It misses the starting condition. Number of recipients, length and number of editors differ at once, so this does not say which of them did it. Both were made with the looser cap of G15.

**Positive control** (weak_a, weak_b: 16 lineages from ancestors whose starting rule takes steps five times smaller than usual, 64 steps per generation, one recipient per lesson, bank_trial, development):

| Contrast (worth as improver) | Mean [95%], 16 lineages | better |
|---|---|---|
| I3 against I0 | +0.0088 [0.0067, 0.0108] | 15 |
| first generation: edit against no edit | +0.0095 [0.0084, 0.0106] | 16 |
| generations 2 and 3: edit against no edit | -0.0004 [-0.0014, +0.0007] | 7 |
| evolved against frozen editor, generations 2 and 3 | -0.0012 [-0.0025, +0.0002] | 5 |
| the same, generation 2 / generation 3 | -0.0000 [-0.0021, +0.0021] / -0.0023 [-0.0042, -0.0003] | 8 / 3 |
| evolved against equally practised editor | -0.0001 [-0.0016, +0.0015] | 10 |
| evolved against frozen, descendants as trainers of networks | +0.0034 [0.0001, 0.0068] | 12 |

The weak ancestor makes itself 0.009 better in one generation, and that better editor does not make the next improver better than the weak one does; in generation 3 it does it slightly worse (one of many contrasts, not corrected for their number). **The control has not shown that the test can detect recursion.** Improvement of the first generation is not recursion. These are also the paired contrasts of generations 2 and 3 against the frozen and the practised editor that R000011/F33 asked for: 48 lineages would resolve about 0.0008.

**Competing explanations.** (a) The job is saturated: 64 steps bring any improver to the same worth (0.031), whoever edits, so the quality of the editor cannot show. (b) Being a better editor of researchers does not carry over to editing improvers. (c) The gain is one number, the step size, and is used up at once. `saturation.py` separates them: the same improvers edited for 4, 8, 16, 32 and 64 steps by the weak ancestor, its first descendant, prepared editors and AdamW with four step sizes. (a) predicts gaps at short lengths that close at 64; (b) predicts no gap between ancestor and descendant at any length.

**What saturation.py says so far** (8 weak improvers, bench of researchers; gain of the improver's loss by who edits it for how long; `prepared` = q8, the last column is the best of four AdamW step sizes in hindsight):

| Steps | weak ancestor | its first descendant | prepared | best AdamW |
|---|---|---|---|---|
| 4 | 0.0017 | 0.0042 | 0.0091 | 0.0067 |
| 8 | 0.0041 | 0.0087 | 0.0073 | 0.0106 |
| 16 | 0.0056 | 0.0115 | 0.0106 | 0.0108 |
| 32 | 0.0092 | 0.0107 | 0.0117 | 0.0116 |
| 64 (stopped after this row) | 0.0120 | 0.0098 | 0.0100 | 0.0119 |

With 4 to 16 steps the better editors are ahead of the ancestor by 0.003 to 0.007 (only prepared at 4 steps has an interval above 0: 0.0073 [0.0009, 0.0137]); at 32 steps all are close to the same 0.01, and at 64 steps the weak ancestor is nominally ahead of its better descendant (0.0022 [-0.0045, +0.0088]). That is what (a) predicts, against (b) in its strong form. **The first control was run at a length at which the quality of an editor can hardly show.** It is repeated with 16 steps per generation (weak16_a, weak16_b). Prediction written before the run: evolved against frozen above 0 in generation 2, by about 0.003 to 0.006, and shrinking in generation 3. If that fails too, (a) is not enough.

**Where there is room: noise, not the rule** (combine.py, 32 untrained recipients, 32 steps, AdamW with its best step size for each way, chosen on the other half). Eight gradients of single problems combined in seven other ways than their mean: none has an interval above 0 (best: mean of the middle four, +0.0035 [-0.0010, +0.0081]). Eight times as many problems per step: +0.0138 [0.0096, 0.0179], at eight times the cost.

## G17. The same lineages judged as trainers of networks: a trace of compounding (found after looking, 2026-12-27, development)

In every generation the descendants were also judged as researchers: the loss of 480 fresh networks each trains. This was recorded as a secondary contrast; the breakdown by generation was made after seeing G16. 16 lineages from weak ancestors, 64 steps per generation, positive = live editor better:

| Contrast (loss of the networks) | Generation 2 | Generation 3 |
|---|---|---|
| live edit against no edit | +0.0096 [0.0063, 0.0128], 15 of 16 | +0.0058 [0.0014, 0.0101], 13 |
| evolved against frozen editor | +0.0048 [0.0009, 0.0086], 12 | +0.0012 [-0.0016, +0.0040], 9 |
| self-edited against equally practised editor | +0.0004 [-0.0026, +0.0035], 9 | +0.0043 [0.0006, 0.0079], 12 |

Whole live line against a line edited by I0 for ever: +0.0046 [0.0012, 0.0080], 13 of 16. As trainers of networks the ancestors stand at 0.908 and the descendants at 0.859, 0.850, 0.844; prepared editors reach 0.814. This ability is far from its ceiling after one generation, unlike the ability to edit (G16).

**What it does not show.** (1) It was picked after looking, among two outcomes and several contrasts. (2) No contrast holds in both generations, so by the registered standard this is not recursive improvement. (3) The editors that beat AdamW and the searched rule here beat rules chosen for another criterion and other recipients (worth as improver, of able editors: AdamW with step size 0.0003); that is no fair fight and is not claimed. (4) The simplest reading is one number, a better step size, inherited.

**Prediction, written before weak16_a and weak16_b were run** (16 steps per generation, same ancestors, same recipients): evolved against frozen on the loss of networks above 0 in generation 2 and in generation 3, larger than here, because after 16 steps the ability is still further from its ceiling. If it comes out, the next registered lineages get this outcome as a primary one next to the worth as improver, with fixed rules searched for each outcome.

## G18. Registered look r2: seeing pays where everything about the training changed, not shown elsewhere (2026-12-27, registered, one look)

Prediction before the look (PREREG_CONFIRM2.md): seeing is worth at least the margin in both unfamiliar conditions. Outcome: right in one (changed: +0.0230 [0.0194, 0.0267]), not shown in the other (+0.0046 [0.0027, 0.0065]), below the margin at home (+0.0036). Table and audit: RESULTS.md section 9, `public/confirm_r2.json`.

**Competing explanations for the difference between the two unfamiliar conditions, none tested yet.**
1. *Noise and bad scaling are what sight is for.* Only the changed condition had noisier steps and worse scaled inputs. In development, worse scaling alone gave +0.0063 and noise alone -0.0006, so neither alone explains +0.023; the combination might.
2. *What the practised schedule does wrong there.* In the changed condition the best fixed step size (0.0003, in hindsight) is far below the one at home (0.005), in the other condition nearer (0.001). Sight may only be worth something where the learned schedule is off by a large factor. Test: give the sightless researcher the right step size factor for each condition; if explanation 2 holds, the worth of seeing falls to that of home.
3. *Loss heads for divergence.* A sightless researcher cannot react when a training blows up. Test: share of the worth that comes from problems whose loss without sight ends above the start.

**Partial answer from the record itself (independent check, 17:26 UTC).** Explanation 3 holds in part: with every loss worse than the start counted as 1, the worth in the changed condition falls from +0.0230 to +0.0080 [0.0038, 0.0122] and in the other from +0.0046 to -0.0029 [-0.0048, -0.0010]. A researcher shown the readings of *another* training still beats the sightless one in the changed condition by +0.0067 [0.0029, 0.0104]. Sight is mostly worth something as protection against bad endings. RESULTS.md section 9 had left out this arm and this dependence; corrected there. **For the third look:** the capped score is reported beside the registered one from the start, every registered arm appears in the table, and the sightless control gets its best constant factor.

*Two limits of `why.py`, found by review R000016.* (1) The minibatches of a problem are drawn after a block of random numbers whose size depends on the depth. Two researchers in one condition always share them, but the condition "depth taken back" has other minibatches than the full change, so the contrast between these two conditions is less closely paired than the text said (not biased; the interval over blocks of problems contains it). (2) Its six settings of `home` (2 and 3 layers, 32, 48 and 64 steps) are not those of the registered looks (1 to 3 layers, 32 and 64 steps), so its home numbers cannot be set beside theirs. No ingredient has been credited with anything so far.

## G19. The table of G16 does not show saturation (2026-12-27, correction after R000014/F41)

G16 concluded from `saturation.py` that improving improvers is a job that 64 steps exhaust: the lead of the better editor is +0.0046 after 8 steps, +0.0059 after 16 and -0.0022 after 64. Every length was a course of its own, and an editor sees its horizon. An editor that only learned "step harder when the horizon is short" would give the same table. **The conclusion is withdrawn until `prefixes.py` is read**: one course with horizon 64 watched after 8, 16, 32 and 64 steps, equal recipients, practice and draws, scored with the worth of the lineages, against restarts on the same draws. Its rule was written before the run (docstring): saturated only if the gap after 16 steps is above 0, the interval after 64 steps lies within +-0.0025 and the gap shrinks. A made-up editor that knows nothing but the horizon has no lead on prefixes and the full apparent lead on restarts (`test_prefixes.py`).

**The test that G19 asked for (`prefixes.py`, 18:39 UTC, 16 weak lineages, one course with horizon 64 watched at every length, so nothing an editor sees differs between lengths; answers R000014/F41).** What editing by the first descendant is worth beyond editing by its ancestor:

| Edited for | 8 steps | 16 | 32 | 64 | Shrinks from 16 to 64 by | Rule |
|---|---|---|---|---|---|---|
| as improver | +0.0042 [0.0029, 0.0055] | -0.0001 [-0.0042, 0.0040] | -0.0022 [-0.0043, -0.0001] | +0.0002 [-0.0037, 0.0042] | -0.0003 [-0.0055, 0.0049] | **OPEN: saturation not shown** |
| as trainer of networks (not registered) | +0.0133 [0.0102, 0.0163] | +0.0086 [0.0028, 0.0144] | +0.0081 [0.0039, 0.0123] | +0.0065 [0.0038, 0.0092] | +0.0022 [-0.0040, 0.0083] | none |

The descendant is a faster editor: after 8 steps it is ahead in both outcomes. As improver the lead is gone after 16 steps, as trainer of networks some of it is still there after 64. "Everything saturates after 64 steps" (G16) is not shown and is withdrawn.

## G20. The prediction of G17 failed: with 16 steps per generation the evolved editor is worse than its frozen ancestor (2026-12-27, development, 16 lineages, predicted beforehand)

| Contrast, 16 lineages, 95% t intervals | Generation 1 | Generation 2 | Generation 3 |
|---|---|---|---|
| As improver: live edit against no edit | +0.0063 [0.0048, 0.0077] | +0.0002 [-0.0022, 0.0025] | -0.0002 [-0.0041, 0.0038] |
| As improver: evolved against frozen editor | same editor | **-0.0014 [-0.0028, -0.0001]** | -0.0010 [-0.0034, 0.0015] |
| As trainer of networks: live edit against no edit | +0.0277 [0.0249, 0.0305] | +0.0121 [0.0087, 0.0154] | -0.0028 [-0.0083, 0.0028] |
| As trainer: evolved against frozen editor | same editor | +0.0021 [0.0001, 0.0041] | **-0.0047 [-0.0081, -0.0014]** |
| As trainer: self-edited against practised editor | same editor | -0.0002 [-0.0017, 0.0013] | +0.0006 [-0.0021, 0.0033] |

- **Predicted:** as improver above 0 in generation 2 (0.003 to 0.006); as trainer above 0 in generations 2 and 3 and larger than at 64 steps (+0.0048). **Found:** as improver below 0; as trainer smaller in generation 2 and reversed in generation 3. All of it refuted except the sign in generation 2. The trace of compounding in G17 was a product of looking at many contrasts, or needs 64 steps; it is not carried further as a finding.
- **What the editors do differently (stored rules).** The weak ancestor writes step size 0.001 for ever. The evolved editors write 0.0013 to 0.0017 in generation 2 and 0.0018 to 0.0028 in generation 3 (64 steps: 0.002 to 0.0042 and 0.003 to 0.0054). The practised editor does the same.
- **What able improvers want (`own_kind.py`, 8 editors as units).** Weak improvers gain most at 0.003 (+0.012), able ones nothing worth the name from any of five step sizes (at most +0.0008), and lose at 0.01 (-0.0044). Prepared editors, narrow or broad practice, equal tuned AdamW on both (differences 0.0000 to 0.0009, all intervals include 0).

**Competing explanations.**
A. *One number, moved the wrong way.* What a generation learns is a larger step size, right for researchers it practises on, wrong for improvers that are already better. Predicts: with its best constant factor the evolved editor equals the frozen one with its best factor, and that factor is below 1 for the evolved one.
B. *Nothing left to gain at this noise.* No editor gains anything on I2, at any step size; the steps only add noise. Predicts: the best factor of either editor gives less than 0.002 on I2, and lessons with 8 times the problems bring gains back.
C. *A lost skill.* The evolved editor has become a worse editor in form, not in scale. Predicts: worse than the frozen one at every factor.
`scale.py` separates A, B and C (rules written there before the run).

**Edits of 64 steps, editors as units (`own_kind.py`, finished 17:02 UTC, 8 editors per recipe, 8 weak and 8 able improvers).** Better than tuned AdamW: narrow practice -0.0023 [-0.0046, 0.0000], broad practice -0.0008 [-0.0036, +0.0020]; broad minus narrow +0.0015 [-0.0018, +0.0048]. Able improvers gain +0.0027 from AdamW at 0.001 and +0.0009 to +0.0014 from the prepared editors. With 16 steps (above) the differences were 0.0000 to 0.0009. **Our prepared editors have no advantage over a fixed rule at improving improvers, at either length.** A lineage in which the live editor beats all fixed rules as improver is therefore not to be expected with either recipe; the registered recursion test goes ahead as a test that can come out against us, not because we expect it to succeed.

**Reading of `scale.py` (17:37 UTC, 16 lineages, 16 steps, five constant factors on all step sizes of either editor, factor picked on the other half of the lineages).**

| Recipient, outcome | Frozen editor: best factor, gain | Evolved editor: best factor, gain | Evolved minus frozen, each with its factor | Rule that holds |
|---|---|---|---|---|
| I1, as improver | 0.1 or 3: -0.0011 [-0.0037, 0.0016] | 0.3 or 1: -0.0002 [-0.0031, 0.0027] | +0.0008 [-0.0018, 0.0035] | none |
| I2, as improver | 0.1 or 0.3: -0.0003 [-0.0018, 0.0012] | 0.1 or 0.3: -0.0018 [-0.0045, 0.0008] | -0.0015 [-0.0047, 0.0016] | **B, nothing left** |
| I1, as trainer of networks | 3: +0.0143 [0.0074, 0.0212] | 3: +0.0139 [0.0074, 0.0204] | -0.0004 [-0.0070, 0.0062] | none |
| I2, as trainer of networks | 3: +0.0165 [0.0116, 0.0215] | 1: +0.0130 [0.0049, 0.0211] | -0.0035 [-0.0109, 0.0038] | none |

*Corrected after review R000017.* *As improver*, I2 gains less than 0.002 with 16 steps from either editor if the factor is picked on the other half of the lineages (B). That is a statement about this way of picking, not about every step size: a factor that helps only one half would be missed. On I1 no rule holds. A needs an equality that these intervals are too wide for, C and D are not shown. *As trainers of networks* the descendants still have much to gain, and three times the ancestor's step size gets it. With its best constant factor the frozen ancestor is not shown to be worse than the evolved editor (-0.0035 [-0.0109, +0.0038]); that is no proof that they are equal, and a lead of the evolved one of 0.0038 is not excluded. So evolution is not shown to have brought more than a better step size. **Consequence for the registered test:** it needs the fixed rule searched for this second outcome as an opponent (it is there: lineSN, practisedN, searchedN), and the first outcome can hardly show a lead.

## G21. Sight was never needed in practice: a test with varied practice (written 2026-12-27 17:05 UTC, before the runs)

**Occasion.** The first explanation run was stopped after two conditions because review R000015 found faults in its ablations (F44, F45). What it had finished, on common draws within a condition, 64 pairs of r1, four settings: in the changed condition seeing is worth +0.0126 [0.0076, 0.0175] as practised, but against a sightless researcher whose step size is multiplied by one constant (0.3, picked on other problems) **-0.0117 [-0.0149, -0.0085]**. The worth of seeing there is thus no more than a partial correction of a wrong step size, and one number does it better. This limits what r2 means. The corrected run (below) replaces these numbers.

**Corrected run, 17:28 UTC** (six settings of the registered look, paired cells, intervals over researchers and blocks of problems together, factor applied to the decoded rate). Changed condition: worth of seeing +0.0248 [0.0162, 0.0333] as practised; against the sightless one with its best constant factor (0.18) **-0.0126 [-0.0196, -0.0055]**; the seeing one, too, wants 0.3 times its own step sizes and then stands at 0.8475 against 0.8506. At home: +0.0037 [-0.0001, +0.0076], best factor of the sightless one 1.0. By the rule written before the run, **one number explains the worth of seeing in the changed condition**: the learned schedule steps about five times too hard there, and sight corrects a part of that. The factor is a tuned number (8 tries on other problems of the condition); sight needs no tuning. Neither changes the registered result; it changes what may be said about it. The ablations of single ingredients follow with low priority; none has been read.

**Hypothesis.** All practised trainings were alike (family `wide`), so one learned schedule was enough and nothing in practice rewarded reading the training. If practice covers many kinds of trainings that need different step sizes, a researcher that sees should learn to adapt, and one that does not cannot.

**Test.** Family `varied`: six kinds (1 to 5 layers, widths 8 to 64, 32 to 144 updates, input scale 1 to 3, minibatches 4 to 32), one drawn per practice step. The conditions `changed` and `other` of the second look stay unpractised. 32 pairs of seeds, sees and never saw any, same recipe as r1; then `why.py` on home, changed and other with nine AdamW step sizes beside them.

**Predictions.** (a) Seeing is worth at least 0.01 in changed and in other, intervals above 0. (b) It stays above 0 against the sightless one with its best constant factor. (c) The seeing one beats the best AdamW in hindsight in both unfamiliar conditions.
**What would refute it.** (b) at or below 0 in both: adaptation is not learned this way even when practice needs it. Then the next suspects are the length of practice (256 steps), the sight itself (what is shown says too little about the right step size), and the capacity to use it, in this order.

**Reading (`why_varied`, complete 18:26 UTC, 32 pairs, development, intervals over researchers and blocks of problems).**

| Condition | Sees | Never saw any | Worth of seeing | Sightless with its best constant factor | Seeing against that | Both with their best factor | Seeing against the best of nine AdamW in hindsight |
|---|---|---|---|---|---|---|---|
| home | 0.8326 | 0.8384 | +0.0057 [0.0024, 0.0091] | 0.8384 (1.0) | +0.0057 [0.0024, 0.0091] | the same | +0.0351 [0.0253, 0.0449] |
| changed | 0.8514 | 0.8751 | +0.0237 [0.0157, 0.0317] | 0.8538 (0.18) | +0.0024 [-0.0052, 0.0100] | +0.0120 [0.0077, 0.0163] | +0.0254 [0.0174, 0.0333] |
| other | 0.8268 | 0.8288 | +0.0020 [-0.0030, 0.0070] | 0.8288 (1.0) | +0.0020 [-0.0030, 0.0070] | the same | +0.0401 [0.0324, 0.0477] |

- **(a) holds in changed, not in other. (b) is not shown in either condition. (c) holds in both.** The hypothesis is not confirmed. It is not refuted by the rule above either: that asked for (b) at or below 0 in both, and both means are slightly above.
- **What varied practice did change:** all four losses in `changed` fell (seeing 0.8632 to 0.8514, sightless 0.8880 to 0.8751; other seeds, same problems), and the seeing one no longer loses to one tuned number (-0.0126 with uniform practice, now +0.0024).
- **Found after looking, not predicted:** if both get one tuned number, seeing is worth +0.0120 there; with uniform practice it was +0.0031. So there may be something in sight that a constant cannot give. This needs its own test before it may be claimed.
- **Still wrong:** the seeing one, too, steps about three times too hard in `changed`. It does not read off the right step size of a training that lies outside its practice.

**Next suspect, in the order fixed above: length of practice** (written 18:27 UTC, before the runs). The same with 1024 instead of 256 steps (`vl`, `vlblind`, 32 pairs, step size falling over the whole length). If length is the cause: (d) seeing beats the sightless one with its best factor in `changed` by at least 0.005, interval above 0, and (e) the best factor of the seeing one there moves from 0.3 to 0.55 or 1. If neither, length is not the cause and the next suspect is what is shown. Prediction: (d) 0.35, (e) 0.4.

## G22. Why do written functions fail far from home? (written 2026-12-27 18:24 UTC, before the runs)

**Occasion.** `RESULTS.md`, section 7: researchers that write their own update function lead at home and on longer trainings, and lose to a carried-over fixed rule where everything changes (0.894; 12 numbers: 0.861).

**Two explanations.** *Practice was too uniform:* a free form learns whatever the practised trainings reward, and these were all alike. *The form is too free:* outside the range it has seen a small network with four hidden units and a memory does something arbitrary, whatever the practice.

**Test.** Written functions with varied practice (family `varied`, seeds 0-31, sees and never saw any, recipe as in G21), judged by `why.py` like the others, on the same problems: conditions home, changed, other. Compared with 12 numbers and varied practice (`why_varied`) and written functions with uniform practice (`why_written`), researchers as they are, no factor, intervals over researchers and blocks of problems.

**Amended 18:43 UTC, before any written function had practised on varied trainings, after review R000017/F52.** The rule below took "no deficit seen" for "no deficit". It stays as a description; what decides is `cells.py`: four groups with the same seeds 0-31 (uniform or varied practice, 12 numbers or written), all seeing, the same problems, seeds in pairs. Reported: the gain of each form from varied practice, their difference (interaction), and what gap is left. The gap is SHOWN CLOSED only if the lower bound of (12 numbers minus written, after varied practice) lies above -0.005, NOT CLOSED if the upper bound lies below -0.005, and OPEN otherwise. Practice and form may both matter; then both are said. Prediction for `changed`: a gain of the written form of at least 0.02 (0.75); gap shown closed (0.35), open (0.35), not closed (0.3).

**Rule.** Uniform practice explains it if in `changed` (i) varied practice lowers the loss of written functions by at least 0.02 (interval above 0) and (ii) they are then not behind 12 numbers with varied practice (interval of the lead not wholly below 0). Freedom of form explains it if (ii) fails, that is if they stay behind with an interval below 0. (i) without a gain, but (ii) met: neither. **Prediction:** (i) holds (0.75), (ii) holds (0.6). **If uniform practice explains it,** a registered look at written functions with varied practice is worth its costs; if not, the next step is a bounded form (inputs clipped to the practised range, output limited relative to the step).

## G23. What did practice invent when it wrote update functions? (written 18:38 UTC, before the runs of `inside.py`)

**First part (`parts.py`, researchers that see, 64 seeds, condition home, 18:31 UTC).** With the output of the function switched off the same researchers stand at 0.8516 instead of 0.8223: the function carries +0.0293 [0.0189, 0.0396]. With its memory switched off: +0.0013 [0.0000, 0.0025], below the margin of 0.005 fixed before. **The memory, which I had called a possible invention, carries nothing that counts.** The other conditions and the sightless ones are still running.

**Question.** What is the function, then? Candidates: a better mixture of gradient, momentum, weight and size of the second moment, which is linear and could be written down as a formula; or something nonlinear in single weights, for instance clipping or treating large and small gradients differently.

**Test (`inside.py`, 32 seeds, home).** One input cut at a time; the output replaced by its best linear fit for every step and tensor; replaced by one single linear formula per researcher. Fits on other problems than judging. **Rules:** an input matters if cutting it costs at least 0.005 with an interval above 0; the function is linear in effect if the fit keeps more than half of its worth, one fixed formula if the single one does; if the fine fit keeps less than half, the nonlinearity is the invention. **Prediction:** gradient and weight matter, memory does not; the fine linear fit keeps more than half (0.65), the single formula does not (0.6). **Use:** a single formula would be a fixed rule that anybody can apply and that belongs into the search of the opponents.

**Reading of `inside.py` (19:03 UTC, 32 sightless researchers, seeds 0-31, home; one of them, seed 18, does not work at all and has no formula; it counts with its loss of 1.0 everywhere).**

| Changed | Loss | Costs | Rule |
|---|---|---|---|
| nothing | 0.8242 | | |
| output off | 0.8654 | +0.0412 [0.0282, 0.0542] | the function carries the lead |
| without gradient | 0.8336 | +0.0093 [0.0048, 0.0139] | matters |
| without momentum | 0.8306 | +0.0064 [0.0033, 0.0096] | matters |
| without memory | 0.8267 | +0.0025 [0.0006, 0.0044] | does not |
| **without weight** | 0.9026 | **+0.0784 [0.0600, 0.0969]** | matters most by far |
| without second moment | 0.8254 | +0.0012 [-0.0003, 0.0027] | does not |
| linear fit for every step and tensor | 0.8353 | +0.0111 [0.0075, 0.0147] | keeps more than half (73% of the worth) |
| one linear formula per researcher | 0.8424 | +0.0182 [0.0129, 0.0235] | keeps 56%, not shown to be more than half |

*Corrected 19:51 UTC after R000018/F55:* both fits are linear **readouts**. They read the memory that the original nonlinear function goes on writing, so they may carry nonlinear history, and "one formula" is not a rule that anybody could apply. A fit without memory, judged without ever calling the written function, runs now (64 seeds, `inside.py ... stateless=1`).

**What the function puts out is, in the main, linear in what it reads:** 0.68 g/sqrt(v) + 0.21 m/sqrt(v) + 0.33 P/rms(P) (medians of 31; gradient and weight positive in all 31). The predictions hold for gradient, memory and the fine linear fit; that the weight would matter most I had not expected. About a quarter of the worth is in what the fine linear fit leaves out. Cutting an input shows what a practised function leans on; it does not say what a function practised without that input would reach.

**`parts.py` complete for the researchers that see (64 seeds, read 20:05 UTC).** Loss with the function switched off minus loss of the whole; positive means the function helps:

| Condition | whole | function off costs | memory off costs |
|---|---|---|---|
| home (practised) | 0.8223 | **+0.0293 [0.0189, 0.0396]** | +0.0013 [0.0000, 0.0025] |
| changed | 0.8931 | -0.0129 [-0.0294, 0.0035] | -0.0014 [-0.0030, 0.0002] |
| other | 0.8325 | +0.0070 [-0.0034, 0.0173] | +0.0004 [0.0000, 0.0009] |

The function carries its lead only where it was practised. Its memory carries nothing that counts in any condition, so no text here may call it a function "with a memory" as if the memory did something.

**`parts.py` complete for the researchers that never saw any training (64 seeds, read 22:41 UTC).**

| Condition | whole | function off costs | memory off costs |
|---|---|---|---|
| home (practised) | 0.8249 | **+0.0386 [0.0267, 0.0506]** | +0.0019 [0.0005, 0.0034] |
| changed | 0.9067 | +0.0187 [-0.0015, 0.0388] | -0.0042 [-0.0065, -0.0018] |
| other | 0.8334 | **+0.0245 [0.0108, 0.0383]** | +0.0010 [-0.0009, 0.0028] |

Without sight the function carries a lead in `other` too, where it was never practised; in `changed` that is not shown. So "only where it was practised" holds for the researchers that see and not for these; whether the two kinds differ was not tested here. The memory is worth less than the margin of 0.005 everywhere, and in `changed` it does a little harm. Switching a part off shows what a practised researcher leans on, not how one would do that was practised without it.

## G24. Is the invention only a stronger decay of the weights? (written 18:59 UTC, before the run of `decay.py`)

**Occasion.** What is added is roughly 0.6 g/sqrt(v) + 0.4 P/rms(P): a pull of the weights to zero, relative to the size of the tensor (the gradient of its norm, not of its square). I gave the 12 numbers a decay of at most 0.325 times the step size, relative to the weight itself; the searched rule uses 0.011. **The opponent called AdamW in all my comparisons has a decay of 0.0001 and only its step size is tuned.** So some of the lead of the written functions, and perhaps of all researchers over "AdamW", may be decay that nobody had offered to the fixed rules.

**Test (`decay.py`).** AdamW with nine step sizes and the searched rule with four, each with plain decay (up to 9.6), decay relative to the size of the weights (up to 3.2), and the latter with the gradient term. Chosen on `near`, judged on `develop` on the same problems, start weights and minibatches as the researchers of G18, G21 and G22.

**Rule (home).** Decay explains it if the best fixed rule with decay wins back more than half of the lead that written functions without sight have over the best rule without decay (interval above 0); it does not if the interval lies below 0. **Prediction:** it explains it (0.65). **Consequences either way:** every table against "AdamW" gets the tuned decay as an additional opponent; if decay explains it, the third look (`PREREG_CONFIRM3.md`) needs this opponent among its arms before its bank is opened, and "the researcher invents a better algorithm" shrinks to "practice found a regulariser that I had left out, without being told", which is a real but smaller finding.

**Reading for home (19:04 UTC; the other two conditions were interrupted by lack of memory and run again).** Losses on `develop` of the rules chosen on `near`:

| Base | alone | + plain decay | + relative decay | + gradient and relative decay |
|---|---|---|---|---|
| AdamW, step size and strength tuned | 0.8678 | 0.8552 | 0.8505 | 0.8499 |
| searched rule | 0.8413 | 0.8427 | 0.8401 | **0.8359** |

- *Corrected 19:51 UTC after R000018/F54:* the rule behind this number has the gradient term AND relative decay; relative decay alone wins back 0.0012 of 0.0164. The table has no rule with the gradient term alone, so it says nothing about which of the two matters; G26 asks that. Read "decay" below as "the two terms together".
- **OPEN by the rule.** The two terms win back a third of the lead of the sightless written functions (0.0054 of 0.0164): won back minus half of the lead -0.0028 [-0.0105, +0.0049]. Written functions still lead the best fixed rule with decay by +0.0110 [0.0015, 0.0205] (sightless) and +0.0135 [0.0048, 0.0223] (seeing).
- **The older result is hit harder.** Researchers with 12 numbers (r1's, 64 seeds) lead the best rule without decay by +0.0074 [0.0011, 0.0137] on these problems, and the best rule with the two terms by **+0.0020 [-0.0049, 0.0089]: neither a lead nor equality is shown.** r1 stands as registered (against the best of 393 rules *of the same form*), but it must not be read as "better than what a fixed rule can do".
- **"AdamW" was a weak opponent in all my tables.** With its decay tuned it gains 0.0126 to 0.0179 at home. Leads over "tuned AdamW" shrink by that much.

**Written functions under the changed condition (`parts.py`, 64 seeds, 19:27 UTC):** with the function switched off the same researchers do no worse (0.8802 against 0.8931; -0.0129 [-0.0294, +0.0035]). What carries the lead at home (+0.0293) carries nothing there.

**The unfamiliar conditions (`decay.py`, 20:10 UTC; a quarter of the problems picks, only picked rules are judged on `develop`).** The fixed rules are tuned for each condition on `near`: step size and strengths. The researchers get no such tuning.

| Loss on `develop` | changed | other |
|---|---|---|
| AdamW, step size tuned | 0.8767 | 0.8800 |
| AdamW + plain decay | 0.8746 | 0.8480 |
| searched rule, step size tuned | 0.8632 | 0.8345 |
| best fixed rule with terms, picked on `near` | **0.8565** (relative decay) | **0.8293** (plain decay) |
| researchers that write functions, see | 0.8931 | 0.8325 |

Lead of the researchers over the best fixed rule with terms (positive = researchers better):

| | changed | other |
|---|---|---|
| 12 numbers, see | -0.0067 [-0.0136, 0.0002] | not judged on these draws |
| 12 numbers, never saw any | -0.0315 [-0.0418, -0.0211] | not judged |
| 12 numbers, varied practice, see | +0.0051 [-0.0009, 0.0111] | +0.0025 [-0.0038, 0.0088] |
| 12 numbers, varied practice, never saw any | -0.0186 [-0.0283, -0.0089] | +0.0005 [-0.0034, 0.0044] |
| written functions, see | **-0.0366 [-0.0508, -0.0224]** | -0.0032 [-0.0145, 0.0082] |

- **No researcher of any kind is shown to beat a fixed rule that somebody tunes for the unfamiliar condition.** Written functions lose clearly in `changed`. The best case is varied practice with sight: positive on average in both conditions, neither a lead nor equality shown, and without having been tuned for the condition.
- What seeing is worth in `changed` (r2, G21) stands as a comparison between researchers. It is not an advantage over a tuned fixed rule.
- The script printed "the terms explain it" for groups that had no lead at all; that reading was meaningless and is now called "no lead shown".

## G25. Can what practice found be given back as a form? (written 19:36 UTC, before the runs)

**Occasion.** A free function was needed to find the two terms, but most of the 35 numbers may be dead weight, and far from home the function helps nothing. A researcher that writes the 12 numbers and only the strengths of the three terms (gradient/sqrt(v), weight/rms(weights), weight) has the finding built in and little room for anything else.

**Test (`learn.py ... write terms`, seeds 0-31, all see, recipe as before).** Practice on uniform and on varied trainings; compared by `cells.py terms` with 12 numbers and with written functions of the same seeds on the same problems, seeds in pairs, three conditions.

**Predictions.** (a) At home, terms lie at most 0.005 behind written functions (lower bound of written minus terms above -0.005) (0.5) and ahead of 12 numbers with an interval above 0 (0.75). (b) In `changed`, after the same practice, terms are ahead of written functions, interval above 0 (0.7). (c) After varied practice terms are the best of the three forms in all three conditions, by mean (0.5). **What would refute the idea:** terms no better than 12 numbers at home; then the worth of the written function sits in what the linear fit leaves out. **Whose finding:** which terms matter was found by practice (31 of 31 seeds); that I looked for them, named them and built them in is my engineering. A system that does this step itself does not exist here yet.

## G26. Gradient term or decay term? And does the linear replacement need the memory? (written 19:51 UTC, after R000018/F54 and F55, before anything was judged)

**Test 1 (`factorial.py`, home).** The searched rule with 10 step sizes x 6 strengths of gradient/sqrt(v) x 7 strengths of weight/rms(weights), all 420 combinations. Strengths and step sizes are chosen on `near`; the four cells (neither, gradient, decay, both) are judged on new draws of `develop` together with the 64 + 64 researchers that write functions, each batch with digests of its problems, start weights and minibatches; other draws are refused. Three ways of comparing: each cell at its own best step (main reading), all at the same nominal step, all at the same movement of the networks. A term earns half the lead only if BOTH its effect alone and its effect beside the other do. The review's counterexample (decay that does nothing beside the gradient) is a test case.

*Two false starts, nothing judged in either:* 19:48 UTC an indexing error; 19:50 UTC stopped by me after the choice on `near` was printed: the grid was too coarse, the smallest strengths above zero had won (0.3 and 0.1). At the same nominal step the gradient term made the networks move 3.4 times as far, so it is to a large part a step size in disguise. The grid now goes down to 0.03 and 0.012.

**Prediction.** At its own best step the gradient term adds something (0.5), relative decay beside it nothing shown (0.6); both together earn half the lead (0.25).

**Test 2 (`inside.py 48_writeblind n=64 stateless=1`).** Rules as in G23. **Prediction:** the fine fit without memory keeps more than half (0.65); the single formula stays open (0.6).

**Published for recomputation:** `public/rows_*.json` has the 16 block means of every researcher, rule, arm and condition behind G18, G19, G21, G23 and G24, with picks, updates and replaced processes (`rows.py`). Work of processes that died before storing is known in queue hours only (`costs.json`), not in updates.

**Reading of test 1 (20:08 UTC; chosen on `near` again: gradient 0.3, decay 0.1, step factor 0.75; new draws of `develop`, home).** Positive = lower loss.

| Way of comparing | gradient alone | gradient beside decay | decay alone | decay beside gradient | both together | more together than one by one |
|---|---|---|---|---|---|---|
| own best step (main) | +0.0030 [-0.0009, 0.0069] | +0.0135 [0.0073, 0.0197] | -0.0045 [-0.0102, 0.0012] | +0.0060 [0.0009, 0.0110] | **+0.0090 [0.0035, 0.0145]** | **+0.0104 [0.0033, 0.0176]** |
| same nominal step | -0.0045 [-0.0140, 0.0050] | +0.0121 [0.0045, 0.0197] | -0.0031 [-0.0101, 0.0039] | +0.0135 [0.0055, 0.0214] | +0.0090 [0.0035, 0.0145] | +0.0166 [0.0071, 0.0260] |
| same movement | -0.0010 [-0.0083, 0.0063] | +0.0039 [0.0017, 0.0062] | -0.0060 [-0.0150, 0.0029] | -0.0011 [-0.0041, 0.0019] | -0.0021 [-0.0113, 0.0071] | +0.0049 [-0.0023, 0.0121] |

- **Neither term alone is shown to add anything; together they add 0.009, and the two are worth more together than one by one.** "Decay explains it" is refuted as a sentence about decay alone. The review was right that the old table could not tell.
- *Withdrawn 20:43 UTC after R000019/F57:* "the gain needs larger movement". The best rule with both terms moves the networks 2.6 times as far per update as the best rule without them, on `near`; at a step chosen for equal movement on `near` the gain is -0.0021 [-0.0113, 0.0071], which does not exclude the practical margin of 0.005, and movement on `develop` was not recorded. Whether movement carries the gain is OPEN; G27 intervenes on it.
- *Limited 20:43 UTC:* the single terms were judged at the strengths of the best pair, not at strengths best for each alone. "Neither term alone" holds for these strengths only; G27 repeats it with each term at its own best.
- **The lead of the written functions stays.** Over the rule with neither term +0.0198 [0.0098, 0.0298] (sightless) and +0.0251 [0.0156, 0.0346] (seeing); over the rule with both +0.0108 [0.0025, 0.0191] and +0.0161 [0.0089, 0.0233]. Whether both terms together earn half the lead is open (-0.0009 [-0.0058, 0.0040] and -0.0036 [-0.0078, 0.0007]).
- **Predictions:** gradient adds something (0.5): wrong by the rule. Decay beside it nothing shown (0.6): the reading is right, since decay alone does nothing, but beside the gradient it does help, which I had not expected. Both earn half (0.25): not shown.
- *Limits.* Same pool as before, new draws, not new tables. One base rule. Chosen strengths are the best of a coarse grid.

**Reading of test 2 (20:13 UTC; 64 sightless researchers, seed 18, which does not work at all, included; home; written function never called while the replacements are judged, no memory kept).**

| | Loss | Costs against the whole | Kept, minus half of the worth |
|---|---|---|---|
| whole | 0.8249 | | |
| function off | 0.8635 | +0.0386 [0.0267, 0.0505] | |
| linear in gradient, momentum, weight, second moment, fitted for every step and tensor | 0.8379 | +0.0130 [0.0092, 0.0169] | **+0.0063 [0.0019, 0.0107]: keeps more than half** (66%) |
| one such formula per researcher | 0.8458 | +0.0210 [0.0156, 0.0263] | -0.0017 [-0.0055, 0.0022]: open (46%) |

So the majority claim holds without the memory, for the fit that changes with step and tensor. One constant formula is not shown to keep half. Both predictions hold. About a third of the worth is in neither.

**The search for the opponent of the third look was too weak (found 20:10 UTC).** `decay.py search` ended after 14 rounds and 568 rules on the very rule it had started with (step 1, gradient 0.6, decay 0.2). On the draws of `factorial.py` (pool `near`) that rule stands at 0.8130, place 54 of 420; the best is at 0.8025. Cause: every new rule changed all 15 numbers at once, by steps as wide as the spread of the best eight. The search now changes one to three numbers or crosses two good rules, runs 28 rounds with shrinking steps, and starts from the 24 best of each grid; on test problems with a known optimum it removes 56 to 89% of the distance that the best start leaves. All rules tried are counted. Nothing had been fixed with the weaker rule: the digest in `confirm3.py` was still the placeholder.

## G27. Does the gain of the two terms need larger movement? (written 20:45 UTC, after R000019/F57, before the run of `movement.py`)

**What was wrong in G26.** I read "nothing is left at equal movement" from an interval that still allowed the practical margin, with movement matched on average, on other problems, and never recorded on the judged ones; and I judged the single terms at the strengths of the best pair.

**Test.** Every cell (neither, gradient, decay, both) at its own best strengths and step on `near`. Then an intervention: the rule with both terms gets, for every network and every single update, the length that the rule with neither term had on the same network (*held*); and the other way round (*pushed*). Realised lengths are recorded over all updates and up to the kept state, on the judged problems. New draws, 6 settings x 256 problems, 16 blocks.

**Rules (in the program, before the run).** Nothing is read unless lengths are met within 2% and the way to the kept state within 10%. NEEDS THE MOVEMENT: *held* gains less than 0.005 with its whole interval, keeps less than half, and letting go gains with an interval above 0. DOES NOT NEED IT: *held* gains above 0 and keeps more than half. Else OPEN. Tests: a wide interval around zero reads OPEN; failed matching is not read.

**Prediction.** Needs the movement (0.5), open (0.35); movement alone does not help (0.7); each term helps alone at its own best (gradient 0.5, decay 0.4).

**Readings (20:56 UTC; 1,536 problems of `develop`, 16 blocks, home; positive = lower loss than the rule with neither term).** Own best on `near`: gradient 0.03 (step 0.75), decay 0.05 (step 1.35), both 0.3 and 0.1 (step 0.75).

| | with a chosen state, as everywhere | last state, nothing chosen (`movement.py last`) |
|---|---|---|
| gradient alone | +0.0015 [0.0001, 0.0029] | -0.0077 [-0.0096, -0.0058] |
| **decay alone** | **+0.0073 [0.0016, 0.0130]** | **+0.0311 [0.0255, 0.0367]** |
| both | +0.0095 [0.0041, 0.0149] | +0.0307 [0.0260, 0.0355] |
| both over decay alone | +0.0022 [-0.0007, 0.0051] | -0.0004 [-0.0030, 0.0022] |
| both, held to the movement of neither | -0.0061 [-0.0111, -0.0010] | +0.0273 [0.0168, 0.0379] |
| neither, pushed to the movement of both | -0.0205 [-0.0282, -0.0128] | -0.1430 [-0.1600, -0.1261] |

- First run: update by update the lengths were met exactly, but the way to the chosen state was 1.15 times (held) and 0.83 times (pushed) the wanted one, outside the tolerance fixed before. **Not read**, by the rule. The second run was added for this reason, before it was seen: without choosing a state all of the way is matched.
- **Second run: THE GAIN DOES NOT NEED THE MOVEMENT.** Held to the same length of every update, the rule with both terms keeps +0.0273 of +0.0307. Larger movement without the terms does great harm. This holds for the last state; with a chosen state the question stays unanswered.
- **Correction (21:36 UTC, R000020/F59).** These tables compare whole tuned rules. (i) Decay (0.05, step 1.35) against neither (step 0.75) changes strength AND step size; +0.0073 is the gain of the tuned family, not of the decay alone. (ii) *held* scaled the rule with BOTH terms (0.3, 0.1, step 0.75), never decay alone, and by raw lengths over all numbers, also those that a small network does not use; so "does not need the movement" is a statement about that joint rule, its last state and raw lengths. (iii) weight/rms(weights) was among the inputs that I gave to the written functions; what practice found is the *use* of it with a positive sign and its strength, not the term. The test that separates them is G29.
- **Decay alone helps, and nothing shows that the gradient term adds to it.** That reverses the reading of G26 ("neither term alone"), which came from judging each term at the strengths of the best pair. The first suspicion of G24 was nearer the truth: relative decay, a pull of every weight matrix towards zero by a share that does not depend on the size of its weights, is what the fixed rules had lacked.
- **Predictions:** needs the movement (0.5): wrong. Movement alone does not help (0.7): right. Gradient helps alone (0.5): +0.0015 with a chosen state, harm without. Decay helps alone (0.4): right.
- **What this says about the researchers.** 31 of 31 working researchers had put weight/rms(weights) with a positive sign into their functions (G23), without being told of decay. Practice learned to use a supplied input (weight/rms(weights)) that people had left out of the given form of 12 numbers. Its worth for a fixed rule is about 0.007 at home; the written functions stay 0.011 to 0.016 ahead of the best fixed rule with it.

## G28. Is a researcher of width 48 large enough for writing update functions? (written 21:22 UTC, before the runs)

**Why.** All researchers of the last rounds have width 48 (24,239 numbers when they write functions). The only study of size (G1) is from the first hours: 12 numbers, constant step size, widths 48, 192, 512, all unstable. Writing 47 numbers per tensor could need more.

**Test.** `learn.py WIDTH wide 256 ... write`, widths 12, 24, 48, 96, 192, 384, the present recipe, two practice step sizes (0.003, 0.01), seeds 0-15, all with sight; the same start seeds and practice problems. For every width the better step size is chosen on `near`; compared on `develop` in pairs of seeds. Separately: 1,024 practice steps instead of 256 at width 48 (`rcaplong`).

**Rules.** Width 48 is ADEQUATE if no larger width is better by 0.005 or more with an interval above 0, and none of the upper bounds exceeds 0.01; TOO SMALL if one is; else OPEN. The same for four times the practice. Failed seeds count.

**Prediction.** Adequate in width (0.7); width 12 worse by more than 0.005 (0.6); four times the practice better by at least 0.005 (0.5).

**Amendment (21:36 UTC, after R000020/F60; `rcap12` had started at 21:31, no number of any of these runs has been read).** The reader is `size.py`, with tests, written now. (1) The rule above has a ceiling of 0.010 and is kept under that name; its ADEQUATE allows a true gain of 0.005 to 0.010. The stronger sentence *adequate within 0.005* needs the upper bounds of ALL larger widths below 0.005; the review's example (+0.004 [-0.001, 0.009]) reads OPEN there. (2) Fixed before reading: last weights decide, running means are reported; step size by the mean over all 16 seeds on `near`, failed seeds as they are, equal means go to the smaller one; intervals crossed over seeds and 16 blocks of problems, because all arms share the judged problems. (3) A larger width is called *better* only at 98.33% (three larger widths). (4) Numbers, failures, updates and wall time of every arm are printed beside the gains. (5) If width 384 still improves faster than width 48 between steps 128 and 256, nothing is said beyond 256 steps before it, too, has had 1,024.

**Outcome for width (read 2026-12-28 05:47 UTC, last weights, width against 48, crossed intervals; `size.json`; the selection of step sizes was recomputed on `near` and agrees).**

| width | numbers | step size | loss on `develop` | gain over width 48 |
|---|---|---|---|---|
| 12 | 2,207 | 0.01 | 0.8003 | -0.0053 [-0.0114, 0.0008] |
| 24 | 6,959 | 0.01 | 0.7968 | -0.0018 [-0.0076, 0.0041] |
| 48 | 24,239 | 0.003 | 0.7950 | |
| 96 | 89,903 | 0.003 | 0.7920 | +0.0031 [-0.0015, 0.0076] |
| 192 | 345,647 | 0.003 | 0.7963 | -0.0013 [-0.0071, 0.0046] |
| 384 | 1,354,799 | 0.003 | 0.8145 | -0.0194 [-0.0382, -0.0007] |

ADEQUATE under the rule written first (ceiling 0.010); *within 0.005*: OPEN, a gain of up to 0.0076 at width 96 is not excluded. No failures. Running means say the same. Width 384 is not catching up between steps 128 and 256 (-0.001 [-0.024, 0.022], which says little). So size does not limit the writers at this recipe; what wider ones would do with more practice is not known. Prediction: adequate, right; width 12 worse by more than 0.005: the mean is, the interval does not exclude 0. The reader had first stopped at the unfinished long run (`caplong`); it now leaves out a run that still practises and says so. Four times the practice: open until `rcaplong` ends.

## G29. Relative decay switched on and off at one step size (written 21:36 UTC, before the run; `toggle.py`; R000020/F59)

**Question.** Is it the decay that helps, and does its help need longer movement of the weights the network really uses?

**Test.** The searched rule at step 1.35 (and 0.75), b = 0.05 against b = 0, nothing else different; the four values were chosen on `near`. Home, `develop`, fresh draws, 1,536 problems in 16 blocks. *held*: every update of the decay rule scaled, network by network, to the effective length that b = 0 had: root mean square of scale x change over the numbers that can act (inputs that are not always zero, existing hidden units and classes). *same state*: the state kept is the one after the same update that b = 0 kept. *held, same state*: both, so the way to the kept state is equal by construction. Also for the last state. b = 0 must equal the plain 12-number rule number by number, or nothing is read.

**Rules.** In the program. DECAY HELPS AT A FIXED STEP: interval above 0 at step 1.35. DOES NOT NEED LONGER MOVEMENT: matching valid (2%), *held* gains above 0 and keeps more than half. NEEDS IT: gains less than 0.005 and keeps less than half. Else OPEN.

**Prediction.** Helps at a fixed step (0.85), and more there than the 0.007 of the tuned families (0.6), because 1.35 is too large without decay. Last state: does not need longer movement (0.7). Kept state: does not need it (0.45), open (0.4).

**Readings (21:39 UTC, one run; 1,536 fresh problems of `develop`, 16 blocks, home; positive = lower loss than b = 0 at the same step size).** Strength 0 equalled the plain rule number by number; the matchings of the deciding arms are valid (lengths met to 5 digits, way to the kept state 1.000). *Corrected after R000021/F63:* that holds with the stop imposed (state after the same update as b = 0). If the held rule chooses its own state, its way to it is 1.10 times (step 1.35) and 1.06 times (0.75) that of b = 0, the matching fails, and nothing is read from that arm.

| | step 1.35 (decides) | step 0.75 |
|---|---|---|
| kept state: decay over none | **+0.0160 [0.0106, 0.0214]** | +0.0050 [0.0027, 0.0073] |
| kept state: held to the lengths of b = 0, state after the same update | **+0.0140 [0.0090, 0.0190]** | +0.0065 [0.0041, 0.0089] |
| ... minus half of the gain | +0.0060 [0.0029, 0.0091] | +0.0040 [0.0023, 0.0057] |
| kept state: only the state after the same update | +0.0148 [0.0093, 0.0202] | +0.0040 [0.0012, 0.0068] |
| last state: decay over none | +0.1008 [0.0904, 0.1113] | +0.0388 [0.0330, 0.0446] |
| last state: held | +0.1025 [0.0917, 0.1133] | +0.0385 [0.0331, 0.0438] |

- **DECAY HELPS AT A FIXED STEP, and DOES NOT NEED LONGER MOVEMENT**, now also for the kept state, for decay alone, and with the lengths of the weights the network uses. Two ways must be kept apart: over the whole training the free decay rule moves less (0.95 of b = 0 at step 1.35), up to the state it chooses itself it moves more (1.05), because it stops later. So for the kept state the statement is: with equal lengths and an imposed equal stop the gain remains.
- **The two parts of the tuned family.** On these draws the family (step 1.35 with decay against 0.75 without) gains +0.0083 [0.0050, 0.0115]. At step 0.75 decay alone gives +0.0050; at 1.35 it gives +0.0110 [0.0073, 0.0147] more than at 0.75. Without decay the larger step is worse (0.8552 against 0.8475). So the larger step pays only because of the decay. (Computed from the published blocks, not among the rules fixed before.)
- **Predictions:** helps at a fixed step (0.85): right. More than 0.007 (0.6): right. Last state does not need movement (0.7): right. Kept state does not need it (0.45): right.
- **Limits.** One searched rule, one strength, home. What decay does instead (smaller weights, hence larger relative steps, or less overfitting) is not separated.

## G30. Is the improver itself large enough? (written 21:42 UTC, before the runs)

**Why.** Every improver so far has width 48. If a larger one were clearly better, a recursion experiment with width 48 would say little about recursion. The brief asks for adequacy of researcher (G28) and improver separately.

**Test.** `prepare.py icapWIDTH wide WIDTH 0.5 512 3e-3,1e-2 300 end=0 untrained=0.5 each=2` for widths 16, 48, 128, 256: 16 seeds per step size, the same seeds, lessons and recipients for all widths. This is the cheap recipe h50 with two recipients per lesson instead of one (then half the memory is enough); the registered experiment uses eight recipients and edits of several kinds, which did not make better improvers (G19 to G21: level). Reader `size.py improver`, tests written now.

**Rules.** Worth as improver (loss of the edited researchers, half untrained, half mature) and as trainer of networks, each: ADEQUATE only if the upper bounds of the gains of widths 128 and 256 over 48 are all below 0.0025, half of the margin of the registered recursion; NOT ADEQUATE if a lower bound is above it; else OPEN. *Better* only at 97.5%. Step size per width by both outcomes at step 384, judged at step 512.

**Prediction.** Adequate as improver (0.7), as trainer of networks open (0.5) or adequate (0.35); width 16 worse as trainer of networks (0.7).

**Amendment (23:03 UTC, after R000021/F61; no improver of this study has been practised yet).** The rules above stay, as a reading that is conditional on one bench: the same 16 sets of recipients and network draws pick the step size at step 384 and judge at step 512, and with two recipients per lesson only eight different pairs of sets occur. What is said *in general* rests on a second bench. The picks are stored first; then the 16 picked improvers of every width each edit all 16 sets of the other half of the development recipients, judged on pool `develop`, and train networks on `develop` with draws of their own. Intervals crossed over improvers and sets (or blocks of problems). The program refuses if a recipient of the first bench occurs in the second, if a rate or seed is missing, or if the weights do not give the recorded losses again. ADEQUATE in general needs both upper bounds below 0.0025 for both outcomes on the second bench. Tested: luck of one width on the bench that picks gives no effect on the second.

**Amendment to G28 (23:03 UTC, after R000021/F62; still no number of these runs read).** `size.py` now refuses a record unless both step sizes with seeds 0 to 15 occur once each and every row of the weights has the digest that the record gives it; width, pools, engine, practice problems and learning program must agree over all arms. Published are both near grids (half and end of practice), the growth, and the blocks for last weights and running means. Tested: a missing rate, a doubled loser and two exchanged rows of weights are refused; reordering everything together changes nothing.

**Second amendment to G28 and G30 (2026-12-28 00:00 UTC, after R000022/F65 and F66; no improver of the study practised, no number of the researchers read).** *G30:* the improvers are practised through `prepare_marked.py`, which runs `prepare.py` unchanged (it is bound to the registered lineages) and writes down, in the same process and at every save, the digest of every row of weights with its step size and seed. The reader wants these digests, the constants of the recipe above (among them end = 0, so that four widths with the same wrong recipe do not pass) and new draw keys in the second bench; ordered recipients and keys of both benches are published. *G28:* published are the four stored scores of every seed at both marks, not their rounded mean, and the program refuses to go on if step size and growth do not come out of them again.

## G31. The third registered look was lost to an out-of-memory error (2026-12-28 00:05 UTC, my own mistake)

r3 judged `home` and `changed` and died in `other`, after 1.3 hours; nothing was printed or stored. Cause: the memory reserve of the job was set from a momentary reading (4.7 GB) of a rehearsal that had had more room, not from its peak. The bank is spent by the registered rule. The same frozen plan is judged on a new bank after a dress rehearsal inside the same process (PREREG_CONFIRM3, amendment 6; `confirm3b.py`). **For later:** a run that can be taken only once gets a dress rehearsal of its largest batches under its own memory limit before it takes its receipt; a rehearsal with more room than the real run is none. The registered lineages are not exposed to this: they store every generation and continue from it.

*More exactly (2026-12-28 00:50 UTC, R000023/F68).* The development bank has 9,216 problems, the registered one 35,840, and all of them lie on the card: 0.84 GiB more than any rehearsal on the development bank shows. That difference, not only a momentary reading, is what r3 lacked. The dress rehearsal of r4 peaked at 4.05 GB; with 9.8 GB reserved the headroom is several times the difference. For later single looks: headroom at least the size difference of the banks. **Cost of r3:** its log calls `home` and `changed` finished, so at least 110,592,000 updates were made (at most 196,608,000; the unfinished condition is unknown). `public/costs.json` lists them apart from the total.

## G30, third amendment (2026-12-28 00:50 UTC, after R000023/F69; the first run, a few minutes old, was stopped and starts again, nothing of it was read)

`prepare_marked.py` now also seals, for every mark and row, step size, seed, digest of the weights and the scores they were given, and writes down the ordered recipients of the very bench that gave them. The reader refuses exchanged scores at step 384 (tested: only the two blocks exchanged, step 512 intact, the pick would turn round), another recipient on the bench that picked, and widths whose rows stand in different orders. For G28 the scores that pick are given again by the stored weights and must agree within 0.002 and each be closest to its own row.

## Note on operation, 2026-12-28

Between 01:50 and 02:05 UTC no new job could start: a manual edit of the queue file without its lock took the queue runner down. The four running jobs (rule search, look r4, G30 width 48, weak lineages 32 to 39) have process groups of their own, were not interrupted and were adopted by the restarted runner. For adopted jobs the queue knows no exit code and judges by a traceback in the log; whether they are complete is decided by their records and readers as always. *Changed 2026-12-28 03:10 UTC (R000025/F72):* a quiet log is no success. Every job now writes its exit code beside the number of its attempt; an adopted job without such a note is `unresolved`, holds back what waits for it and is booked apart in the costs until its own record has been checked by hand (`jobs.py settle`). Since 03:42 UTC an exit code of 0 is not enough either (R000026/F72): `outputs.py` names the records each program must leave, and a job is done only if they were written after this attempt began and are whole; their digests go into the book. G30 width 48, adopted and ended at 03:25, was settled after its reader had accepted record, notes and weights. Applied to all earlier jobs of the queue that count as done, the rule finds none with a missing or unfinished record. Since 05:15 UTC a time stamp decides nothing any more (R000027/F72): the parent process of every attempt notes command and digests of its files, weights included, before and after; a job is done only if this attempt changed them, they are still the same, and the record is of the kind the command asks for (planned steps, width, family, rates, seeds, form, all scores). What waits is started only while the accepted files are unchanged. Jobs started before that carry no such note; they are settled by hand after their reader's check and marked `legacy` in the book. Of the four adopted jobs, weak lineages 32 to 39 and the rule search had been released by the old rule at 02:29 and 03:03; both had written their complete final record after their start (all three generations; all tries checked against receipts), so nothing was released wrongly. The queue now has commands for order and changes (`jobs.py first, last, set`), all under the lock (`test_jobs_book.py`).

## G32 (development): the strongest fixed rules for the main recursion (2026-12-28 03:10 UTC; record `opponents_line_wide_700ef4f672`, 875,626,496 updates, 4.4 h beside other jobs)

50 fixed rules each trained copies of 16 prepared improvers (development seeds 200 to 215, prepared as the registered ones) for 64 steps, in three rounds with more trials for the better ones. Chosen by the last round with 16 or 14 trials each: tuned AdamW step 0.003 with decay (rule 12) and, among all, rule 46 for the worth as improver and rule 49 for the worth as trainer of networks.

**What it says, corrected 2026-12-28 03:42 UTC (R000026/F74).** These are the mean gains of a few picked rules on development improvers, nothing more. After 64 steps tuned AdamW adds 0.0019 to the worth as improver and 0.0042 to the worth as trainer (16 improvers); rule 46 adds 0.0022 as improver, rule 49 0.0048 as trainer (14 each). On the 14 improvers they share, neither is shown to be better than AdamW: rule 46 as improver +0.0004 [-0.0018, +0.0025], better on 6 of 14; rule 49 as trainer +0.0002 [-0.0018, +0.0021], better on 8 of 14. The last round also ran in batches of 32, 32 and 16, and batch shape can shift a value (G3); a bias of 0.0008 in the small batch alone could turn the first pick round. The rules stay as the search picked them, because the registration says so; no text calls them better than AdamW.

I first wrote here that a prepared improver "has little left to gain, by whoever makes it". The search does not show that: a fixed rule's mean gain bounds no editor that writes a different rule for every tensor and moment. What stays is an expectation, not a finding: the registered margin is 0.005 per edit, larger than what any of the 50 fixed rules gained as improver, so the main recursion may well end undecided. The same experiment from weak first improvers (amendment 15) has more room.

Runner of the search: `opponents_line.py` and `match.py` at commit `e0225b139`; `made_by` in the record covers the engine only.

## G33. Why does the written function fail far from home, although one number repairs it? (written 2026-12-28 04:50 UTC, after r4, before the runs named here were read)

**Fact (r4, registered).** In `changed` the seeing writer loses 0.031 to the 12-number form and 0.049 to its own sightless twin whose step sizes are multiplied by 0.1. In development its function did not help there either (G23).

**Explanations that lead to different work.**
- (a) *Practice was too uniform.* Nobody ever practised a training in which the usual step is ten times too large, so nothing taught the controller to read the signs of it. Then practice on varied trainings (family `varied`, `vwsee`, `cells`, ledger G22) closes most of the gap to the tuned factor, and sight becomes worth more than one constant.
- (b) *What it is shown does not contain the answer*, or not early enough: with 8 steps per chunk the damage is done before the loss tells. Then varied practice improves the mean mainly by smaller steps everywhere (the sightless twin gains as much), and home gets worse. Then the next step is to let the researcher *try*: short trials on a copy with several step sizes, paid from the same budget, before the training proper.
- (c) *The form is too free*: the function's own output grows with inputs outside the practised range, whatever the step size says. Against it: one factor on everything repairs 0.06 of loss. For it would be a remaining gap to the 12-number form at every factor.

**Order.** (a) is running next. The reading of G22 decides between (a) and (b). If the sightless twin gains as much as the seeing one, trials (b) are built and compared at equal total cost with the constant factor.

**Prediction.** After varied practice the seeing writer stands at `changed` within 0.015 of the tuned factor (0.6), but is not better than it (0.75), and loses less than 0.01 at home (0.7).

**Test 1 of (a) against (b): practice on varied trainings, with and without sight.** `vwsee` and `vwblind` (same recipe and seeds, the second never sees a training), judged by `cells.py` (G22) and `why.py` (what seeing is worth, and against one tuned factor). If the sightless twin's loss in `changed` falls by at least as much as the seeing one's, varied practice taught caution and not reading.

**Test 2 (`scaled.py`, written 2026-12-28 04:52 UTC, before the run): what works once the steps are corrected?** r4 gave one tuned factor to the sightless writer only. Here everybody gets one, picked by its own losses on other problems (pool `near`, 8 factors): the sightless writers (seeds 0-63), the same with the function switched off, sightless researchers of the older form (seeds 1000-1063), and the fixed rule of 15 numbers. Judged on `develop`, three conditions, crossed intervals, margin 0.005. **Prediction for `changed`:** the function carries something also after the correction (0.55); the writers are better than the older form (0.5) and than the tuned fixed rule (0.35). If the last two fail, "usable after one correction" is true of any reasonable rule and no merit of the invention.

**Outcome of test 2 (`scaled.json`, ended 06:52 UTC; every arm with its own factor, picked on `near`).**

| | factor of the writers | writes | function off | 12 numbers | best fixed rule | function off minus writes | 12 numbers minus writes | fixed rule minus writes |
|---|---|---|---|---|---|---|---|---|
| `changed` | 0.1 | 0.8591 | 0.8820 | 0.8639 | 0.8620 | +0.0229 [0.0146, 0.0313] | +0.0048 [-0.0027, 0.0122] | +0.0029 [-0.0050, 0.0108] |
| `other` | 0.55 | 0.8459 | 0.8628 | 0.8458 | 0.8508 | +0.0169 [0.0072, 0.0266] | -0.0001 [-0.0083, 0.0080] | +0.0049 [-0.0034, 0.0132] |
| home | 1 | 0.8470 | 0.8759 | 0.8611 | 0.8557 | +0.0289 [0.0222, 0.0356] | +0.0141 [0.0044, 0.0238] | +0.0087 [0.0014, 0.0161] |

The function goes on to carry something after the correction in all three conditions (predicted, 0.55). Away from home the corrected writers are *not shown* to be better than corrected 12 numbers (predicted yes, 0.5) or than the corrected fixed rule (0.35): both OPEN, the intervals allow leads up to 0.013. So "it works once its steps are corrected" is, as far as shown, true of any reasonable rule, and no merit of the invention outside of home. "Function off" is a part taken out of a whole that practised with it, not a rival.

## G34. Does the lead at home hold for other orders of lessons and at equal machine time? (written 2026-12-28 05:06 UTC, before the runs; after the independent check of r4)

**Occasion.** r4 is the one supported registered claim about something that practice wrote itself. A separate reader found two ways in which its interval says less than it seems to: every seed practises the same sequence of depths and lengths, and the written form got about four times the machine time.

**Test (`orders.py`).** Six other orders of lessons, 8 seeds each, both forms; the interval is over the six orders. And 12 numbers with 1024 steps (seeds 0-31) against written functions with 256. Home, `develop`, new draws, margin 0.005. Rules in the file.

**Prediction.** The lead over the 12 numbers holds for other orders (0.85) and so does that over the fixed rule (0.85). At equal machine time it holds (0.7); longer practice adds less than 0.005 to the 12 numbers (0.6).

## G35. Does a researcher learn to try before it trains, and does it use what came out? (written 2026-12-28 05:47 UTC, before any practice with trials)

**Occasion.** No researcher on this engine has ever practised with trials (J = 0 everywhere), although learning from the outcome of one's own actions is the second priority of this program. r4 shows where it would pay: far from home the usual steps are up to ten times too large, seeing the training does not repair it, one number does. A researcher that tries first could find that number itself.

**Test (`trials.py`).** Two trials of 8 steps on copies with other start weights before every training, paid from the same budget (the training is 16 steps shorter). Practice on varied trainings, 12 numbers, seeds 0-31, the recipe of `48_v`, which is the arm without trials. Causal controls on the same researchers: in the trials everybody is shown the outcome of another network's trial; and trials left out. Outside comparison at equal cost: what a person would write, a fixed rule that tries two factors and goes on with the better one, rule and factors picked on `near` over all three conditions together, and one constant factor picked the same way. Nobody is told the condition. Rules in the file; "learned to investigate" needs both that trying pays (at least 0.005) and that the outcome is used (at least 0.005).

**Prediction.** `changed`: trying pays (0.35), the outcome is used (0.45), both (0.3); better than the given protocol (0.4). At home trying does not pay (0.85), because 16 of 48 to 80 steps are spent on it. If the outcome is used but trying does not pay, the trials are too expensive or too short; next would be trials whose networks go on into the training. If it is not used, practice does not reward it: next would be practice on trainings that differ more in the step they need.

*Before the run:* the reader was tried with the arm without trials standing in for both (small samples, scratch folder). Trials that nobody practised cost 0.003 to 0.005 and their outcome makes no difference, as it should be.

**Amendment (2026-12-28 06:01 UTC, after R000028/F75; `o1w` had ended, no score of any of these runs has been read).**
1. *Orders are new draws, not permutations*: how often a depth or length comes varies with them. "Holds for other orders" is to be read as "for other sequences drawn the same way".
2. *Bound.* The reader computes the sequence of every order again and asks each record for exactly the number of updates that its sequence gives (the usual order: 2,121,728 for 8 seeds, `o1w`: 2,064,384; both agree), both forms of an order for the same updates and practice files, and all weights for being distinct. Otherwise the order test is withheld. Copies of one pair under six names are refused (tested).
3. *Machine time is measured.* `orders.py cost` runs both practices in turn in one process, 32 researchers each, same steps, same neighbours on the card. "At equal machine time" is said only if 1024 steps of the older form cost at least 0.9 of 256 of the writer (for a YES) or at most 1.1 (for a NO). Otherwise the sentence is "at four times the updates".

**Amendment to G33 (2026-12-28 06:01 UTC, after R000028/F76; no number of `scaled`, `vwsee`, `vwblind` has been read).** The sentence of test 1, "if the sightless twin gains as much, varied practice taught caution and not reading", is withdrawn: 0.030 for the sightless from smaller steps and 0.030 for the seeing from 0.010 of smaller steps plus 0.020 of feedback are the same two numbers. Test 1 says only what each kind of practice gains. The mechanism is read from G36. Also withdrawn: any reading of r4's +0.0020 [-0.0011, 0.0050] at home as "seeing is worth nothing"; it is not shown to be worth the margin, nor to be worth nothing.

## G36. What a researcher sees in this training, or only that it takes other steps? (written 2026-12-28 06:01 UTC, before the run; `donor.py`; R000028/F76)

**Test.** Every training is run once as usual and all readings are kept. Then the same researchers train the same networks again (same start weights and minibatches, true gradients in the optimizer) with readings replaced by the kept ones of another network of the same researcher, depth and length; the schedule stays true. Two checks must hold exactly or nothing is read: replaying the own readings changes nothing, donors change nothing for sightless researchers. Two kinds of researchers, seeds 0-31: writers with the usual practice, and 12 numbers with varied practice, each with its sightless twin; home, `changed`, `other`; `develop`. Limit: donors make the readings foreign and also inconsistent with the actions; a loss through donors shows that own readings are used, not how.

**Rules.** Reacts: step sizes and moves change by at least 5%. Useful: donor minus own at least 0.005 with an interval above 0. The lead over the sightless is split into *other steps* (sightless minus donor) and *own readings* (donor minus own). Seeing gets credit only if both hold.

**Prediction.** All react (0.95). Writers with usual practice: useful at home NO (0.7), in `changed` OPEN or NO (0.7). 12 numbers with varied practice: useful in `changed` YES (0.6), at home NO (0.7).

*Seen before the run:* a trial of the program on 8 problems per setting (the first of those that the run uses, scratch folder) passed both exact checks and showed, for the writers at home, step sizes changed by 55% and donor minus own +0.013 [0.003, 0.023]. That goes against the first prediction, which stays as written.

**Amendment (2026-12-28 06:13 UTC, after reading only the first of six comparisons).** Writers with the usual practice at home: donor minus own +0.0135 [0.0083, 0.0187], so by the rule above their own readings are useful there, and my prediction (NO, 0.7) was wrong. But the donated ones also make them *worse than their sightless twins* (0.8452 against 0.8388), and their lead over the twins with their own readings is open (+0.0071 [-0.0041, 0.0184]). So "useful" as defined can come from foreign readings that mislead, not from own ones that help. Second comparison with a milder replacement, `donor.py typical`: everybody is shown the mean reading of all networks of the same researcher, depth, length and step. Same checks and rules. *Reading it:* own readings help only if they also beat the typical ones by the margin; if they beat the donors but not the typical ones, the researcher leans on its readings without gaining from their detail. **Prediction:** at home typical minus own is positive but below 0.005 in the mean (0.6).

*Seen before the run, second part (2026-12-28 06:51 UTC).* The trial (8 problems per setting instead of the full number, 32 researchers) went on to its end and I read it while the run itself stood at its second comparison. Donor minus own: writers `changed` +0.010 [-0.001, 0.020], `other` +0.006 [-0.001, 0.013]; 12 numbers with varied practice home +0.015 [0.001, 0.029], `changed` +0.017 [0.002, 0.032], `other` +0.007 [-0.005, 0.020]. Rules and predictions were fixed before and stay. The trial's problems are the first of those of the run, so it is no independent confirmation of it.

**Second amendment to G34 (2026-12-28 06:55 UTC, after R000029/F75; no score read).** The four finished order runs had no trace of their lessons; the job was stopped and is repeated with one (the old weights are kept aside, `untraced/`, for a check that the repeat gives the same). Every run now writes down depth, length and the digest of the problems of every practice step as the engine draws them, with the marks of its weights; the reader compares step by step, and the weights that it loads with record and trace. The usual order (made earlier, no trace) is information only and marked conditional; the written researchers with 256 steps in the comparison of machine time (`48_write`) come from there too, so that comparison stays *conditional* on that run being what its record says. Cost: the first version timed the uncompiled path. Now half of both practices is run on the compiled path with the switches of `learn.py`, in four turns, compiling included, with neighbours on the card noted. "Equal" means 0.9 to 1.1; a YES against a dearer or a NO against a cheaper older form is reported as one-sided.

**Amendment to G35 (2026-12-28 06:55 UTC, after R000029/F77; `vt2` has not started).** The rule could print SHOWN for a researcher that does better without its trials, and the exchange also moved the difficulty of the problem before anything was tried. Added, with the old contrasts kept: (1) *trials help the same*: the same weights without trials must be worse by the margin; (2) *uses the response*: a replay in which everything before a trial's updates is true and only what the updates did is another network's; the loss after them is given as the own start times the other's change; (3) *what follows changes*: step sizes after the foreign response differ by at least 5%; (4) replaying the own readings must give identical losses, else nothing is read; (5) *chooses its experiments*: the same researchers when all their networks get one and the same probe. First rule, outcome, second rule and first rule of the training are written down. The sentence is now "learned to use trials", not "to investigate": that there are two trials of 8 steps is given by me. Prediction for `changed`: all four gates 0.2 (was 0.3 for two); fixed probe as good as chosen ones (0.7).

*Addition to G34 (2026-12-28 07:05 UTC, before the measurement).* A trial with 4 researchers and an eighth of both practices gave ratios of 0.50 in the first turn and 1.55 in the second: compiling costs the writer more. So "equal" must hold for the total and also without the first turn. *Trial of the reader of G35* (few problems, a researcher that never practised with trials standing in for one that did): replay of the own readings exact in all settings, nothing SHOWN, as it should be.

**Outcome of G36, donors (2026-12-28 07:37 UTC; `donor.json`, 32 researchers, 384 problems per condition; both exact checks hold in all 12 parts).** Positive = own readings, or having readings, is better. *The intervals of this table hold for the draws at hand only (R000031/F76): block j of the 16 blocks of problems took its donors from block j-1, so the blocks are not independent.*

| | step sizes / moves change by | donor minus own (*useful*) | sightless minus donor (*other steps*) | sightless minus own (lead) |
|---|---|---|---|---|
| writers, usual practice, home | 0.53 / 0.39 | +0.0135 [0.0083, 0.0187] | -0.0064 [-0.0183, 0.0056] | +0.0071 [-0.0041, 0.0184] |
| writers, `changed` | 1.05 / 0.91 | +0.0091 [0.0046, 0.0136] | +0.0037 [-0.0064, 0.0138] | +0.0128 [0.0029, 0.0226] |
| writers, `other` | 0.81 / 0.51 | +0.0103 [0.0061, 0.0146] | -0.0038 [-0.0160, 0.0084] | +0.0065 [-0.0055, 0.0185] |
| 12 numbers, varied practice, home | 0.65 / 0.54 | +0.0108 [0.0061, 0.0154] | -0.0065 [-0.0112, -0.0018] | +0.0043 [0.0003, 0.0084] |
| 12 numbers, `changed` | 0.86 / 0.91 | +0.0164 [0.0114, 0.0214] | +0.0096 [0.0012, 0.0179] | +0.0259 [0.0182, 0.0337] |
| 12 numbers, `other` | 0.71 / 0.62 | +0.0103 [0.0052, 0.0154] | -0.0065 [-0.0112, -0.0018] | +0.0038 [0.0001, 0.0074] |

*What it shows.* The researchers react to what they are shown: with foreign readings the step sizes move by half to a full e-fold and the result is worse in all six cases by the registered rule. So they are controllers with feedback and not only schedules. That the detail of their own readings *helps* them is not separated here from harm by wrong ones. *What it does not show.* In four of six cases foreign readings make them worse than twins that never see anything, so part of "useful" is harm done by wrong readings; whether having readings beats not having them is shown by the margin only in `changed`. There, after varied practice, the lead is 0.026. (Corrected 08:03 UTC, R000030/F76: I had written that 0.016 of it are own readings and 0.010 other steps. The numbers do not say that: if a neutral replacement cost nothing, all 0.016 would be harm by wrong readings and the whole table would be the same. *Other steps* is a remainder without a cause.) None of this compares with one tuned factor (G21, G33).

*Predictions:* three of four wrong. Writers at home NO (is YES), writers in `changed` OPEN or NO (is YES), 12 numbers at home NO (is YES); right only for 12 numbers in `changed`. I had taken small leads over the sightless twins for little use of the readings. *Checked:* the two rows with the same *other steps* are different data (means -0.006465 and -0.006502, spread over researchers 0.0049 and 0.0056) on the same tables, so home and `other` are not independent of each other. `48_write` was made before records named their weights. The milder replacement (typical readings) is next.

**Second amendment to G36 (2026-12-28 08:01 UTC, after R000030/F76, before the run).** The run with typical readings (first amendment) had not started and is replaced by one joint run, `donor.py joint`: own, own again, donor, typical, sightless and sightless with donors, for the same checkpoints and draws; losses must be those of the first run. *Own readings help* needs donor minus own AND typical minus own of at least the margin with intervals above 0, and at least 5% change of step sizes and moves with both. The mean over researchers counts each once (before, the last batch of two had the weight of six; the reactions in the table above are far from the limit either way). The exact checks now cover rules, step sizes, moves and losses, for own readings again and for sightless twins with donors, and are published for every case with a short trace. Typical readings are an average, not a neutral reading. The first run was made by the file of commit 2ba40aeb3 (digest 758fb18a3df90bcd). Prediction as in the first amendment for home; for `changed` after varied practice: own readings help YES (0.5).

**Second amendment to G35 (2026-12-28 08:01 UTC, after R000030/F77; `vt2` has not started).** "Fixed probe" was the mean over the batch that is being judged, so it moves with the other problems and what came out for them. It stays as *batch mean*, for information. New: *frozen probes*, two rules per researcher, setting and tensor, the mean of what it writes for its first and second trial on `near`, computed before `develop` is opened. Only the contrast with these can credit the choice of experiments. The exact check covers the whole action trace (rules written and applied, step sizes, moves, first rule of the training, state kept, losses); a short trace per network is saved and published.

**Third amendment to G34 (2026-12-28 08:01 UTC, after R000030/F75; no score read, the measurement has not run).** Both whole courses are timed instead of the first halves. The reader builds the ratios itself from turn records that it checks (number and size of turns, 32 researchers, switches, updates, the sequence drawn, same problems in both forms); a stated ratio counts for nothing. The sentence is "at matched training time": judging, saving and rejected runs are not in it. Seconds and loss on `near` at every mark are printed for both, with failed seeds.

*Correction of the check, before the joint run (2026-12-28 08:03 UTC).* In a trial of the program (8 problems per setting) the check of rules refused the sightless writers, while all their losses were equal. Cause: one of the 32 (seed 18) destroys all its networks in the first stretch of updates; from then on its hidden readings are "no number times zero" in the plain run and "number times zero" with donors. No rule for a living network differed. The check now asks for equality wherever the plain run has a number, and the destroyed networks are counted in the record. This seed also weighs on every mean of the sightless writers (r4 and development report failed seeds as they are).

**Third amendment to G36 and G35 (2026-12-28 08:34 UTC, after R000031/F76 and F77; the joint run and `vt2` have not started).** *Independent blocks.* The crossed intervals count 16 blocks of problems. The first run gave every network the readings of its neighbour, so blocks were chained; the mean over all 64 problems would have tied them all. Now every exchange and every average stays inside a block: donor = the network 16 places further, typical = mean of the other three of the block; the same for the wrong response, the wrong outcome and the batch mean of G35. Tested by changing one block: no other block changes. The joint run compares its own and sightless losses with those of the first run and reads nothing without them; its donors are other networks than those of the first run. *Researchers are counted.* The change of step sizes in G35 was a mean over batches of 12, 12 and 8 researchers; it is now taken per researcher over the settings, then over the 32, and published. `develop` is opened only after rules, factors and probes stand. A replay with a missing action is not faithful.

**Fourth amendment to G34 (2026-12-28 08:34 UTC, after R000031/F75; not run yet).** The cost run has the card to itself: the queue puts all its other jobs to sleep for its duration (their wall times contain the pause, the book says how long). The use of the card by other processes is sampled before, during and after every turn; any use, a failed sample or none gives no ratio.
