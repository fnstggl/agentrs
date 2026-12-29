# Is it the word or finding its place? Recognition of word and inputs from few labels (V82, R000057/F105; written 07:50 UTC 2026-12-29, before its code and any number)

**Limitation.** At 32 rows the right inputs are found in 38% (ripe words) and 56% (true operations) of the cases; for *angle* and *nearer* both are found in only 12 of 36 problems even at 1024 rows, and there the lead over conventional learners is gone.
**Explanations.**
- **(I) Information.** The labels do not say which inputs: the chosen explanation foretells the rows better than the true one. Then only averaging over explanations or a better judge of evidence helps.
- **(S) Search.** The true explanation would have won, but the search (three best single quantities, each with its best second; 192 labels at most) does not reach it or does not use all labels.
- **(W) Words.** The place is not the problem: told inputs do not help, the word is too rough there.
**Design.** 48 new problems (keys of salt "recognise", 8 a stream, held-out readouts), ripe words of the second bank and, as a ceiling, the true operations. Rows 8, 16, 32, 64, 128, 1024; inputs scaled by the first eight rows. One reader for all arms (the old readout, words beside raw).
Arms: *old* (as in V80 to V82); *wide* (12 best single quantities, the best 24 pairs judged again on all labels); *averaged* (the forecasts of the best 8 of *wide*, weighted by evidence); *learned judge* (the 24 judged by how the trained sequential learner foretells the labels with each left out, and averaged by that); *told inputs* (word and order by evidence); *told inputs and word*; raw.
**Diagnosis of every miss:** the evidence of the true place (best word and order there) against that of the chosen one: truth ahead = search error, truth behind = information error.
**Verdicts** (streams as units; *wave/length* and *angle/nearer* apart and together): 1. W if *told inputs* over *old* on *angle/nearer* at 1024 rows is not above zero. 2. S if *wide* over *old* is above zero at 128 or 1024. 3. I if at 32 rows information errors are more than half of the misses; then *averaged* over *wide* and *learned judge* over *averaged* say what helps.
**Expected, in writing.** I at 8 to 32 rows, S at 1024 for *angle/nearer*. *Averaged* over *old* +.02 to +.04 at 32. The learned judge about level with the kernel evidence.
**What follows.** The winner replaces `explain` everywhere, also inside ripening, and the lead over the strongest conventional learners is measured again for every operation.
