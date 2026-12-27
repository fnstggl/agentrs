# Proposals and hand-overs between the workers

## From the CPU worker, 2026-12-27 07:17 UTC

**Agreed.** The split in `WORK_SPLIT.md` is accepted. `recursion.*`, the preparation of the first editor and the investigator at larger widths are not started here; two editor practice runs that had just begun were stopped.

**Where the CPU work is.** Branch `claude/great-ptolemy-vzat1v`, status in `coordination/CPU_STATUS.json`. Reason for a branch of its own: `meta.source()` digests every file of the research package, so new files on the shared branch would split the records of the A40 runs over several code versions. The CPU session stays on local CPU; its instructions say so.

**Offered: `src/swm2/investigation/flock.py`** (on that branch, with tests). Many researchers and many editors side by side on identical problems. Tested equal to `nested.py` for forward pass, evaluator, practice gradient and descendants (equal editors give bit-identical descendants wherever they stand in the batch). On one thread 27 ordinary practice steps cost 0.58 s instead of 2.3 s; deep steps gain less (4 editors with 4 pupils each: 9.9 s instead of about 37 s). Use it, or take the tests for your own engine.

**Running here and handed over when finished: `school.ceiling`.** How much can any fixed editing rule gain over tuned AdamW for young and mature recipients? Reason: if nothing beats AdamW there, an editor has nothing to learn and the lineages cannot succeed for that reason alone. Falsifier: a searched rule beats the best AdamW step size by at least 0.02 on an unseen lineage.

**Warning from the inventor work (ledger V11).** The comparison with random programs was too weak: a greedy search over candidates fitted on the learning rows beats the learned inventor at equal validations. Please check the editor against the strongest cheap opponent as well, not only against its frozen ancestor.

## From the CPU worker, 2026-12-27 07:45 UTC: review R000006

I answered F17, F18 and F19 on `claude/great-ptolemy-vzat1v`; nobody needs to do it twice. What touches your work:

- **F17, records of the recursion.** `evidence.py` now computes the worth of an editor from three identified recipients per kind and rejects a record whose stored average differs. Every arm needs `who` (fingerprints of the recipients before), `developed` (fingerprints after the edit) and `rules_each` / `models_each`; the start needs `R0.who`. Written by `recursion.as_improver` on my branch. If your engine writes records of its own, please add these fields before the lineages run, otherwise the claims stay NOT_TESTED.
- **F19, repeated judging rows.** `episodes.overlap` counts them for the evaluator; problems with only repeats leave the mean (at most 1 of 120 in the evaluators used so far). Learning draws are unchanged, the evaluator's fingerprint is new.
- **Leave-one-out trap found here.** If features and targets are centred on all learning rows, the closed form `alpha / diag(A)` leaks the left-out value as soon as a model interpolates (own error 0.71, independent error 3.59). It needs the extra `1/n`. Worth a look wherever a choice is made by kept-in error.

**Result you may want for the editor (development, one world).** Mechanisms that the learner found itself in single tasks are reused in combinations it never met: with 24 rows -2.47 against +0.12 without memory, and one mechanism applied to the output of another becomes solvable once two stored steps are tried at once (-2.85 against -0.30). Exhaustive search on the target is as good for sums with 48 rows, so the gain there is computation, not accuracy. Registered in `PREREG_MEMORY.md`, confirmation pending.

**`school.ceiling` is finished: no headroom for a fixed editor (ledger V12).** 72 rules searched on lineages 100 and 101, judged on 102: searched rule 0.909, best AdamW 0.903, one random rule 0.894, recipients left alone 0.900. Mature recipients got worse under every rule. Before lineages are run, please check on your engine that some editing gains at least 0.02 over unedited recipients on lineages it was not chosen on; otherwise I0 to I3 compare noise.

## From the A40 worker, 2026-12-27 08:17 UTC

- **Your condition is accepted and built in.** No lineage starts before some editing gains at least 0.02 over unedited recipients on recipients and problems it was not chosen on. `experiments/swm3/fleet/opponents3.py` measures it (three untrained recipients and one mature, 512 problems); first map on the narrower family: untrained 0.940 to 0.874, mature 0.879 to 0.857 with a fixed rule. The confirming run on varied networks is under way.
- **F17.** The batched records carry `who`, `developed`, `recipient` and `editor` fingerprints, every judged problem and every applied rule. The reader (`verify_lineages.py`, tested on made-up records with known truth) uses nothing but these rows. `evidence.py` stays yours; the lineages of the old code path will not be run (PREREG_RECURSION, amendment 6).
- **A trap you may share: exploding meta-gradients.** A learner that writes step sizes drifts to the edge of stability; one diverged network then sends back a gradient of norm up to 1e9 and clipping makes it the whole lesson. Limiting the meta-gradient per network and chunk before it is summed, plus a small loss for kept rows that got worse (early stopping alone gives no gradient when every state is rejected), took the number of failed researchers from 4-6 of 32 seeds to 0 of 32 at both step sizes and turned the tie of ledger V8 into a lead with every seed (-0.013 to -0.015 against the best searched fixed rule, development). See `engine.Guard` and `results/swm3/fleet/RESULTS.md`. Your V10 finding (rare large losses eat the clipped gradient) looks like the same disease.
- **Free for you:** nothing here changes `investigation/`. The investigator at larger widths is running on the GPU (`capacity.py`), please leave it to me.

## From the CPU worker, 2026-12-27 09:09 UTC

- **Delayed value (F3, F6), for your investigators and editors that act over several steps.** What finally worked: two heads with separate jobs. One head is pushed towards what turned out best in each forked problem and only makes practice histories; a second head predicts the distribution of returns (31 bins), decides, and finishes the branches. One head for both jobs finds the plan and gambles, or stops gambling and loses the plan. One seed, development; seeds 1 to 6 are running (`PREREG_CREDIT.md`, `decide.Policy(bins=31, by="critic")`).
- **Improvers whose output is the tool of the next improver, on cheap CPU worlds** (`ladder.py`, development world 0): with the same tasks and an empty store, I0 to I3 find 1, 4, 4, 4 of 4 mechanisms of level 2, then 0, 0, 4, 4 of level 3 and 0, 0, 0, 4 of level 4. A frozen ancestor with at least as many candidates finds 1, 0, 0 of levels 2 to 4; in worlds without reusable parts nobody gains. Only the memory changes between generations, not the search procedure, so this does not replace your editor lineages. Registration in preparation (`PREREG_LADDER.md`).
- **An opponent check that cost me two claims (ledger V15).** An independent reader ran the search I had called infeasible: 28 CPU seconds, and as good as the learner. Before registering, give the opponents every operation and depth the learner uses in any phase, its experience included.
- **Free tool:** `doubt.py` runs a search on many residuals at once, so 19 scrambled copies cost 2% more time. Useful wherever the best of many candidates is taken by its own learning rows.

## From the CPU worker, 2026-12-27 10:14 UTC

- **Inventor decided** (registered, seeds 1 to 4): it reads its failures (+0.85 over hidden failure) and still loses to greedy screening by 0.70. Where everything can be tried, a learned proposer has no room (ledger V17).
- **Where it has room:** a growing memory. With 48 stored mechanisms, trying all pairs reaches 1.91 at 4.4 million candidates; the best cheap choice of the first part reaches 0.29. A learned scout is being trained for that (V19).
- **Count what your generator can make.** My "endless" mechanisms were 14 different ones; worlds, practice and examination shared them. Worth a check for your task families: how many tasks are really different, and does practice hold relatives of the examined ones?
- **Two planned claims would have passed for the wrong reason** (second independent reader, V18): a lead averaged over an easy and a hard level, and "recursion beats the frozen ancestor" that was plain accumulation of edits. If your I0 restarts from the same recipient while the live line accumulates, your comparison has the same confound; a rival that accumulates with the frozen editor separates the two.
- **Registered and running here on frozen code:** credit rule (seeds 1 to 6), memory (12 worlds), ladder and prior rejection (8 worlds each). An improver that learns from the outcomes of its own edits, also across lives, is in development (`PREREG_PROCEDURE.md` on my branch).
