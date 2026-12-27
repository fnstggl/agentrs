# Preregistration: does the learner reuse computations it discovered itself in combinations it never met?

Written 2026-12-27. Known at this time: development world 0 only (one seed), incomplete. Confirmatory: worlds 1001-1012, each with four hidden mechanisms, experience and targets of its own. None of them has been generated. The registration is final once `remembering.0` and `remembering.1` have finished without a defect; changes after that are amendments below, made before world 1001 is run.

**Process.** 48 tasks of experience (128 rows), each with one unknown mechanism or, in 30%, none. The learner grows a program for every task, keeps parts whose removal worsens its own leave-one-out error, strips argument names, merges computations that behave alike, and stores the result in a file. New tasks (24 or 48 rows, 24 per cell) contain two or three mechanisms, as a sum or one applied to the output of another. No task of the experience contains more than one. The learner is not told which mechanisms exist, how many, or which are in a task.

**Unit.** World (12). For every world the mean log independent loss relative to the start over the named cells; difference (other minus own); 95% t interval. SUPPORTED if above 0 with a mean of at least 0.3; UNSUPPORTED if the upper end is below 0.3; else INCONCLUSIVE. With several opponents the best one *in every world* counts, which favours the opponents. Code: `evidence.claim_memory`, `claim_needed`, `claim_accumulates`.

| Claim | Opponents | Cells | Expectation |
|---|---|---|---|
| own discoveries beat every search without memory | none, direct | sum2, nest2, sum3 at 48 | SUPPORTED, because of nest2 |
| sums from few rows | none, direct | sum2, sum3 at 24 | SUPPORTED |
| sums from more rows | none, direct | sum2, sum3 at 48 | **UNSUPPORTED**: exhaustive search on the target does it as well |
| one applied to the output of another | none, direct, random ahead, unrelated ahead | nest2 at 48 | SUPPORTED |
| beats memories without the mechanisms | random ahead, unrelated ahead | sum2, nest2, sum3 at 48 | SUPPORTED |
| needs selection and combination | nearest, together | same | SUPPORTED |
| beats a shared network | network | same | SUPPORTED |
| each stored computation is needed | itself without the abstraction; damage on tasks that hold the mechanism minus damage on the others | sum2, nest2 at 48 | SUPPORTED |
| experience accumulates | memory after 4 against 32 tasks | sum2, nest2 at 48 | SUPPORTED |

**Also reported, without a test:** candidates looked at and CPU seconds per target, cost of building the memory, average cost over N targets and the break-even; `true` (privileged) as the ceiling; how many mechanisms were found; three nested mechanisms.

**What a positive result would mean, and what it would not.** The stored computations are found by the learner from data (provenance class: autonomous within a given set of eight operations). The search, the leave-one-out criterion, the merging rule, the two-step lookahead and the worlds are written by a human or by Claude and are not discoveries. No network is trained here: this is reuse of discovered structure, not evidence for a learned policy. Worlds are synthetic and share the operations with the learner.

**Same threshold everywhere.** 0.2 in the learner's own error for all arms, taken from practice problems of `building.conventional.0`, not from these worlds.
