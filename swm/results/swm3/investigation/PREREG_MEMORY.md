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

## Amendment 1 (2026-12-27 08:32 UTC, committed in e587ecf56, before any of the worlds 1001-1012 was generated)

An independent check of the code (`VERIFICATION.md`, V1) and development worlds 0 and 1 (and 900, 901 of the checker) led to these changes. **They are informed by development results; the confirmatory worlds are untouched.**

1. **`direct` was judged on other problems than the rest** (smaller worlds have other random numbers). Repaired: every arm solves the same problems. The four claims with `direct` could not have been decided.
2. **The text called the strongest search without memory infeasible. That was wrong.** All pairs of the 80 two-step computations cost about 14 million candidates and 25 CPU seconds per problem, and reach the quality of the memory on nested tasks. It is now the opponent `direct ahead` (first 16 problems of the cell; all arms are then compared on these 16).
3. **What memory can still show on nested tasks is less computation, not better quality.** New claim: not worse than `direct ahead` by 0.3 (whole interval) and at least 5 times fewer candidates per problem (lower end), the cost of the experience spread over the 24 problems included.
4. **Pairs compete with single steps on every turn** instead of waiting until no single step helps (ledger V14). Same for all arms with lookahead.
5. "Needs selection and combination" is tested on sums only and without lookahead on both sides; before, only the learner had it.
6. "Each stored computation is needed": the least needed one counts in every world.
7. "Experience accumulates": after 4 tasks a computation counts as found when it helped once. Under the old rule (twice) that memory was empty.
8. The shared network gains nothing on this experience, also in two stronger versions tried by the checker. It is reported and supports no claim.
9. Memories without the mechanisms are compared with and without lookahead; the better one counts.
10. Cells `single` and `nest3` are dropped to save time.

| Claim now | Opponents | Cells | Expectation |
|---|---|---|---|
| nested, better than every search without memory | none, direct, direct ahead | nest2 48 | **UNSUPPORTED** |
| nested, as good as the exhaustive pair search with at least 5 times fewer computations | direct ahead | nest2 48 | SUPPORTED |
| sums from few rows | none, direct | sum2, sum3 at 24 | SUPPORTED |
| sums from more rows | none, direct | sum2, sum3 at 48 | UNSUPPORTED |
| beats memories without the mechanisms | random, unrelated, each with and without lookahead | sum2, sum3, nest2 at 48 | SUPPORTED |
| sums need selection and combination | nearest, together (against `learned` without lookahead) | sum2, sum3 at 24 and 48 | open (0.3 to 0.6 in development) |
| each stored computation is needed | itself without one | sum2, nest2 at 48 | SUPPORTED |
| experience accumulates | 4 tasks against 32 | sum2, nest2 at 48 | open |

**Also to be said with any result:** all mechanisms of these worlds are among the 80 two-step computations that the experience phase tries exhaustively. "Discovered" means: selected from data out of a complete list that contains the answer. Mechanisms that are in no list are the subject of the ladder experiment (`PREREG_LADDER.md`).

## Amendment 2 (2026-12-27 09:15 UTC): restart on faster code, nothing else

World 1001 had been running for 30 minutes on commit f756614f0 when the search was made about twice as fast (single precision inside the pair search, independent rows no longer touched while searching; the chosen candidate is computed exactly as before). The run was stopped before it wrote a record, and all twelve worlds start again on one new commit. **Disclosure:** the log had already shown the mean losses of most arms of world 1001. They led to no change of arms, cells, thresholds, claims or number of worlds. (Added 10:50 UTC: at 09:32 UTC I saw a few log lines of world 1001 once more, of the second run, while looking for its progress. Nothing was changed after that either; amendment 3 rests on the generator alone. The job is exported with both of its starts.)

Check on development world 0: all arms, candidates, removals and the accumulation curve are identical to the old code to every printed digit, except the memory `unrelated` (ties between equally good computations on tasks without anything to find are broken by rounding): 0.10 / 0.50 before, -0.01 / 0.45 after.

## Amendment 3 (2026-12-27 10:10 UTC, no result read except the disclosed lines of world 1001): the worlds share their mechanisms

The generator of these mechanisms (two operations on two or three inputs, clearly more than one operation can explain) knows only **14 really different ones** (correlation below 0.8). The twelve worlds draw four each: 13 different mechanisms, used 1 to 8 times. This was found while preparing another experiment and changes the meaning, not the runs:

- The unit stays the world, with its own experience, tasks and combinations. The intervals hold for **new combinations and new data from this family of 14 mechanisms**, which the twelve worlds nearly exhaust. They say nothing about mechanisms outside it.
- Memories of other worlds are not used as an opponent here (`unrelated` comes from experience without mechanisms, `random` leaves out the mechanisms of the world), so no opponent holds a needed mechanism by accident.
- Variety is the subject of the ladder experiment: 30 development ladders held 30 different mechanisms on level 1, 118 of 120 on level 2 and 120 of 120 on levels 3 and 4.

## Amendment 4 (2026-12-27 10:55 UTC): an unplanned interim look

At 10:53 UTC I regenerated the efficiency table and it took the registered worlds that existed (1001 to 1005 of 12). I saw, for the cell "one mechanism inside another, 48 rows": own memory -2.64 [-2.80, -2.47], exhaustive pairs without memory -2.76 [-2.88, -2.64], 0.92 against 13.9 million candidates per task, break-even after about one task. No other cell and no claim was computed. **Nothing changes:** the worlds run on frozen code, their number stays 12, arms, cells, margins and claims stay as registered, and no claim is decided before the twelfth world. The tool now refuses incomplete registered families.
