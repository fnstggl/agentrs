# The local scorer changed proposals but never supplied a full structural fit

Keep D09 on hold. Preserve the conventional solver and retire this
development application. The [pilot](pilot.md) already exhausted
active quality on both classes at 32. The remaining question concerned
[early proposal coverage](writer.md). On the 96 structural tapes
across all three schedules, eight procedures supplied **73,728**
programs. None fit all 16 measured logs. None hit all 128 fresh
terminals. Even selecting among the live programs with knowledge
of the best future terminal count would leave substantial errors.
This excludes a ranking-only repair of those lists.

[Replay commands](reproduce.md) · [Counterfactual practice](practice_check.md)
· [Training replay](review/train_check.md) · [Assembly replay](review/writer_check.md)
· [All results and times](summary.json) · [Contrasts](effects.json)

## Primary development comparison

Terminal hits out of 2,048 in each structural class, using the
disagreement buyer's observations. Direct means the best of 96
according to the first 16 measured logs. Hybrid supplies those 96
to native search, displacing 96 initial draws at each restart. The
two columns for each method also apply to the same graph refit at
32. No frozen orientations changed in either deployment.

| Policy | Direct branch | Direct path | Hybrid branch | Hybrid path |
| --- | ---: | ---: | ---: | ---: |
| Flat | 334 | 356 | 2,033 | 1,947 |
| Correlation | 382 | 377 | 2,012 | 1,919 |
| Random weights | 334 | 356 | 2,033 | 1,947 |
| 100 tasks | 334 | 356 | 2,033 | 1,947 |
| 1,000 tasks | 572 | 463 | 2,031 | 1,914 |
| 10,000 tasks | 659 | 487 | 2,011 | 1,919 |
| No messages | 618 | 543 | 1,988 | 1,947 |
| Shifted credit | 403 | 391 | 2,012 | 1,914 |

Native without injection scored 2,034 and 1,907. Extended native
scored 2,048 and 1,960. Both full reconstruction and pooled selection
at 32 scored 2,048 in each class. The short library scored 765 and 486
at 16. With hindsight the best terminal counts in the 96 live
proposals sum to 722 and 631. There is a selection gap, but even
completely closing it cannot reach the conventional solver.

On the active keep, invert and reroute cases the live direct outputs
scored 1,402, 1,403 and 1,093, each out of 2,048. All hybrids reached
2,048 in each control because the conventional raw-channel shortcut
avoided injection. Forcing a large expression even when a column fits
is unsafe. No control protection is attributed to the writer.

## Where the learning signal stopped

Against the untrained network under identical noise, the live network
changed 5,853 of 9,216 initial choices on the structural tapes, with
only 38 unchanged eight-step paths. Of the 768 reference internal
expressions counted separately by tape, a live direct winner reproduced
37 up to commutation. Flat winners reproduced 13 and no-message winners
38. Across the whole slate, live reproduced 240 and flat 246. The
reference syntax was possible in only 468 of the live slots.
[Schedule evidence](structure.json) diagnoses this particular syntax,
with no assumption that it is uniquely necessary.

The learned supply reached initial populations 464 times out of
21,600 repeated insertions, versus 31 for flat. No supplied syntax
from any arm appeared in a reported final population, archive, or
shortlist. Descendants can differ. On active path group 3 the live
hybrid changed 15 correct terminals to 27. Flat also reached 27.
The live hybrid lost 21 previously correct terminals in branch group
0 and two more in group 14. Injecting random programs even solved
path group 15 where the live hybrid missed 28. Insertion changes
the random tape and work. It cannot identify a particular cause.

On dense structural tapes live hybrid scored 3,954 of 4,096 versus
3,926 without injection and 4,084 for no messages. On paired tapes
the corresponding scores were 3,654, 3,621 and 3,555. Flat supply
reached 3,990 and 3,664. On the primary design it reached 3,980
versus 3,930 live. Preserve the stronger rivals. No retuning.

## Scope, uncertainty and cost

There is one training history and 16 development groups. No independent
practice effect is identifiable. An exploratory [group bootstrap](paired_effect.py)
resamples the 16 groups jointly over 68 active contrasts. The 95th
percentile of the maximum absolute centered difference in 100,000
resamples is 14.94 points. Conditional on this history the live
hybrid minus ordinary native is −1.12 points on branch and +0.59 on
path, with approximate joint intervals [−16.06, 13.82] and
[−14.36, 15.53]. Direct versus native is −67.14 and −69.34.
The simultaneous independent-group Hoeffding radius is 99.43
points, revealing how little a distribution-free guarantee can say
here. Neither procedure supports confirmation, rare-harm bounds or
replication. No positive selection from post hoc comparisons.

In total 1,920 proposal paths required 1,474,560 chosen actions.
Writer generation took 1,184.83 CPU seconds across all arms, of
which live took 171.20 including 95.16 for features and 71.20 for
scoring. Seeded native fitting added 166.71 across arms and 20.84
for live. Writer process peak was 395,448 KiB. Deployment, refit
and coverage are itemized separately. See [pilot](pilot.md) for prior
practice and acquisition. Charging the same number of initial slots
does not equate CPU consumption. No total efficiency inference.

The combined shell launcher returned status 1 after all 240 final
grade commits. There were no exceptions or partial records. This
environment reproduced that status with an explicit shell exit of
zero after setting strict options, including on a three-worker test
with each child status printed as zero. Ending with a success test
instead returned zero. The original child statuses were not printed.
Each writer reopened separately with exit zero and identical progress
lines. SHA-256 checks of all 483 files before and after showed no
changes. The independent reader verified every lock and grade, with
numerical replay on 534 paths and native replay on 72. An artificial
review fixture needed correction. No scientific record was replaced.

## Operational conclusion

**RETENTION_UNSUPPORTED.** The [two-request simulation](service.md)
serves 80 streams and 5,120 terminal predictions at each deadline.
All 2,400 individual requests across methods and schedules were served.
Cache and incremental totals for the hybrid were 64.76 and 64.82
CPU seconds, with identical 5,043 and 5,036 hits at successive
deadlines. Recharging selection both times cost 128.05. Native caching
took 8.56 with 5,050 and 5,042 hits. Fresh native took 17.13 with
5,050 and 5,120. Single final native reconstruction took 9.31.
The writer carries no additional learned state across requests.
Two absolute error sums and the frozen bytes are sufficient. Historical
selection charges include verification of the supplied bank even
in the direct service arm. Peak measures the replay process.

## Next mechanism

The generator repeatedly scored local candidates against a final
answer that could hide or reverse their effects. The grammar, schedules,
forced placement and search are supplied. No fresh reuse, late revision
or causal invention credit follows from this screen. Replace local
agreement as the sole training context with explicit counterfactual
execution of a missing operation in an evolving program. The next
question is whether that conditioning can recover changes in state
which affect the output only through later, contingent updates. Keep
no-edit, ordinary search, stronger reconstruction, and feedback-disabled
alternatives on equal evidence.
