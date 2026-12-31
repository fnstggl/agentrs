# Conditional search recovered these installations

Retire scheduling for D09 superiority. The initial rule merges two jobs
of one type with two disjoint jobs at equal duration eight. In the
first group the two take 32 and 16 ticks under Coupled and 24 and
16 under Handoff. All eight groups also have a pair taking 32 versus
16 ticks when reversed under Handoff, while Coupled stays at 32.
The installed rules can express the distinction. Their true D01 graphs
with a fresh meter hit every long target at 16 and 32 for all buyers.

[All results](result.json) give exact prices out of 1,024 within
tolerance. Each triplet gives first fit at 16, refit of those bytes
at 32, then new construction from all 32.

| Purchases | Method | Coupled | Handoff |
|---|---|---|---|
| Passive | Local | 18 / 20 / 17 | 16 / 16 / 13 |
| Coverage | Local | 40 / 15 / 29 | 35 / 27 / 21 |
| Committee | Local | 44 / 11 / 66 | 30 / 34 / 18 |
| Conditional | Local | 26 / 11 / 11 | 28 / 14 / 30 |
| Conditional | Incidence | 73 / 24 / 1,024 | 53 / 29 / 1,024 |

The last two rows use identical observations. Local search picked the
correct timing law in every one of these 16 changed installations, yet
at 32 differed on 999 pair conflicts per law across the eight groups.
The conditional solver recovered all conflicts and, in Handoff, all
endpoint equalities. Its 1,684 directed discrepancies in Coupled have
no effect on that law. The solver hit every control at both budgets.
It uses a supplied symmetry reduction, buyer and exact filtering on
inferred integer times. No learner was trained. With 29 methods and
10,295 contrasts the simultaneous radius is 179.78 points before
clipping. Every interval includes zero. The observed ceiling prevents
positive strict differences on this pilot.

## Information and limits

The [independent readback](review/calendar_review.md) checked 2,320
exports, 3,480 refits and 445,440 long forecasts, all acquisition
records and a sample of native proposals. At 16 even granting the law,
meter, first 22 assignments and paid clean times leaves 3,136 choices
for the two untested types on each of these adaptive histories. The
conditional optimal expected hit rates averaged 51.47% and 55.20%.
These need not bound realized scores. At 32 each hard-decoded support
contains just one dynamic assignment modulo the relevant symmetries.

This result cannot hold for all installations. The [separate
check](review/serial_bound.md) shows why. At most 270 of 276 type
pairs can appear adjacently in 30 optional probes. A single uncovered
conflict can change the goal while leaving every paid answer serial.
Deciding that all orders serialize requires exactly 33 total clean
readings in the worst case. On a constructed installation, the buyer
stops seeking distinctions after nine and a legal two-job query would
reverse the decision. Keep that negative alongside the pilot ceiling.

## Costs and next test

Through 32 the conditional buyer used 11,242 actions and 50.21 CPU
seconds in total across 40 cases. Its 80 independent fits took
15.17 seconds. The local suite took 17.13 on the same orders. All
individual runs stayed eligible. [Carrying the bank](cache_results.json)
across requests saved 31.07% overall, 12.613 versus 18.297 CPU seconds.
Seven of eight groups exceeded 20%. Logical storage reached 6,125,851
bytes. At a single request totals were 6.232 versus 6.218 seconds with
identical algorithmic counts. All 400 outputs agree across matched
methods. Learned retention is **NOT_TESTED**. Timings rely on original
clocks. The independent reconstruction omits mutation generation.

Recheck with `python -m makespan.result`, `python -m makespan.cache_report`
and the linked readers. The [next pilot](../resolver/plan.md) measures
a probability when a different latent version can handle every request.
Its uncertainty persists even if measurements have no additive error.
