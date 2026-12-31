# Correct choices under ambiguity, then complete recovery

Retire this source for superiority. D09 remains on hold.
A fresh conventional decoder reaches 100% at 32 orders on
**both** adaptive schedules. One leaves competing assignments.
The other produces unique solutions on these eight groups.
Practice cannot improve those measured scores.

## What worked

A hit is a comparison between the sum of a few file sizes
and the available space. To find the right set, condition on
the preceding paid hit bits. A request moves to the front on
every access under Recent, only on insertion under Arrival.
The ordered set need only track four distinct names. One or
two always fit and five never fit. A return to position three
or four gives an inequality. Intersect the constraints in
each session before computing its likelihood. The independent
[constraint solver](review/rival.md) checked 1,125,000 direct
traces. The [separation argument](review/limits.md) also shows
why nine requests are necessary for one universal policy test.

Quality in percent equals 100 times one minus the mean absolute
probability error. Each mean uses eight paired groups. Center
takes a likelihood-weighted representative of the distinct
successful coordinate fits, using a near-optimal fallback
if necessary. Rival propagates signed bounds, samples when
a count is too expensive, then projects using simulated goals.
All head fits start over. For both methods the frozen 32 means
match their 16 means. See [scores](scores.json.gz) for every
method and all current and tail errors.

| Schedule | Policy | Center 16 | Fresh 32 | Rival 16 | Fresh 32 |
|---|---|---:|---:|---:|---:|
| Browse | Arrival | 95.43 | 97.52 | 95.56 | 97.24 |
| Browse | Recent | 96.70 | 97.91 | 96.90 | 97.81 |
| Cycle | Arrival | 97.12 | 98.99 | 97.23 | 99.10 |
| Cycle | Recent | 98.15 | 99.38 | 98.13 | 99.37 |
| Adapt | Arrival | 97.71 | 100 | 97.84 | 100 |
| Adapt | Recent | 98.49 | 100 | 98.57 | 100 |
| Active | Arrival | 98.09 | 99.88 | 98.32 | 100 |
| Active | Recent | 99.87 | 100 | 99.81 | 100 |

On Adapt at 32, treating capacity as redrawn at each return
leads to 98.79 and 99.27. Correcting just the likelihood,
with the same starts and sweeps, gives 99.86 and 99.92.
Taking the medoid as well removes the remaining errors.
The changes at 16 are smaller and sometimes unfavorable.
With constant sizes of six the full pilot gives 93.31 and
95.07. The latter already meets the target on average.
Starting from immediate repetition gives 76.27 and 74.38
on Adapt. The three controls and true-state fits all admit
exact solutions at both budgets.

## Why exact recovery is conditional

For the eight Adapt groups at 32 the numbers of compatible
assignments are 2,1,2,1,2,1,1,3 under Arrival and
2,1,2,1,2,1,1,9 under Recent. In the last Recent case,
the realized size vector receives about .3934 of the
conditional mass. Four structural examples have another
solution tied for the largest likelihood. Perfect recovery
of all Adapt vectors depends on the particular draw.
Active yields a singleton in every case. Center nonetheless
misses one Active Arrival vector and loses 239 thirds on
the held-out requests. Rival recovers them all.
Those conclusions use [fresh counts](review/residency_bounds.json).

By contrast, no experiment can distinguish every possible size
assignment. All vectors in {7,8}²⁰ give exactly two resident
files. There are also behaviorally different assignments that
are very difficult to distinguish. In one sparse family only
a single triple can fit, and only at the highest capacity.
The resulting full-prior lower bound on mean error is tiny.
It does not rule out the quality target. This distinction
between uncertainty and literal recovery matters for any
future learner.

## Work and limits

The 160 tapes cost 92,160 moves. Buying cost .082, .079,
2.161 and 6.837 CPU seconds across forty devices per schedule.
Summed Rival fitting costs before refit at 16 and fresh 32
were 3.746 and 4.295 for Browse, 3.855 and 1.415 for Cycle,
3.109 and .137 for Adapt, 1.719 and .058 for Active.
All 160 purchase sequences and 2,880 ordinary program builds
reproduced. No cap misses. Main grades number 4,640 and
service grades 960. [Reproduction](reproduce.md) separates
engineering fixtures and verification. Process startup, design
work, failed grader overhead and independent checks have
incomplete cost coverage. No total-efficiency claim.

**RETENTION_UNSUPPORTED** in the [repeated service test](service.md).
At 4, 8, 16 and 32, keeping the previous medoid as one of the
starts costs 1.771 cumulative solver CPU seconds across forty
installations. Erasure takes 1.957, ordinary incremental
constraints 1.733, caching a consistent answer 2.051, full
fresh search 3.786. A single full final call takes 1.534.
With eight orders on Recent, retention scores 97.25 versus
97.38 for erasure. Both quality parity and the proposed saving
fail. Incremental constraints reproduce the erased fits.
No observation arrives by 16 primitive moves. Unchanged needs
none and the other controls reach the target with one order.

All 4,835 simultaneous paired intervals span zero. With eight
groups the distribution-free half-width before clipping is
190.45 points. The 50,000-contrast allocation would need 7,429
groups for 6.25 points. More precision cannot create headroom
on a perfect transcript. These were human-supplied solvers.
No training, structural revision, transfer, locked replication
or outside sign-off was attempted on this saturated screen.
The key simplification was that observed outcomes disclose
the entire order of state updates. Test that explanation where
an unobserved decision changes later evidence.
