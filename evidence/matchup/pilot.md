# D09 pilot • decisions under incomplete evidence

**A measurable gap remains.** The blind design and active buyers
both have useful transcripts. The best decision is uncertain even
when counting every legal explanation is feasible. Use the original
distribution for the [practice study](practice.md), with the blind
design fixed for everyone. Retain the full conventional competition.

[Plan](plan.md) · [Screen](screen.md) · [Counts](duo_inverse.md)
· [Raw hashes](pilot.sha256) · [Tables](summary.json)
· [Replay](review/review.md) · [Risk bounds](review/limit.md)

## What can be learned at deployment

Eight paired groups, 512 independent new pairs of plans per group.
Each entry is the percent of correct choices. The opening, five-shift
purchases and answers are held identical across columns. Entries
at 32 use new cold fits. The frozen 16 program has exactly its 16
result after polarity refitting at 32. Reference scores are perfect.
All protected choices also give 100% on keep and recode.

| Class | Buyer | Cap | Old | Library | Logistic | Beam | Random | Inverse |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Same | Passive | 16 |82.59|84.18|81.84|83.74|77.71|86.04|
| Same | Fixed | 16 |82.59|81.01|77.64|80.37|74.63|83.76|
| Same | Design | 16 |82.59|84.06|81.81|82.23|74.63|86.91|
| Same | Active | 16 |82.59|85.21|80.76|82.40|75.88|86.60|
| Same | Design | 32 |82.59|85.40|85.08|84.47|76.46|87.74|
| Same | Active | 32 |82.59|85.28|86.62|87.57|76.59|88.79|
| Handoff | Passive | 16 |83.37|82.30|78.98|81.71|78.59|84.42|
| Handoff | Fixed | 16 |83.37|83.74|81.69|81.18|76.17|82.52|
| Handoff | Design | 16 |83.37|86.52|82.62|82.28|78.34|84.28|
| Handoff | Active | 16 |83.37|85.62|82.47|83.37|78.64|85.67|
| Handoff | Design | 32 |83.37|87.04|85.21|85.55|78.91|86.57|
| Handoff | Active | 32 |83.37|85.96|85.16|87.57|79.47|86.72|

There is no clear buyer winner. At 16 with the inverse, active
minus design has pointwise group bootstrap ranges of −1.56 to +0.66
points for same and +0.39 to +2.42 for handoff. The same pointwise
ranges for active rebuilding at 32 versus the frozen active inverse
are +1.25 to +3.17 and −0.29 to +2.34. The 200 simultaneous bounded
contrasts have very low precision over eight groups, including the
entire −100 to +100 range in these comparisons. The observed group
differences and all secondary results remain in the tables.
In the active path the old rule gets only 55.00% and 54.47% on the
equal-count cases. The 16 inverse achieves 73.61% and 64.75%.

## Information and solver limitations

Each known alternative can be separated by an isolated purchase.
Presenting one team alone or the other alone can give the same bit
under the old and new models. Presenting the two consecutively can
flip it, as the joint-event test shows. At the action level each
purchase returns the result of a complete schedule comparison.
The example is complementarity inside one schedule. It does not
show a multi-purchase policy advantage. When nothing changed, the
initial tie already attains perfect quality. Additional purchases
cannot improve it and have positive cost.

The active changed supports span 24,430 to 6,202,737 at 16, and 13
to 155,785 at 32. Programs can match on all purchases and disagree
on future requests. A separate calculation of conditional risk
used 32,768 draws and 32,768 unseen schedules per transcript.
Mean minimum error over the sixteen active changed records is
13.98% at 16 (simultaneous simulation range 13.64% to 14.59%)
and 11.47% at 32 (11.13% to 12.08%). These bounds concern simulation
under the supplied marginal prior and sampled records. They cannot
establish which method wins on a fresh panel. The 16 inverse leaves
about 1.82 points of conditional error above the unconstrained
decision. The actual chosen representative maximizes agreement
with a random posterior graph on auxiliary pairs, a weighted
objective that differs from hard agreement with majority labels.
Averaging conditional contributions into one program is a strong
alternative to a sparse estimate of a particular hidden model.
The additional measurements available to a cold rival could exceed
the entire opportunity to improve the 16 predictor.

## Verification and bill

The separate reader reconstructed all 4,096 answers, 1,024 buyer
records, 2,816 fits, 23,339,008 batched D01 frames and all tables.
It shares the C++ counts and rank draws, with independent agreement
calculations. The five reader and three limit checks passed. Earlier
off-panel integration exposed a five versus ten shift array mismatch.
Keeping two separate input matrices fixed it before registration.

The registered pilot used 237.44 CPU seconds, including 84.79
buying, 35.46 in the other controls, 76.94 for the inverse
and 32.24 for fresh grading processes. Maximum observed resident
size was 54,388 KiB. Each of the 128 paths paid 32 comparisons or
80 assignment bits per comparison. A maximum deployed program had
41 nodes, two cells and 16,185 bytes. The independent posterior risk
simulation took about 105 additional CPU seconds. Startup, compilation
and verification are incompletely metered. No total cost or
efficiency claim. Neither retention nor transfer was tested here.
D09 remains held.

```sh
python -m matchup.experiment 0 1 2 3 4 5 6 7
sha256sum -c matchup/pilot.sha256
python -m matchup.report | cmp - matchup/summary.json
python matchup/review/verify.py
python matchup/review/limit.py | cmp - matchup/review/limit.json
```

The first command resumes from local checkpoints. In a fresh checkout
it repeats the pilot with new timing measurements. The subsequent
checks use the published archives.
