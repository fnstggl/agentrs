# A frozen majority rule can make successful repair impossible

**D09 stays open. Retire this one-bit practice comparison for
superiority.** More states cannot fix a wrong sign of response to
new data. For the specified three-state law and 32 public word
designs, even an arbitrarily large frozen representation with this
refit cannot match a legal three-state fresh fit in conditional
expectation. This is an internal diagnostic, with no G2 promotion,
retention estimate or claim about a different task or readout.

## A pair of histories requiring reversal

In [case 12](test_threshold.py) two compatible three-state tables
with shared decoder 010 have row-major transitions 201212101 and
201012101. They agree on all first 16 words. The later replies are

```text
0111010000011000
0111010010011000
```

Only observation 25 rises. On six goals, including
0100100112220, the correct answer **falls** from one to zero.
For a fixed output state, adding one positive vote in place of a
negative vote cannot reduce its majority. This applies to the
fallback too. All four compatible named pairs are two copies of
these behaviors under relabelling. The refit bound is 244 correct
out of 256 equally weighted decisions. The first consistent fresh
program gets all 256.

[Conditional test](threshold.md) · [Integer results](threshold.json)
· [Independent calculation](review/threshold_check.md)

| After 32 public words | Conditional expected accuracy |
|---|---:|
| Frozen, unrestricted size, shared-state upper bound | 97.0122% |
| Frozen, independent thresholds per goal, upper bound | 97.3700% |
| Fresh, first compatible transition in fixed digit order | 98.1218% |
| Fresh, projected compatible program | 98.4031% |
| Unrestricted posterior bit decisions | 98.4465% |

The 32 cases contribute equally. Each integrates over every compatible
table and decoder at 16, including unchanged cases. Together these
include 240,758 labelled possibilities and 925 different later vectors
summed within cases. Of 2,048 goal positions, 916 had a strict loss
from the threshold restriction relative to the posterior vote. The
independent reader confirms the simpler threshold bound and first
solver at every case, and gives the stronger joint bound. The gap
against the first solver suffices without the projected solver.
This treats the words as fixed, the early data as observed and the
remaining answers as unknown. The numbers do not bound any particular
realized score or an experiment choosing later words in response to
the new labels. There is no population or cost-parity inference.

## What the learned search actually did

[Practice](practice.md) · [Search](search.md) · [Results](outcomes.json)
· [Independent grades](review/paired_check.md) · [Training replay](review/course_check.md)

The network predicts replies after one or two events and which
histories with a common reply will eventually disagree. The native
search uses those predictions to decide which delayed calls to create
and keep. It fits only the paid rows. Exact hits below are out of
6,144 over the same 96 exposed cases. The middle column fits fresh
heads on unchanged early bytes. The last column allows new structure.

| Decision rule | 16 | Frozen 32 | Rebuild 32 |
|---|---:|---:|---:|
| Learned, both terms | 5388 | 5440 | 5775 |
| One pass | 5160 | 5249 | 5681 |
| Initial model | 4702 | 4816 | 5232 |
| Shifted feedback, across size | 4753 | 4890 | 5314 |
| Shifted feedback, within size | 4755 | 4900 | 5321 |
| Empirical base rates | 5164 | 5288 | 5683 |
| Pair disagreements only | 5407 | 5431 | 5786 |
| Reply forecasts only | 5153 | 5206 | 5634 |
| Reordered pooled search | 5364 | 5426 | 5806 |
| Conventional state merging | 5608 | 5610 | 5867 |
| Constant | 4612 | 4678 | 4678 |
| Last event | 4947 | 5042 | 5042 |
| Last two | 4971 | 5147 | 5147 |

All 192 replay checks matched. The search is a fresh procedure at each
prefix. Replacing the last eight measurements by different legal words
[changed](reopen.json) all 96 rebuilt scores and 50 selected updates.
Restoring evidence restored the results. None of the 16-prefix outputs
changed. This is a sensitivity check, with 768 replacement purchases
and 4,091 events. It establishes no learned incremental revision gain.

At 16, the trained scorer reduced unpaid suffix squared probability
error from the empirical 0.21725 to 0.12862. For locally compatible
pairs the change was 0.14531 to 0.13626. On copy alone the latter
worsened from 0.16461 to 0.19914. The representation improved over the
untrained control yet lost 220 hits to conventional merging. On 50
cases with exact behavior absent from practice, it scored 2,545 of
3,200 against merging's 2,682. For the other 46, scores were 2,843 of
2,944 and 2,926. On copy, familiarity coincides with a change in
minimal behavior size. Both feedback shuffles also alter the scored
target distribution. Neither split identifies a pure causal effect.

At 16, 24,216 submitted tables represented 14,669 distinct behaviors
within cases. The true behavior was available in 63 cases and chosen
in 32. The best on these evaluation words in hindsight scored 5,940.
Switching only the final ranking of those same programs to the pair
term recovered 118 hits. Generation also matters. Base-rate search
made the true behavior available in 69 cases. Five empty control pools
at 32 received zero. [Numerical and naming tests](review/beam_check.md)
show order sensitivity under pruning and at binary64 near ties. The
cross-ranking diagnostic rounds rival scores to twelve decimals. The
primary scores always use the original summation. The pooled variant
also changes event ordering and polarity normalization. Its separate
forecast tensors were not archived. Independent checks cover deployed
behavior but omit that variant's preselection score digests.

## Ranking and available information

[Projection plan](project.md) · [Choices](projected.json)
· [Grades](projected_grade.json) · [Separate reader](review/projection_check.md)

| Candidates and retrospective choice | 16 | Frozen 32 | Fresh 32 |
|---|---:|---:|---:|
| Learned pool, empirical medoid |5433|5466|5833|
| Learned pool, posterior projection |5594|5595|5881|
| Learned pool plus merger, projection |5607|5608|5891|
| Base-rate pool, empirical medoid |5401|5426|5844|
| Base-rate pool, posterior projection |5608|5628|5893|
| Base-rate pool plus merger, projection |5608|5628|5890|

The strongest simple projection wins over learned search with either
refit. Use it as incumbent. Each projection maximizes agreement on
256 independent unlabelled proxy words under the exact iid mixture
prior. Coincidences with evaluation words occurred without access to
those word lists or labels. The method can be misspecified on copy.
The unprojected mixture taking a separate decision at every actual
goal gives 5,615 and 5,926. It is outside the one-graph comparison.

## What could additional memory recover?

[Local proof](review/split_check.md) · [Delayed proof](review/delay_check.md)

Keep the base-rate projection fixed at 16. The best late binary
partition of each state's incoming edges reached 5,689 with refit.
Even an unrestricted prediction for each incoming edge reached only
5,761. Allowing a recurrent bit to propagate through subsequent calls
raised the best refitted score to 5,865, still short of 5,893. Preserving
every early prediction reduced this to 5,797. A reader enumerated all
177,337,536 programs by a different algorithm, confirming all 480
maximum scores and witnesses. The delayed refit peak exceeded fresh
on iid4 and copy by five and four, but trailed by 37 on iid3. With an
arbitrary hidden-label readout the aggregate peak rises to 5,936.
These maxima are diagnostic, never training signals.

## Costs and scope

The three training modes consumed 143.30 measured CPU seconds for the
updates and shared 8,192 practice cases costing 2,118,260 purchased
words and 12,694,853 events including counterfactuals. Acquisition
generation took 6.57 CPU seconds. The primary learned beam attempted
256,530 returns, rejected 69,573 conflicts and pruned 79,191 partial
programs. All arms together used 6.41 seconds in recorded fit sections
and 6.04 for replay, excluding grade, verification and file I/O.
Exact goal diagnostics took 21.07 seconds. The separate projection
used 59.35 seconds for the posterior and 10.61 for its decisions.
The native feedback-bit scan took 9.28 seconds. Conditional support,
choice, grade and thresholds took 1.19, 18.17, 9.44 and 2.38 seconds
respectively. These timings have different scopes. No budget-matched
superiority, operational retention or transfer experiment is inferred.

Next investigate whether an executable relational representation can
express negative dependence between two new observations. Preserve the
failed majority comparison. Use the counterexample as a regression
only. A more expressive head would be an engineering change available
equally to all methods and would require a separate prospective test.

[Reproduce the checks](repeat.md)
