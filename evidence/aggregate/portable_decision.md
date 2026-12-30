# Anonymous term transfer result

**No learned transfer advantage across the primary comparisons.** The
[prospective design](portable.md) tests a single expression from a
supplied library after the original aggregate result. It neither changes
the editor nor constitutes another revision.

The complete live and Gaussian donor graphs agreed in 16 of 48 pairs.
After removing bindings and keeping only the first non-plain expression,
they agreed in **45 of 48**. Every donor supplied an expression. Exactly
one binary choice survived. No anonymous payload specified a physical
connection. The evaluator supplied the same-law pairing, even though
the new bindings had to be estimated from public reports.

## Results

Exact count hits per 4,096 requests, with 16 groups sharing goals across
methods and laws. All graphs were frozen at 16. Each column represents
a separately fitted head. No goal represented a separate training run.

| Source or control | Select 16 | Select 32 | Store 16 | Store 32 | Plain 16 | Plain 32 |
|---|---:|---:|---:|---:|---:|---:|
| Live intact | 1306 | 1431 | 783 | 849 | 1788 | 3643 |
| Gaussian intact | 1298 | 1426 | 783 | 849 | 1788 | 3643 |
| Deleted or no fragment | 1219 | 1425 | 537 | 477 | 2278 | 3915 |
| Live wrong binding | 1261 | 1438 | 712 | 807 | 2360 | 3875 |
| Live misleading donor | 1186 | 1355 | 622 | 612 | 1838 | 3628 |
| Live irrelevant donor | 1314 | 1440 | 601 | 593 | 1946 | 3700 |
| Mixed search from scratch | 1231 | 1393 | 831 | 834 | 1829 | 3582 |

* The live select margin over Gaussian came entirely from groups 1,
  4 and 5, with two wins and one loss at each cap. In 13 of 16 groups
  the irrelevant donor reproduced the live intact expression. It scored
  eight more hits than live intact at 16 and nine more at 32. Swapping
  slots after binding also beat intact at 32.
* All store donors conveyed the same update rule under both methods.
  At 32 this rule beat raw flags in every group and beat the swapped
  binding in 11, tying once. It cannot identify an effect of learning.
  All 16 store panels had multiple minimizing bindings at 16. Lexical
  tie-breaking selects one, with no guarantee of its causal relevance.
  Mixed search beat intact by 48 at 16 and trailed by 15 at 32.
* Even misleading donors improved on flags for store, by 85 and 135
  hits for live. They lost 33 and 70 for select. For the plain
  replacements the intact live expression lost to flags in 15 of 16
  groups at each cap, 490 and 272 fewer hits in total. Plain recipients
  use select and store donors as the two negative controls.
* Every restored and sham program matched intact bytes, weights and
  predictions. Deleted and no-fragment deployments also matched exactly.
  An operation supplied by the family can help a new recipient. This
  diagnostic cannot show invention, useful donor-specific wiring, or
  reproducibility across independent learning histories.

In [portable.json](portable.json) each values pair gives exact hits and
total absolute error. Difference arrays give net hits, groups won, tied
and lost. The named left hand side is intact or no fragment. Positive
no-fragment margins measure harm from a negative donor. The raw archive
preserves all paid rows, prefix commitments, chosen terms, canonical
body digests and sizes, heads, grading inputs by generator and digest,
target and prediction vectors, selection traces and CPU charges.

## Work and checks

The 48 recipients cost 1,536 reports, 6,144 masks and 73,728 settings.
There were 1,013,760 candidate refits, 1,728 deployed head fits, 10,654
payload bytes across all arm invocations and 85,600,152 canonical
graph bytes counting each freeze. Bodies regenerate exactly from the
term lists with `lab.indicator.assemble(terms).dump()`. The single-thread
study measured 2.13 CPU seconds for source checks and 90.52 for trials,
including grading. Compression and verification are separate. Earlier
work used 640,000 practice reports and 30.64 fit CPU seconds for live.
Both donor editors shared 768 early reports from runs with 1,536 total.
Each scored 2,545,920 alternatives including masked positions. Early
donor editing used 10.84 CPU seconds for live and 10.54 for Gaussian.
These are reused records and timings.

Run from the evidence directory with the numerical libraries limited
to one thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest aggregate.test_portable
python -m aggregate.portable_check
python -m aggregate.portable /tmp/fresh-transfer-run
```

The final command regenerates the study in an unused destination,
with new timing values. The check reads the archived donor measurements,
whose selected inputs and charges matched the execution cache. It
recomputes all 144 distinct recipient searches with direct switch
arithmetic and a constrained linear system using an explicit multiplier.
It also checks packed execution for 223 distinct programs counted
within recipients, all 1,728 heads and 442,368 held predictions. The
checker shares the graph compiler, batch executor, donor loader and
summary code with the study. It is a cross-check by the diagnostic
author. A separate reviewer would still be needed for independent
attestation.
