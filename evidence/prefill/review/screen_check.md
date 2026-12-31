# Independent check of the prefill screen

From the evidence root, run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest -v prefill.review.test_screen_check
python -B -m prefill.review.screen_check - prefill/report.json
```

Use the path to an extracted data directory in place of `-` to check that
copy. Both sources gave [the same receipt](screen_check.json). The reader checks
the compressed archive digests when reading the archive directly. It verifies
all nine source manifests. Every non-timing section of the report matched,
including 320 concrete disagreements on equal paid evidence.

## Acquisitions

Each of the three buyers covers 80 paths. Every path uses 32 resets,
32 replies and 30 defaults. Each default has one preceding line break.
A rating setting counts a leading value, a line break or an explicit
argument. Buttons count key choices including defaults.

| Buyer | Packed tokens | Ratings | Buttons | Explicit entries |
|---|---:|---:|---:|---:|
| Fixed | 14,640 | 12,240 | 9,680 | 7,280 |
| Cluster | 14,540 | 12,140 | 9,580 | 7,180 |
| Information | 14,640 | 12,240 | 9,680 | 7,280 |

The reader uses the [field simulator](visibility_check.md) to reproduce the
source and replies. It checks every prefix event against the previous
questions and replies. It constructs the fixed schedule and infers the
cluster state from chronological replies. For each cluster proposal a
dynamic program counts writer completions by the number of anonymous
slots already occupied. Extending a completion either uses an existing
slot or occupies a new one. Only completions using every slot count.
Enumerating possible response masks at each selected group identifies
which links to fix or exclude, including censored observations at six.

For information acquisition the compatible samples are inputs. The reader
checks the scenario and sign, admissibility of each assignment, agreement
on the paid prefix, per-law mass and integer multiplicities implied by
normalized weights. At 16 it checks the returned sample against the separate
prior fit. It reconstructs all 20,794,368 model-by-probe forecasts and
645,120 candidate score positions. It groups models by their actual
joint responses on probes already chosen in that batch. Summing the
weights within these groups for each possible next reply gives the
joint entropy. All 1,920 choices, entropy values, score hashes and
duplicate-word exclusions match.

Floating-point order matters. The replay uses sample-order accumulation
and the same column-major entropy reduction as the recorded calculation.
There were 537 steps with multiple equal computed maxima and 542 with
multiple scores within 10⁻¹² of the maximum. Selecting the earliest
candidate within that tolerance would change six individual decisions
when evaluated on the recorded histories. This calculation leaves every
choice intact.

## Locked programs and grades

The checker verifies 2,880 locked programs across 480 prefixes. It checks
all 204,544 exposed sample rows across 1,280 acquisition and fitting banks.
This covers legality, compatible replies and the control cases. No sampler
fallback occurred. It checks the local and random winner's actual loss,
isolated evidence tie score, comparison between laws, best round and
the consistency of reported proposal counts. The same prefix is charged
again whenever a separate acquisition or deployment fit uses it.

The checker reconstructs the declared graphs with the shared compiler.
A separate interpreter executes the bytes and checks each intermediate
rating against the independent simulator. Identical model descriptions
within one path share executions. The early graph receives a new sign
fit on the 32-prefix, and the fresh 32-prefix graph is checked separately.
Five early graphs changed sign across the two deployments. The reader
matched both absolute sign losses and all 552,960 signed fresh replies
from 4,320 deployments, plus the mode, correct, extra and missing links.
It reconstructs each reported pair of disagreeing compatible models,
checking the short separating question and its equal-output padded form
for each model.

## Scope

The native importance samples, mode likelihood estimates, optimizer
trajectories and unexposed heuristic proposals are accepted as inputs.
The native decision may use a separate optimization sample and may lie
outside the recorded bank. Checks on these searches cover receipts,
counter identities, selected programs and visible alternatives. They
do not establish optimality, sample completeness or historical process
isolation. The archive checks tie nominated graphs and grades to recorded
prefixes. The stored commitments cannot establish chronological wall time.
CPU and peak memory measurements are excluded.
