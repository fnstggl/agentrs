# Independent internal audit of the original integer pilot competitor

From evidence/ with Python 3.12, NumPy 2.5.4, one BLAS thread and
pipefail, run `python -m rheology.review.integer | cmp - rheology/review/integer.json`
and `python -m rheology.review.test_integer`. About four to five CPU
seconds plus two for the tests. The review uses the separate pilot
reader and binary.py, with no original inverse, host or VM imports.
The fixtures cover denominator ties, occupancy, explicit truncation,
and ten planted corruptions. All passed.

I checked the original inverse solver on the same 48 archived pilot
investigations. Every deployed graph hash, fresh head, prediction, step
count, score and absolute error matched, including the frozen 16 graph
on 32 observations. The three score positions in integer.json are frozen
at 16, frozen refit at 32 and fresh reconstruction at 32. Each buyer and
class has 512 pilot goals, repeated across buyers.

| Buyer | Snap 16 | Snap refit | Snap fresh | Slide 16 | Slide refit | Slide fresh |
|---|---:|---:|---:|---:|---:|---:|
| Blind | 248 | 245 | 370 | 340 | 347 | 409 |
| Adaptive | 249 | 178 | 450 | 486 | 486 | 512 |
| Analytic probe | 236 | 129 | 339 | 507 | 506 | 512 |

## Search completeness

I built a second traversal during the audit. The original solver groups
observationally identical columns, uses static differences and explores
occupancies near an average gain first. The audit traversal partitions
on a single column group, including zero mass. It recomputes nesting
on the residual supports, visits scales in ascending order and uses a
single 9,000-node limit. For disjoint row supports, the sum of the
ceilings of each required mass divided by eight cannot exceed remaining
atom slots. Dynamic programming counts labeled gain assignments giving
the required mass within each group. Multiplication over groups keeps
only total occupancy eight.

The 13 completed switch searches agreed exactly on profile counts,
physical multiplicities and selected representatives. For the three
capped searches with exported profiles, I checked that each exported
group mass can arise from a physically valid eight-component fit and
that the chosen member matches the prescribed representative. The
archive lacks an ordered branch log. The original truncated posterior,
branch count and its ranking cannot be independently attested in full.
Counter charges use the recorded original branch count with cap checks.
Grouped predictors may merge physically distinct terms.

The alternative traversal found valid switch profiles where the original
search returned no profile. At 32 it exhausted all three such cases.

| Group and buyer | Profiles | Physical mixtures | Nodes visited |
|---|---:|---:|---:|
| 0 analytic probe | 1 | 4,032 | 253 |
| 3 adaptive | 1 | 108 | 2,175 |
| 3 analytic probe | 1 | 21 | 2,800 |

At 16 both traversals hit limits on eight snap cases. Which profiles
appeared depended on order. The arrays keyed by original row number and
cap in integer.json give original profiles, reported physical count,
capped flag, alternate profiles, alternate complete physical count
(null if capped), and alternate visits. A capped zero has no force
as an infeasibility claim. Even one exact profile can have many distinct
realizations.

All 24 slide fits had zero exact beam hits, despite the existence of a
true eight-component generating law. I reproduced the 24-wide extension
counts and terminal checks, all regularized and switched fallback fits
and the static choices. The denominator test is necessary. A width
limit can still discard the true branch. Slide performance here comes
from regularized approximation.

## Cost and limits

I recomputed the declared word bill from the solver mode, search
statistics and independent offer charges. Acquisition plus both fits
peaked at 7,644,171 units, below ten million. The 48 totals sum to
121,653,680. The alternate traversal would be a separate competitor
using the same pricing, counting each visited node before pruning.
These counters exclude many arithmetic operations, VM execution,
review work and process overhead. No peak-memory or timing attestation.

I authored the second traversal. This audit covers the original
competitor only. It does not supply independent sign-off on the second
solver or any later study. The pilot buyers share instruments and goals.
No gate approval.
