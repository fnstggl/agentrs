# Early monitor decisions and capped costs

From the evidence root with regenerated live, repeat and shift snapshots
in `work/.cache/gauge/prior`, use the project Python and run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest gauge.review.test_curve_read
python -B -m gauge.review.curve_read | cmp - gauge/review/curve_read.json
```

The reader uses the independent state, VM, calibration and deployment
readers, without the production fitting or scoring functions.
It checks the recorded practice identities and block prices at the
six snapshots. Rehearsal uses 100 distinct installations 100 times
each. The shifted control uses the same measured practice histories
as live. Their action counts refer to distinct experiences per
history and are shared between training variants.

Both schedules gave the same 40 goal sets. The replay checked
1,520 early deliveries, including 80 one-order fallback programs
and 1,440 learned constructions. Each delivery matched the expanded
program, head, serialized length, paid and goal outputs and hashes.
The 960 later builds were independently recovered from the prefix
with 1,440 original, frozen and cold evaluations. All 480 curves
matched, including within-instance improvements, primitive-budget
fallback and censor flags. The zero-order constant requires no fit.
At 16 primitive actions there is just one completed order.

## Interpretation

The capped mean is 281.25 actions for every checkpoint and schedule.
For each, five of 40 installations reached .95 on the common one-order
fallback. These two Keep and three Invert cases then missed the target
at every measured later order count. Hence this statistic mainly
captures transient fallback successes. At 320 actions, the Horizon
1,000 checkpoint first reached .951141 on Filter group 478102.
That series has 34 censored cases, the others 35. None of the 16
Filter and Flux installations on either schedule attained .95 under
live, including cold 32 and the refit of the frozen 16 program.
Crossings apply only to the evaluated grid. The 32-order frozen
readout is excluded from the first fresh crossing.

At early deadlines the recorded floating-point equality test counted
66 exact target matches. Independent integer likelihood products
yielded 840. The 774 additional matches belong to Shift on group
478103 at 2 orders on both schedules and 8 on Info. In those six
rows the exact head is (.5, 0) while its computed intercept misses
.5 by roughly 10⁻¹⁶. The recorded score arithmetic reproduced exactly.
This sensitivity affects strict equality counts.

## Resource scope

All reported early fits met their caps. The archive gives work and
total charges, allowing a consistency check of the implicit CPU and
wall load costs across each model's three early budgets and five
installation labels. It omits a standalone load measurement. The
one-order fallback uses only its own work. Later results preserve
the original eligibility calculation with calibration and scoring
fees separate. Even adding each later score fee to construction
would cause no new miss. This is an accounting sensitivity check.
It excludes separately recorded examiner execution. No original
clock or process isolation is authenticated. The readback uses
the committed buyer tapes and does not rerun acquisition.
