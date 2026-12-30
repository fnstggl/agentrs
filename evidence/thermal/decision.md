# Aggregate heat • the ceiling and the missed interactions

**D09 remains held. Retire the eight-zone pilot for superiority.**
The [tempered solver](statistical.md) recovered the assigned program
in all 384 fits. It got every tested command sequence exactly right
under every buyer, physical change, instrument and budget. The
[separate clean solver](thermal_inverse.md) recovered the same graphs
in all 192 clean fits. This leaves zero observed improvement available
on either meter. No learned invention, faster service, unique inverse,
external approval or population result is established.

[Plan](plan.md) · [Frozen comparison](pilot.md) · [Grouped tables](report.json)
· [Independent replay](review/thermal_review.md) · [Excess work](limits.json)

Each row gives exact terminal weighted temperatures out of 1,024 on
the feedback buyer, eight paired units per row. The second fit of
the frozen graph had identical outcomes. These results include
no-change decisions. Both controls are perfect under every method.

| Plant | Old | Single change | Greedy 16 | Joint 16 | Greedy rebuilt 32 | Joint rebuilt 32 | Tempered at either cap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Immediate, clean |40|46|70|70|67|55|1024|
| Delayed, clean |42|44|58|47|63|56|1024|
| Immediate, noisy |40|52|59|53|71|75|1024|
| Delayed, noisy |42|38|46|51|62|60|1024|

Across the 96 changed-case paths including passive and fixed buyers,
the joint proposal ranked by purchased loss achieves 654 of 12,288
at 16 versus 692 greedy. At 32 a fresh fit gets 751 and 780.
Multiple buyers of one plant are dependent. Do not treat 96 paths or
thousands of goals as independent draws. For 468 simultaneous paired
screens the bounds even on a constant zero gap span ±73.19 points.

## What would change the decision inside local search?

There are 448 two-zone proposals per path. A rescue means that a
joint substitution reduces error while neither substitution alone
reduces it. On the first 16 purchases, 275 of 43,008 changed-case
proposals qualify. On the 16 later measurements, scored separately
using squared error, 545 qualify on 79 of 96 paths. Only **10**
belong to both sets. The selected pair improves later prediction on
34 paths, hurts on 24 and makes no change on 38. Quantized dynamics
can reward two edits that cancel a transient error on the current
measurements. This finding motivates [learning a completion score](practice.md)
from separate future feedback. It cannot close the structural gate on
a source solved by a conventional method.

## Check censored solves

The only partial clean search was delayed group 7 after the first 16
fixed purchases. It retained a valid program. A separate run with
higher limits completed 249,051,991 refinements and proved the same
unique changed graph. Two tempered fits reached the cycle limit but
returned compatible programs. In group 7 at 16 fixed purchases the
noisy immediate and delayed fits found 86 and 127 distinct compatible
programs and kept only 32 each. Repeat fits checked the likelihood
of each retained candidate. In both sets the selected graph uniquely
minimized the cost within the retained set. Eight immediate and one
delayed candidate among the 32 also fit the later evidence within the
noise support. There may be others. No completeness claim for tempering.

The pilot used 6,144 resets, 49,152 eight-channel commands and 55,296
scalar readings including rest. Total CPU was 586.25 seconds including
314.74 s tempering and 196.01 s grading. Compilation on first use is
included where invoked. Peak child RSS was 116,468 KiB. The judge
refit 3,360 deployments in fresh processes at each cap. Tempering
simulated 167,599,769,472 frames, versus 222,073,856 for local search
outside acquisition and late diagnostics. These procedures consume
different work. The strongest results are a ceiling diagnostic.
The additional limits check used 6.04 CPU seconds.

From evidence with Python 3.12.14, NumPy 2.5.4, g++ and C++17 use

```sh
set -e -o pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c thermal/pilot.sha256
python -m thermal.report | cmp - thermal/report.json
python -m thermal.limits | cmp - thermal/limits.json
python -m unittest thermal.test_sim thermal.test_statistical thermal.test_thermal_inverse thermal.review.test_thermal_review
python -m thermal.thermal_fixtures | cmp - thermal/thermal_fixtures.json
python -m thermal.stat_fixtures | cmp - thermal/stat_fixtures.json
python -m thermal.review.thermal_review | cmp - thermal/review/thermal_review.json
```

To regenerate in a separate copy without the original archives and
local case checkpoints, use `python -m thermal.experiment 0 1 2 3 4 5 6 7`
then `python -m thermal.experiment archive`. Timing and memory vary
and native compiler options can change stochastic optimizer paths.
The independent reader recalculated all predictions, program hashes,
purchase decisions, local search outcomes and joint opportunities.
It did not rerun either expensive optimizer.
