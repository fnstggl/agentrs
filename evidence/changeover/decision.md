# Conventional search reached the pilot ceiling

D09 holds. Retire this source for superiority before learning.
[Tree](active.md) found the three setting updates on all eight
paired groups at 16, with fresh rates, using only charged observations.
Its adaptive purchases and ordered partial fits are supplied
algorithms. No learned invention, confirmation, reuse claim or
outside approval. A perfect conventional result leaves zero empirical
room for strict improvement here. The broader noisy problem is open.

## What changed the outcome?

Hits out of 1,024 per law. Entries give 16, the same bytes with
new rates at 32, then a new structure and rates from all 32.

| Purchases | Selection | Immediate | Confirm |
| --- | --- | --- | --- |
| Balanced | Protected joint | 342 / 350 / 829 | 554 / 555 / 861 |
| Variance | Protected joint | 454 / 358 / 1024 | 700 / 689 / 957 |
| Active | Protected joint | 252 / 213 / 862 | 659 / 674 / 1024 |
| Active | Tree | 1024 / 1024 / 1024 | 1024 / 1024 / 1024 |
| Alternating pairs | Protected joint | 303 / 211 / 838 | 435 / 374 / 975 |
| Alternating pairs | Tree | 254 / 174 / 263 | 392 / 409 / 470 |
| Alternating pairs | Pair solver | 292 / 200 / 1024 | 553 / 540 / 1024 |

On identical active histories, Tree beats joint at 16 by 75.39
and 35.64 percentage points. Yet on [pair](hub.md) histories
both lose to the pair solver at 32. The latter recovered zero
true triples at 16 and all sixteen at 32. Its first 13 questions
calibrate rates and on-sets before targeting off and silent
demands. The active method keeps the job alphabet small while
disambiguating **both** kinds of decisions. Using the right graph
with measured rates clears all changed goals for the first three
buyers. At 16 even this diagnostic misses 18 Immediate goals on
the pair buyer. Refit cannot repair the lost settings in the
frozen pair solve.

All laws, group scores, harms, count of cap failures, first
crossings of 116 and comparison to active Tree are in
[result.json](result.json). Both original controls reach full
score in all protected models. Active Tree also clears Rebind.
The [starting counts](review/affine_limit.md) cannot reach 116
under either change even with optimal affine rates on goal data.
Each paired difference in fractions has a simultaneous radius of
1.8072 rounded up, clipped to the possible difference range,
over 11,780 contrasts and only eight independent groups. No
positive population or safety conclusion. Use the exact values
in the JSON. No grade exceeds the resource limits.

## Limits to inference

In [case 102304](review/trace_limit.md) three other Confirm
recipes have the same paid count columns at 16. The chosen
answer is right here. A new question with jobs 6622 repeated
three times separates two groups by at least 7.5. Purchase 17
differentiates the observed truth from all three alternatives.
Three Rebind exports also have the wrong partition despite full
credit. Separately, all legal noiseless inputs identify the
switches, even at tied rates. [Finite certificates](challenge.md)
show why a fixed list of 32 probes cannot guarantee that result.
That obstruction does not cover an adaptive buyer.

[Independent grading](review/check_deployment.md) covers
2,640 deployments. Running its additional reader on the pair
buyer checked [1,080 more](review/check_hub.json) with its own
integer interpreter and rational calibration. The latter was
run by the implementing side and excludes the acquisition-specific
bank check. The [baseline reader](review/check_search.md)
covers every random candidate and the retained search losses on
the first three buyers. Internal replay also matched all active
purchases and all four original fits exactly, including charges
in work units. It never bought new answers. Neither readback
certifies all discarded search paths independently. One invocation
of the summary preceded the final grade archive and failed closed.
Rerunning it read the completed archive. No reacquisition.

## Cost and retention

Each buyer paid 1,280 readings and resets. Balanced and variance
each submitted 9,680 jobs, active 8,875 and pairs 7,240. Active
cost 52.149 CPU seconds to buy and 23.691 for 80 Tree fits.
The same fits on pairs cost 307.035 seconds, at most 8.081
per call. Pair acquisition cost 4.049 and pair fits 16.550.
See the effort section for every stage. These bills exclude
development, some verification, interpreter startup, and builds.
No total-efficiency comparison.

[Matched service](service.md) on active histories gave exactly
the same 80 decisions and rate fits. Reusing ordinary Gaussian
and beam state took 18.457 CPU seconds against 24.556 fresh,
24.84% aggregate savings, 21.91% averaging group ratios. Four
of eight groups saved less than 20%. One final call per case
took 12.057 seconds. Shared index setup took .009 seconds and
copying first decisions involved 20,862,880 logical bytes.
The benefit uses an ordinary cache. Learned retention is
**NOT_TESTED**. This result motivates an [ordered assignment
study](../allot/plan.md) with dense joint evidence.

## Reproduction

From evidence, use the single-thread Python environment and a
clean, unpublished scratch copy for regenerating timed files.
Published bills are immutable. Exact numerical replay uses the
same compiler and CPU architecture.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/changeover
export CHANGEOVER_ACTIVE_LIB="$PWD/work/.cache/changeover/active.so"
g++ -O3 -std=c++17 -shared -fPIC changeover/active.cpp -o "$CHANGEOVER_ACTIVE_LIB"
g++ -O3 -std=c++17 -march=native -shared -fPIC changeover/solve.cpp -o work/.cache/changeover/solve.so
g++ -O3 -std=c++17 -shared -fPIC changeover/service.cpp -o work/.cache/changeover/service.so
python -m unittest changeover.test_solve changeover.test_hub changeover.test_active
python -m changeover.review.check_deployment
python -m changeover.review.check_deployment changeover hub-hub search-hub tree-hub
python -m changeover.result
```

For a new build in a fresh run directory, the pipeline uses
`collect BUYER`, `check BUYER`, `fit SOLVER BUYER`, then
`judge SOLVER BUYER` as modules under changeover. Use search on
all four, tree on active and hub, hub on hub. Use replay on the
first three search fits, tree active and purchase active.
Service loads the separately compiled service library through
the same environment variable. Tree assumes at most two new
indices per step in order, so its native method cannot be called
on the two fixed early blocks. This limits cross-buyer attribution.
