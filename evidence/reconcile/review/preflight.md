# Noisy reports preflight replay

Internal development check. I also derived the privileged [likelihood limits](../limits.md).
From the evidence directory with regenerated base and score files, use a fresh build of
[the assignment solver](../assign.md) and point RECONCILE_ASSIGN_LIB at it.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m reconcile.review.preflight reconcile/.cache | cmp - reconcile/review/preflight.json
python -B -m reconcile.review.population reconcile/.cache | cmp - reconcile/review/population.json
python -B -m unittest reconcile.review.test_preflight
```

The [reader](preflight.py) draws the primitive random events once per group and projects
them to all five mechanisms. It checks all code manifests, pools, fixtures, 7,680 paid
indices and labels, all 720 ranking blocks, 480 inference locks and 4,320 scored
deployments. It rebuilds the sufficient statistics from public inputs and each
chronological prefix. It checks assignment mode, partition, every marginal digest and
axis sum, marginal projection, model choice, all 5,760 mixture starts including each
fractional assignment, observed objective, stopping rule and selected proposal.
Every start repeated an assignment within six updates. This does not establish a global
mixture optimum. The [receipt](preflight.json) gives counts by one or two permutations.
Edge visit bounds count full DP sweeps including both mass passes for marginals.
They exclude setup, traceback, matrix construction and other work. The reader memoizes
identical assignments. It only checks timing fields for consistency of shape and range.

For an independent information calculation, let u be the marginal probability that
the proposed binding matches a reported value of frequency n/16, c = 24/n and
z = 1+cu. The relative factors for matching versus other bindings are 1+c versus 1.
Thus the local KL is u(1+c) log(1+c)/z − log z. Rounding in this equivalent expression
altered 22 full queue orderings, including four consumed blind control orders. No
purchased sets changed at either budget. A second calculation retaining the original
binary64 order matched the stored probabilities, scores and stable ranks exactly.
The heuristic discards binding dependencies between outputs. Its forecasts are for
the natural link indicator. The fixtures encode orientation directly through their
certified statuses. This differs from fitting an orientation by accuracy of matcher
predictions on fixture inputs, which can tie. Reversal preserved all purchases and locks.

A fresh build of the same native additive DP supplies assignments and marginals.
Canonical graph generation and D01 execution also use shared software. For each distinct
graph within a case the reader reloads the bytes, evaluates independently packed words,
cross-checks one row by scalar execution, and compares every output to integer likelihood
products. The linked and unrelated factors after clearing denominators are 2n+48I and
5n respectively for a proposed value match I. Products fit signed 64 bits. Conditional
regret on a disagreement is the absolute difference of products divided by their sum.
All 2,211,840 coded decisions, metadata, hit counts, expected counts and regrets agree.
The 16 locks scored at 32 are included in these checks and omitted from the redundant
summary rows. Tamper tests cover a recomputed precommit with an altered forecast, an
EM objective, a frozen grade, orientation and graph identity. Replaying every prefix
checks causal sufficiency of the stored data. Local digests provide no independent
timestamp or proof against unrecorded accesses.

## Exact conditional ceiling on these fitted programs

The [second reader](population.py) compares all 480 EM locks to the corresponding
prior-penalized joint locks. Each pair is identical and has the correct law. Just 16
EM locks have a wiring error. In each, the union of affected channel indices has size
k ≤ 3. Both permutations map this set back onto itself in true coordinates. The
unaffected channels are independent of the affected ones. Enumerate 16^k equiprobable
source pairs jointly to preserve every dependency within the set. Conditional on these
values the reports are independent. For a candidate prediction b the chance of a hit
is (n_b+24I)/40 under linkage, where I tests agreement with the true instrument value,
and n_b/16 under nonlinkage. Convolve the resulting weighted score counts and average
with the two equal class weights. This integrates over all fresh reports. The
[receipt](population.json) gives rational means over 16 groups and affected permutations.

| Law | Active and blind 16 | Active and blind 32 | Uniform 16 | Uniform 32 | Privileged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct, both controls | .926132 | .926132 | .926132 | .926132 | .926132 |
| Range | .916555 | .916555 | .916555 | .920401 | .920401 |
| Peak | .902634 | .905186 | .896727 | .902634 | .907737 |

Both blind and active have the same EM population mean on these groups at each budget
despite different realized hits. Even perfect assignment recovery on top of active EM
can improve expected accuracy by at most 0.385 percentage points on range and 0.511
then 0.255 points on peak here. The bounds condition on the actual development draws
and generator. Other training draws, laws or sensing costs may yield different gaps.
The analysis gives no credit for learning and no independent gate approval.
