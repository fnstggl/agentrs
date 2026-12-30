# Pair correction replay

Internal development review. The checker uses the proposed law and
the production assignment solver, training primitives and graph
compiler. The review author also supplied the separate particle rival.
The results here cover the learned correction and its controls.
That rival and gate approval are outside the scope of this review.

From the evidence directory, with practice, checkpoints, base and
edits regenerated, use a fresh build of the assignment library and
point RECONCILE_ASSIGN_LIB at it. For example

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export RECONCILE_ASSIGN_LIB=/tmp/reconcile_review_assign.so
c++ -std=c++17 -O3 -fPIC -shared reconcile/assign.cpp -o "$RECONCILE_ASSIGN_LIB"
python -B -m reconcile.review.coupling_training reconcile/.cache | cmp - reconcile/review/coupling_training.json
python -B -m reconcile.review.coupling_deploy reconcile/.cache | cmp - reconcile/review/coupling_deploy.json
python -B -m unittest reconcile.review.test_coupling_check
```

## Training data and gradient

The [training replay](coupling_training.py) checks all 500 block
commitments, the purchase format and all 10,000 choices of practice
law from the second instrument's public marginal alone. It counts
34,560,000 input cells, 480,000 adjudications and 91,775 pivot
assignment attempts. Of the 300,000 future binary labels the
within-sequence roll changed 150,054 positions. The [receipt](coupling_training.json)
preserves the three model histories by digest.

The replay reruns the three 500-step histories from initialization
with the shared batch, model, objective and Adam implementation.
All hashes, losses, gradient norms and saved checkpoints matched.
The parity ledger and all four parity snapshots matched live.
Checkpoints cover 0, 100, 1,000 and 10,000 investigations. Recorded
times are excluded. This compares saved runs and cannot establish
that a particular interruption took place.

Blocks 0, 4, 49, 249 and 499 received separate calculations.
The reader regenerated 100 initial and future pools from the public
random schedule, checked their codes, payments and labels and
replayed the recorded pivot trace through the supplied EM routine.
It compared the [alternate numerical routine](coupling_math.py)
against the training data, unshifted and shifted losses, and
individual parameter gradients before clipping. The independent
routine uses explicit permutations and log likelihoods, dense
endpoint adjacency and manual differentiation in double precision.
The maximum absolute differences were 3.45e−6 on batch fields,
1.91e−6 on losses and 5.36e−7 on gradients, rounded upward. Our tests
also check gradients against central finite differences.

A paid positive contributes the change in its log likelihood ratio
and a paid negative contributes zero. For an unresolved pair the
contribution is the change in log of one plus the likelihood ratio.
The two proposed endpoint changes enter jointly. During practice
the derivative of the integrated log odds with respect to an edit
score is the difference between the logistic functions at the score
plus its local contrast and at the score itself. Multiply this by the
prediction residual. Future labels and inputs enter that loss only.
No hidden assignments or development outcomes were required to
reproduce the training records.

Several qualifications affect interpretation. The loss sums over valid
proposals per investigation, giving 108 terms for nonlinear pivots
and 36 for direct. Different proposals touching both of the same
endpoints enter messages twice. The single scorer omits the message
step, whose parameters receive no gradient. Finally, training always
uses a 16-label prefix and uniform index order, whereas deployment
uses active purchases and includes a fresh 32 fit. In particular the
number of unresolved ordinary records is constant at 32 in training
and falls to 16 in that fresh fit.

## Deployment

The [deployment reader](coupling_deploy.py) checks every one of 80
active cases. It draws the pool and 512 future records independently
from the stated random order. It checks both pivots against the
prior active EM locks and deletes all edits to recover their digests.
Pivot inference itself is covered by the [separate replay](preflight.md).
The reader reproduces all unrounded scores with the original routines.
The double-precision alternative independently recovers the 10,368
move evaluations before replication across arms. Its largest logit
difference was below 7e−6. The resulting choices agree everywhere,
including rounding and rejection of overlapping proposals.

All 1,120 program bodies regenerated with matching digests and resource
counts. A separate delayed-state interpreter on the packed inputs
executed the 292 distinct bodies counted within cases. Its decisions
agreed with direct integer calculations on 573,440 comparisons.
The calculation first averages the two products for a coupled pair
at the prescribed share and only then takes the log and rounds.
No continuous versus integer decision changed on these draws. This
does not bound error for other inputs. The reader checks all 1,680
grades including frozen 32. The [receipt](coupling_deploy.json)
summarizes early and fresh hits, summed conditional regret in decisions
and selected edit count, in that order. The tests also compile four
disjoint changes with different masses, and reject overlap and zero
mass in a submitted edit.

Exactly five locks had an erroneous pivot. Each time a single exact
correction was offered and retained by all seven arms. The recorded
repair values are shares in thirty-seconds, determined before scoring.
The pivot, proposed exchange family and exclusion rule therefore
did not preclude selecting the required correction. Other selected
edits and the amount of weight given to the correction can still
matter. The live method tied the fixed rule on range at 16 and lost
four peak hits. At fresh 32 it lost two range and nine peak hits.
These are small paired development comparisons. They cannot identify
the optimal mixing rule or a population gain across training runs.
