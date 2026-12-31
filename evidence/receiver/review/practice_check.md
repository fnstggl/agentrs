# Independent paired practice replay

Use the evidence directory and the original single-thread CPU PyTorch build.
The input is the complete `practice` directory and six `paired-*` directories
from the training run. Each training directory needs its source lock,
steps, four weight snapshots and final resumable state. Regenerating the
same data and training locally supplies these inputs. Timing fields may
differ across runs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_practice_check
python -B -m receiver.review.practice_check receiver/.cache
```

The reader uses no application imports. It regenerates each of 10,000
pairs from both seed streams. It reconstructs the two signed guard
matchings, port order and shared orientation, and realizes each of the
30 questions after commissioning as two or four immutable deliveries.
Accepted first proposals leave a value one unless the intervening child
is itself accepted. Denied first proposals require eligibility and later
approval, with new eligibility required only for Recheck. These cases
give every signed reply. The check compares every complete episode,
pre-forecast commitment, block digest, source stamp and index.

The [receipt](practice_check.json) counts equal and changing pairs. A
two-bit `presence` key records at least one difference on the 14 context
questions and the 16 future questions respectively. All purchases count
once across training variants. The histories are reused offline.

For training the reader builds its own 256-feature-context truth table
by realizing metadata and reversing the two roles. It reconstructs the
112 legal clauses and all 8,448 direct and retry designs. It initializes
six affine maps with the declared seed, applies the tied message updates
and trains on signed-corrected replies. The paired target compares the
eight future forks. Shuffled rotates the target by ten whole pairs within
each block. Blind retains the purchased questions with constant feedback.
Answer omits the difference loss while retaining the shared projections.
Single uses one message round. The solver's soft projection treats clause
draws as independent with replacement. It is a forecast surrogate for a
disjoint two-clause device.

The update replay checks every recorded input, output and target hash,
unclipped norm, loss and updated parameter hash. It computes Adam moments,
global clipping and bias corrections directly. It compares all snapshots
and final optimizer tensors. For parity the reader serializes and reloads
its own parameters and moments after 100 pairs. The gradient field in the
receipt commits to independently computed raw gradients in step order.
Only norms and update effects can be compared against the original record.
The test suite also compares a double precision directional derivative
against centered finite differences for each policy, verifies an exact
one-clause limit over every question and challenges information flow
between targets, sides and blind inputs.

Replay shares CPU tensor kernels, autograd, binary cross entropy and
linear initialization with the original library. It cannot authenticate
the order or physical isolation of historical execution, the historical
interruption itself, or memory and timing telemetry. This checks the
smaller practice tasks and their training only. It gives no deployment,
causal benefit or approval claim.
