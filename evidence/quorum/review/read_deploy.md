# Conventional program and grading checks

Internal D09 review. Use independent arithmetic for mask generation,
private reference, canonical graph emission, trajectories, display and
scoring. Common D01 software supplies byte parsing and the scalar and
batch interpreters. No released or reserved installation records beyond
the designated development buyers are used.

Check the four fixed designs from their seeds, including reply forecasts
and rejection of complements, every observation, seal, move and bit fee,
goals and oracle. Check eligibility from the measured buyer charge and
from fit plus the corresponding head charge. Recorded timing, memory
and audit replay bills are inputs. They cannot establish chronology or
isolation. Compare the graph canonicalized from the archived structure
to the exact bytes, operation charge and stored cells. The interpreter
has no terminal-length input, so the prefix of a longer execution gives
exactly the required two- or three-pulse output. Check both load ticks
and all pulse outputs, with register checks on selected scalar traces.
The first cell is zero through loading and one thereafter. The Lag state
has its old and current boards equal after loading. The scalar checks
also test the order of these two boards after updates.

Recompute both possible paid losses by Hamming distance, ties favoring
no flip. The two openers uniquely identify the actual display. An
inaccurate body can still cause Hamming refitting to select the other
orientation. Over the first five schedules the 2,600 base records and
4,000 grades include 94 wrong orientations, all on literal bodies,
four exact ties and 23 frozen refit changes. There were no ineligible
grades, impaired controls or erroneous control exits. Recompute the
256 little-endian forecasts, exact boards and site accuracy by length.
Aggregates give correct bits, exact boards, fully correct cases, exact
canonical wiring including law, matching law, correct display, and exact
paid fits per law and endpoint. Each entry spans the same eight groups.
The identity duplicate uses its own measured bill.

For all records check the costs of the selected hypotheses, recorded
minimum and law/index metadata. The selected sweep arm minimizes over
the pooled visits while the literal also participates in minimum. The
literal never matched or beat the best visit on the changed base cases
in these five schedules. Pooled edit counts in read_base are per stream,
excluding the separately charged identity replay.

## Candidate replay

The extra read_search check uses paired group indices 0 and 7, chosen
before candidate replay, over all laws and both budgets. The C++ reader
reconstructs stochastic row replacements by evaluating other sites with
the changed intermediate bit forced off and on. These conditional output
errors determine the loss for any new candidate. It uses the specified
random order and draws, with the local standard library shuffle. It
compares the resulting best visit per restart, update index, losses and
digests. It separately rebuilds the fixed library and random proposal
banks from row indices, their full paid losses, synthetic predictions and
tie-broken forecast agreement. The path hash in the producer contains
best visits. Transient states cannot be compared to a stored full trace.
The replay does not imply global optimality or posterior sampling.

Every Active logged event is checked for candidate mask membership,
options digest, selected score, work, threshold vote and prior order.
For the two selected groups the independent reader regenerates all 300
post-opening searches, logits and actual choices. There were 26 logged
bit probabilities in 23 events above 1 by one or two binary64 ulps.
These values are retained. Accept up to 1e−15 numerical deviation at
the unit interval boundary. The replayed choices and probability vectors
match exactly on the checked subset.

Run from the evidence root with the project dependencies

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
export QUORUM_ROW_CHECK=$d/librowcheck.so
c++ -std=c++17 -O3 -fPIC -shared quorum/review/row_check.cpp -o "$QUORUM_ROW_CHECK"
python -B -m quorum.review.read_deploy base | cmp - quorum/review/read_base.json
python -B -m quorum.review.read_search | cmp - quorum/review/read_search.json
```
