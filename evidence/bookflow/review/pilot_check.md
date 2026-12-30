# Internal check of the public inverse

The reviewer wrote the SQLite oracle. Agreement with the oracle is a
consistency check, with no independent attestation of that component.
This audit independently reconstructs the inverse, buyer, inputs,
selection, fitted readout and endpoints. It uses the original compiler
to recover committed D01 bytes. A separate array interpreter executes
the resulting JSON with one lane per tape and delayed stores. The
reader checks every emitted bit against a literal backwards search of
the event prefix, including the zero outputs before token 16.

From `evidence/`, run the following with Python and NumPy. A local
single-thread check took 51 CPU seconds and tests took another three.

```sh
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bookflow.review.pilot_check | cmp - bookflow/review/pilot_check.json
python -m bookflow.review.test_pilot_check
```

## Reconstruction

The reader regenerates the address and flag roles, eight commissioning
tapes, every offer, spread and passive schedule, separate design tapes
and held tapes. The first all-zero and all-one flag rows force a mixed
target. Therefore a consistent two-output head must be bijective. The
first response fixes its polarity. Invert uses the keep program with
the opposite fitted head.

During commissioning the key fields are equal within each row. Every
link writes an identity entry. Neither the address columns nor the
link-enabling flag can be learned from these tapes alone. This proves
the initial ambiguity for the swapped twins and validates screening
one representative per flag assignment. The 1,058 initial representatives
stand for 5,997,608 programs. Reopening all key assignments leaves
8,400 status or 26,880 balance programs on each structural case.

The independent forecast factors candidate programs into address
bindings and ledger bindings. It uses cumulative latest-write times and
differences of prefix sums at the reset boundaries. A second scalar
implementation scans earlier rows backwards. In the feedback vote it
counts ordered disagreeing pairs by packing each full response, grouping
equal sequences and subtracting squared group sizes. It rebuilds every
selected forecast, prefix, question and commitment, then checks the paid
responses. It replays full-prefix elimination without using acquisition
state beyond the commissioning partition. The true-law membership test
occurs after selection. Medoid ranking uses all 32 public design tapes.
Ties go to the first survivor. The flag library, initial graph and
privileged reference get the same paid fit. Results with a 32 suffix
are fresh rebuilds. Unsuffixed choices at 32 retain the earlier program.

## What the records establish

All 56 cases, 1,344 acquisition commitments and 2,184 deployment grades
reproduce. The compact result reports terminal hits, whole histories
correct and correct individual rows, in that order. Structural class
totals are out of 2,048, 2,048 and 49,152 respectively. Each control
has half as many opportunities. All reference histories are correct.
The starting graph misses the changed mechanisms. For example, after
feedback at 16 it achieves 1,042 terminal hits on status and 1,573 on
balance. The full flag library solves the wire control.

Feedback leaves a single supported program on every status case by
tape 11 and every balance case by tape 12. The fixed buyer also reaches
singleton support on both by 16. Both have perfect held scores. This
leaves zero observed margin for a learner to improve over the fixed
public solver on the primary endpoint.

The only passive failures at 16 are the two group 4 balance twins.

| Side | Survivors | Vote scores in order | True index | Terminal hits | Whole histories |
|---|---:|---|---:|---:|---:|
| 0 | 5 | 137, 133, 125, 134, 135 | 2 | 109 | 27 |
| 1 | 2 | 61, 61 | 1 | 112 | 26 |

All alternatives reproduce every paid response. The first program
wins on each side. On side 0 the true program loses the vote outright.
Side 1 is a tie. Already in the first menu, options 1 and 3 respectively
would distinguish the selected law from the true law, using zero-based
indices. Later passive tapes 0 and 2 respectively separate them. Frozen
head refits leave 2,013 of 2,048 terminal goals correct on balance.
Fresh rebuilds at 32 recover the supplied assignment and all goals.
The result file includes the competing assignments and replies.

This check covers the finite supplied class and measured tapes.
It cannot certify unseen tasks, authenticate process isolation, verify
the original timing or establish exact behavior outside these inputs.
Five test groups exercise forecast factorization, polarity and head
ties, both ambiguity witnesses and deliberate record corruption.
