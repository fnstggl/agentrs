# D09 • ledger ceiling, retire before training

A supplied public inverse can reach the maximum grade. **Hold G2-v2.**
The protocol here screens feasibility. No training or promotion on
these cases. [Plan](plan.md) · [Acquisition](pilot.md) · [All measurements](report.json)
· [Constructive method](interrogate.md) · [Independent audit](review/pilot_check.md)

Two temporal operations were missing from the starting representation.
The status task looks up the latest report under a changing address.
Balance computes a signed total since the most recent matching reset.
Pairs that swap link and report columns agree on the initial imports
since the key columns agree within each row. A three-row experiment
using a mark and two different reads separates every such pair. With
the declared bit held at zero, one device emits 010 and the other 001.
Any readout that sees just that bit must make an error. The new graph
is capable of the missing distinction. Its vocabulary, control logic
and hypothesis support were manually specified.

## Ceiling before a learning run

Counts are correct terminal decisions out of 2,048 for each mechanism,
from eight groups of two related variants. Fresh readouts on unchanged
programs are separate from using all observations to select a new
program. The control conditions were all correct under the inverse.
On the passive schedule the starting projection got 1,042 status
and 1,573 balance decisions at 16.

| Purchases | Status at 16 | Frozen 32 | Rebuilt 32 | Balance at 16 | Frozen 32 | Rebuilt 32 |
|---|---:|---:|---:|---:|---:|---:|
| Passive |2048|2048|2048|2013|2013|2048|
| Fixed spread |2048|2048|2048|2048|2048|2048|
| Feedback |2048|2048|2048|2048|2048|2048|

The strongest solver leaves zero possible gain on the observed fixed
and feedback panels. Feedback uniquely identified all 16 status rules
by request 11 and all 16 balance rules by request 12. Fixed spread
needed up to 12 and 16. With passive requests the remaining possible
terminal gain at 16 was only 1.71 points for balance, descriptive
95% paired group bootstrap [0, 5.13]. Its simultaneous bounded
interval spans the whole scale. The fresh solver left no headroom on
any of the observed 32-request comparisons. No population ceiling
is inferred from the finite panel alone.

Only the two passive balance twins in group 4 had multiple survivors
at 16. They scored 109 and 112. On the first, the true assignment
was third in enumeration order and lost the public vote 125 to 137.
On the second, a vote tie selected the first of two options. Legal
unused tapes in the very first menu could have distinguished both.
The 17th and 19th tapes respectively provided the first late separation.
Changing the head alone repaired neither. Preserve the medoid and the
simpler first surviving assignment.

A separate constructive policy identifies a lawful rule with at
most six additional requests after the common eight. Its role proof
covers 352,800 status, 5,644,800 balance and nine control functions.
It first separates flag effects, then queries addresses and stored
links. Its test suite checks all flag assignments and all key
assignments separately. The [factorization proof](interrogate.md)
explains why those checks compose. This is a supplied acquisition
procedure with strong prior knowledge. It has no learned parameters.

The [post-selection check](confirm.py) ran that policy against SQLite
on all 56 cases. It obtained the true tuple in two, five or six
requests, charged passive questions for every remaining slot, and
executed each fitted D01 graph on its paid rows. Each export and
head equaled the earlier full reference on the same held tapes, so
their measured reference scores were reused. The public pooled solver
also recovered every rule on those transcript prefixes at 16 and 32
up to polarity. The six-request result alone would not preclude an
advantage by a different interpreter on another buyer's transcript.

## Resources and reproduction

Each policy consumed 1,792 resets, 344,064 input symbols and 21,504 bits
through 32. The exact feedback screen count peaked at 5,660,676
candidate-row transitions, versus 428,808 for the fresh inverse on
its 32 tapes. This counts complete vectorized rows. It excludes the
D01 judge and setup. Total pilot CPU was 433.76 seconds, of which
388.51 were deployment and scoring. Summed case wall time was 436.29
seconds on concurrent workers. The largest graph used 19 cells,
133 nodes and 2,497 bytes. The extra constructive check took 32.75 CPU
seconds including fresh comparison and paid execution. There is no
total cost advantage claim or operational retention test.

From `evidence/` with one numerical thread and Python 3.12.14, SQLite
3.53.1 and NumPy 2.5.4, verify the immutable report and the readings.

```sh
set -e -o pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c bookflow/pilot.sha256
python -m bookflow.report | cmp - bookflow/report.json
python -m bookflow.interrogate | cmp - bookflow/interrogate.json
python -m bookflow.confirm | cmp - bookflow/confirm.json
python -m unittest bookflow.test_host bookflow.test_compile bookflow.test_inverse bookflow.test_interrogate bookflow.review.test_pilot_check
python -m bookflow.review.pilot_check | cmp - bookflow/review/pilot_check.json
```

To regenerate in a separate copy without pilot archives or cached units,
run `python -m bookflow.experiment 0 1 2 3 4 5 6 7`, then
`python -m bookflow.experiment archive`. Per-device cache files permit
resumption. The hash manifest includes original timing and memory,
which vary on a new run. [Host](host.md) and [compiler](compile.md)
were implemented separately. The independent inverse checker also
authored the SQLite host and used the compiler for byte reconstruction.
It recalculated forecasts, replies and grades separately. No external
review, locked confirmation or approval.
