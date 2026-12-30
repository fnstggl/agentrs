# Exact fits still leave unresolved alternatives. Hold G2.

Second and final diagnostic on this strip source. Freeze
092e61172c0598d962c45b88e90aedf80bd156fb. Keep the original
[active failure](hold.md) and its invalid replay. No new examples
or retuning of acquisition. The new solver is conventional simulated
annealing with legal segment proposals, run on recorded observations.

## Uniform 48-site scans

| Strategy on the recorded data | Dose /4096 | Recovery /4096 |
|---|---:|---:|
| Replay from eight | 605 | 60 |
| Original live lock at 16 | 757 | 1111 |
| Staged inversion through 16 | 1430 | 1446 |
| Restart from 16 | 1575 | 1476 |
| Fresh inversion with 32 | 4096 | 3656 |

The last three rows use the same number of proposal attempts, 524288
per case. Their scored evidence lengths vary. The 32 solver pays more
forecasts and all rebuilding arms inherit the buyer's questions. No
all-in efficiency conclusion. Protected controls stay exact by construction.
The new fixed-budget replay saw identical prefixes and produced identical
terminal paths, selected graphs and work across dose and recovery for
all eight pairs. This comparison does not validate the earlier replay.

## What can be inferred?

Both 16 searches and the 32 search found at least one exact match on
every changed tape. Yet [witness.json](witness.json) gives two distinct
legal materials in 15/16 changed tapes at 16. At 32 it still gives
two in 6/16. For each pair the source returns exactly the recorded total
on every purchased word. Query the recorded site once then blank 31
times. The two materials predict 0 and 1 in the listed order or its
reverse. No result from the true material on this additional question
was used. Counts of distinct maps are lower bounds. Uniqueness is never
inferred from a single solution.

The original acquisition step used disagreement among locally optimized
fields which typically failed even on the observed tape. Inversion finds
exactly compatible alternatives. Their existence proves nonidentification
on these particular requests, not a lower bound for any 16-request policy,
and does not imply all maps are equally likely. The fresh 32 solver
reaches 7752/8192 exact uniform readings with the same timing law. The
16 lock's polarity-only refit cannot alter spatial assignments. Reject
a claim of superior representation invention or continued learning.
Retire this proxy. Keep the counterexample requirement for a new source.
Do not replace the frozen control, reopen a gate, or claim human efficiency.

## Audit

The archive terminal00.txt through terminal04.txt records every final path,
cost and deployed program. verify_inverse.py separately reconstructs all
16384 terminal errors and 256 graph grades. witness.py calls the public host
on each proposed pair, never with a learner-visible true field. Same-author
verification only. Run in this folder, with Python 3.12.16, NumPy 2.3.5 and
g++ supporting popcnt.

    g++ -O3 -std=c++17 -mpopcnt inverse.cpp -o inv2
    python -B localize.py 83101 83109
    python -B verify_inverse.py | cmp terminal.txt -
    python -B witness.py | cmp witness.json -

The two verification commands use the archived records. Wall times in
a fresh execution may differ. terminal.txt reports both streams, rejected
and unchanged trials (possibly overlapping), uniform error sums and
forecasts. The earlier pilot diagnostics and failures are retained.
