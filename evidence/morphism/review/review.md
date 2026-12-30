# Independent internal screen check

The reviewer did not implement the historical buyer, simulator or new
screen. The primary reader uses only Python and NumPy. It reconstructs
all 512 archived fixed-buyer cases from the 32 historical dialogue logs.
The reviewer also supplied the separate public filter. Its replay is a
development diagnostic and carries no independent sign-off.

Run from `evidence/` in Bash. One local run took approximately 25, 10 and
2 CPU seconds respectively. There are no new evaluation draws.

```sh
set -o pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m morphism.review.reader | cmp - morphism/review/result.json
python -m morphism.review.challenge | cmp - morphism/review/challenge.json
python -m morphism.review.test_reader
```

## Primary reconstruction

Every legal two-redirect draw enters a distinct second source and
changes one exit there. Every split takes two distinct sources to the
same appended state. The first source can legally enter a copy of a
base row with its lamp and one exit changed to a different lamp. The
reader enumerates around each possible destination and permits all four
public commands, covering both cases regardless of permutation. It
filters on inherited lamps including reset. The unchanged geometry
allows a free lamp fit. This covers the stated generator. It does not
describe every machine with arbitrary lamps compatible with the tape.

Every actual changed script, including the copied lamp, survived at both
budgets. One-pass filtering at 32 and extending from 16 gave identical
raw banks and transition counts. Programs sort by padded graph bytes.
The short graphs never address their zero padding. Voting happens once
per graph after removing inherited lamps and fitting observed labels,
using zero for unseen states. The base takes priority when compatible.
All selected graphs, bank hashes, counts, fresh readouts, shortest
counterexamples and exact scores agree. Backward pair counting measures
terminal hits on all nine-command words. Breadth-first pair search also
tests equivalence for arbitrary lengths.

Each grade pair in `result.json` gives hits out of 33,554,432 and exact
machines out of 128. At 32 the unsuffixed graph names remain frozen
from 16 with freshly fitted lamps. The changed cases show two limits.

* At 16 the main voted choice missed exactness on 21 compound and 46
  nested machines. All fit the tape. For nested 862410 and 862504 even
  the correct graph got an unseen state wrong, respectively state 5 and
  state 3. At 32 only 862410 retained that readout failure. Correct
  geometry is a privileged diagnostic, without a universal ceiling claim.
* At 32 the frozen historical graph contradicted paid evidence in 16
  compound and 49 nested cases. The frozen main graph did so in 20 and
  34. Both fresh solvers fit all paid evidence again. In nested 862008
  the seven-state historical graph takes both reset and the first six
  commands of paid word 20, `[3,3,0,3,1,1]`, to state 0. Observations
  require lamps 2 and 3. No state-only refit can succeed. The revised
  graph has eight reachable, pairwise distinguishable states and grades
  exactly. The break tests include this example.

## Public-filter challenge

The additional rival infers every possible ring orientation from
a public Hamiltonian command and its inverse, then checks eligibility
of the edit and six-command effects. Its inputs are the public base and
the screened bank. The rival shortcuts a consistent free base refit.
`challenge.py` shares this filter and separately reconstructs the
historical environment, bank, selection and scoring. All archived
rival choices and scores agree. On fresh 32-reply fits, taking the
first filtered graph in byte order reaches 123 compound and 114 nested
exact machines, compared with 123 and 111 by sampled vote.

There is genuine ambiguity within the admissible edit family.
At 16 replies at least 33 compound and 52 nested tapes admit two
filtered scripts that give every paid reply yet disagree on nine-command
outcomes. At 32 the counts are 11 and 24. The counts use inherited
lamps. Each displayed witness in `challenge.json` also survives a fresh
lamp fit for both alternatives. On nested 862513 at 32, append command
0 to the observed word `[0,0,3,1,0]`. The two scripts require 3 and 2.
They disagree on 51,679 nine-command words. If those two machines alone
were equally likely, any predictor given that tape would score at most
`1 - 51679 / (2 * 262144)` under uniform words. This conditional bound
does not assign probabilities to the historical cohort.

## Limits

Inputs are already public development cases. Exact replay assumes their
recorded historical buyer decisions and generator protocol. It cannot
establish which private inputs a process saw or verify multiplicities
before raw proposals were discarded beyond the logged counts. The
reader checks graph behavior directly, without reproducing D01 binary
serialization or measuring the original CPU, memory or timing. Five
keep cases at 16 exceed ten million reported filter plus ranking steps,
peaking at 16,361,466. Those counts omit proposal generation, separate
cold checks and deployment, among other work. The filter also incurs
shape and eligibility work beyond its partial counters. These data
cannot establish equal compute, generalization or a promotion result.
