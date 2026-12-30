# A bounded exact Boolean comparison

`shuttle_sat.solve(rows, count=16, budget=50000)` receives reset records
of a public 8-bit mask, four buttons and four terminal observations.
It returns a list of compatible mechanisms and a work dictionary. Each
mechanism is `(kind, permutations, special, auxiliary, flip)`, where
`P[x][i]` is the source of the new bit i. The plain mode returns
−1 for both extra parameters. No class, device identifier or assessment
information enters the solver.

## Encoding

There are 31 mutually exclusive modes. One is plain, six specify an
ordered pair of distinct memory controls, and 24 specify a special key
and a load position. Each of the three permutation matrices has exactly
one true entry in every row and column. A single unknown polarity is
shared by every observation.

Store the simultaneous old and new bits at each distinct mask and
button prefix. For a normal step the chosen matrix entry (i,j)
equates old j and new i. Reverse steps use entry (j,i) instead.
Memory direction uses the parity of trigger presses strictly before
this step. Load direction uses the old bit. A plain or nonspecial
press uses the normal matrix. Position zero after each press is the
observed bit XOR polarity. At the last step the other positions can
be eliminated because no later observation depends on them.

Two redundant deductions assist propagation. A permutation preserves
the number of set bits, even when its direction depends on the previous
state. This gives exact cardinalities of the intermediate vectors.
Before the first press, every mode fixes the direction from the public
mask alone. Intersect the sets of possible sources of position zero
with matching observed bits, conditional on mode and polarity.
The all-clear and all-set masks constrain only the polarity. These
deductions follow from the transition law. Any compatible device
admits an assignment of its actual prefix states. Conversely the
permutation constraints and deterministic gate force every represented
bit to be the result of simultaneous replay.

## Enumeration and limits

The solver uses a single incremental MiniSat 2.2 instance from
`python-sat` 1.9.dev28. Every returned mechanism is checked by scalar
replay. One blocking clause excludes the selected mode, polarity and
24 selected arcs jointly. To promote coverage, try excluding all
previously seen modes temporarily. If that fails, remove these temporary
assumptions and continue with only the exact mechanism blocks. Preferred
phases favor unused permutation arcs. Uniqueness requires exhaustion with
one observed mechanism. Model count and budget stops preserve witnesses
and leave the remaining population unknown. Several mechanisms may be
observationally equivalent.

The budget covers accumulated conflicts. MiniSat tests limits between
propagation chains. Each consecutive conflict before that check must
backtrack to a lower decision level or terminate. Allow one level per
variable, one per potential assumption and one extra conflict. Before
each call subtract this conservative guard from the remaining allowance.
A very small budget may stop without invoking the solver. The guard
applies to this backend. The output also records decisions, propagations,
restarts, solve calls, prefixes, initial CNF size and the stop reason.
Time for constructing constraints and replaying witnesses is additional.
Search order and partial banks may depend on the solver version.

The returned order and frequencies are heuristic. If the three device
families have equal prior mass and parameters are uniform within each,
complete enumeration would give relative weight 24, 4 and 1 to a plain,
memory and load mechanism respectively. Those factors alone cannot
correct the unknown sampling bias of a truncated bank.

## Synthetic checks

Six tests include comparing the SAT constraints to independent packed-bit
updates for two fixtures of 496 fixed mechanisms each, uniqueness and
repeatability in all families, contradictory records, constant masks,
coverage of all modes, invalid inputs and budget stops. The smoke uses
six independently generated devices per family at both 16 and 32 ordered
requests, retaining all 36 fits. It raises the candidate limit to 128.
A heuristic medoid minimizes total Hamming distance to the distinct
forecast vectors on 64 separate unlabelled six-press probes. Scoring
uses another 64 six-press words per device, each bit counted once.
The probes and test words are shared across families within a seed.

| Rows | Exhausted / 18 | Unique | Returned | Conflicts | First / 6,912 | Medoid / 6,912 |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 0 | 1,879 | 14,299 | 5,144 | 5,254 |
| 32 | 16 | 5 | 549 | 2,232 | 6,548 | 6,564 |

All fits produced witnesses. No conflict cap fired. The true mechanism
occurred in only five 16-row banks. All exhausted banks contained it.
The hardest by conflict count was plain seed four at 16, which reached
the model cap with 22 distinct modes and 1,601 conflicts. One repeat
measured mean fit times of 75 and 56 CPU milliseconds respectively,
including constraint construction and witness replay. Small synthetic
development fixtures alone cannot establish an application advantage.

With the locally provisioned solver, from the evidence directory run

```sh
export PYTHONPATH="$PWD/shuttle/.cache/solver:$PWD"
python -m unittest shuttle.test_shuttle_sat
python -m shuttle.shuttle_sat_smoke | cmp - shuttle/shuttle_sat_smoke.json
```
