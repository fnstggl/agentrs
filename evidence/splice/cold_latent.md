# Cold inversion with hidden states

Build from the evidence directory using one CPU thread.

```sh
c++ -O3 -std=c++17 -shared -fPIC splice/cold_latent.cpp -o splice/_cold_latent.so
python -m unittest splice.test_cold_latent
python -m splice.cold_latent_fixtures
```

An alternate library path can be set in `SPLICE_COLD_LATENT_LIB`.
`cold_latent.solve(states, alphabet, rows, queries, limit=2_000_000)`
returns JSON-compatible counts, forecasts, a witness and statistics.
Each word starts in state zero. Every transition table and every binary
decoder has equal prior weight. Forecasts are marginals in bit order 0, 1.
A witness consists of the flat state-major table and the state decoder.

## Exact search

Follow observations to the first unknown call. A state followed by a
particular remaining event string must always finish with the same bit.
Intern suffixes and reject contradictory obligations, including the empty
suffix that determines the decoder. Try returns at each demanded cell.
Follow their consequences until a different unknown cell, reusing the
trial value on repeated visits. Test the consequences jointly for all
blocked words at that cell. Force singleton choices. Branch first on the
fewest surviving choices, favoring shared cells close to the readout.

State zero has a fixed name. Every newly reached state can use the next
unused name. A split considers all named states and one fresh representative
if available. A forced fresh representative also introduces a name.
The visited names are reachable from reset by assigned transitions. The
order in which calls are selected depends only on the canonical history.
Each fully labelled completion follows one such history after renaming
states by their first introduction. Conversely each reached state has
a determined occurrence, so two distinct injections of the introduced
names into the actual labels produce distinct completions. With n states,
u names including reset, f free cells and d fixed bits, a successful
partial table contributes exactly

```
(n−1)! / (n−u)! × n^f × 2^(n−d)
```

All unvisited cells and bits remain in this count. The search can also
accept when every state is known to emit the common required bit, since
then unresolved continuations cannot change any observation. A witness
fills remaining choices with zero and is checked on every original word.

Project all unseen queries together. Those blocked at the same cell share
a split. Those blocked at different cells can be extended separately for
their marginals. Every extension uses the same naming rule. An unset
terminal bit contributes equally to both bins. A free last transition
can be summed across all possible states without branching. With no
observations every terminal bit is fair by decoder symmetry. Known constant
readouts over all reachable states contribute identically to all queries.
The solver records coefficients by free-cell count and expands the powers
with Python integers. Every returned histogram must sum to the labelled
completion count.

## Limits and verification

Sizes are 2–6 states, up to 256 transition cells, 1,024 observations, 8,192
queries and 1–32 events per word. The visit allowance ranges from zero to
100 million. The solver keeps one mutable table, two bounded suffix arrays,
up to 32 frames of query continuations and a bounded coefficient array.
Search remains exponential. The cap charges observation nodes and additional
partial-table nodes for forecast splits. Forced transitions, scans, scored
words and transition lookups have separate counters. Exhaustion yields null
count and forecasts. An accepted branch can still supply a verified witness.
A completed contradiction yields zero and all-zero histograms.

Eight tests include exhaustive labelled enumeration for all short binary
pairs, four 3 × 3 fixtures with 157,464 possible pairs each, recurrence
through 32 events, 4 × 3 conditional-count identities and wide analytic
6 × 40 counts. Seven compatible labelled pairs in the two-state unary
00-readout fixture all agree on every further nonempty word. Agreement
need not establish a unique table or decoder.

The timing fixtures use four synthetic tables at each of 3 × 3 and 4 × 3,
two prefixes of 16 and 32 words and 16 query words. The last decoder at
each size is forced constant as a stress case. The other decoders are
independent fair bits. All 16 batched calls finished under the default
allowance. Recorded CPU maxima were 7.8 ms at 3 × 3, 32.7 ms for mixed
replies at 4 × 3 and 745 ms on the constant 4 × 3 case. These small
fixtures do not establish general feasibility at larger sizes.

### Scalar attempt

The first version charged a separate visit for each forecast at each
accepted partial table. It exhausted two million visits on both prefixes
of the constant 4 × 3 case. The failure file preserves both runs with
a wider rerun. The patch recreates that version in a separate directory.

```sh
d=$(mktemp -d)
cp splice/cold_latent.cpp splice/cold_latent.py splice/cold_latent_fixtures.py "$d"
patch -d "$d" -p0 < splice/cold_latent_scalar.patch
c++ -O3 -std=c++17 -shared -fPIC "$d/cold_latent.cpp" -o "$d/_cold_latent.so"
env -u SPLICE_COLD_LATENT_LIB python "$d/cold_latent_fixtures.py"
env -u SPLICE_COLD_LATENT_LIB python "$d/cold_latent_fixtures.py" 30000000
```

At the wider allowance every output digest agreed with the batched
version. For the 16-word failure, scalar and batched visits were 12,326,368
and 1,111,214 respectively. The 32-word counts were 5,936,966 and 519,962.
The change in visit units accounts for much of this difference. Transition
lookups fell by less than one percent and the first batched timing was
slightly slower. These measurements support exact agreement only. They
provide no evidence for a learned improvement or guaranteed acceleration.
