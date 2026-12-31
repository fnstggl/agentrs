# Independent conventional solver on the isolating schedule

From the evidence directory, use the project Python with one numerical thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p work/.cache/itinerary
g++ -std=c++17 -O3 -fPIC -shared itinerary/review/join.cpp -o work/.cache/itinerary/join.so
python -B -m unittest itinerary.review.test_join
python -B -m itinerary.review.join_examples
```

The library path can be overridden with `ITINERARY_JOIN_LIB`. Keep the library
outside the module directory. An initial launch with a sibling `join.so`
shadowed the Python module and failed before any fixture ran.
`join.solve(x,y)` takes ordinary lists of paid 16 or 32 orders and replies,
and returns `[thread,word],work`. The signless offset diagnostic uses the
identity opening. The external runner still refits the prescribed offset.

## Search and price

The first two identity orders fix and check the offset. The third sends every
first-page reference to 2, followed by an identity page rooted at 0. Only
Thread gives raw destinations 2,2. The remaining orders must start with an
identity page and have both roots zero and six final-page permutations.
The solver rejects other schedules. It checks the empty word for Keep or
Code and each one-field Alias when applicable.

For each of the first 13 isolating pages, advance records 0 and 1 through
each nine-letter prefix. Independently reverse each nine-letter suffix
from the two measured raw endpoints using inverse columns. A full walk
satisfies these pages exactly when the 26 intermediate records coincide.
Each of the two tables has 10,077,696 entries. Two generation passes per
table count and fill 4,096 buckets. Each step applies an affine map to
two planes of 26 bits simultaneously. For any permutation f of four
two-bit strings, f(3) equals f(0) xor f(1) xor f(2). Thus knowing the
first three images suffices to apply it. This costs 48,372,936 vector
extensions, including both counting passes. The two main arrays occupy
161,243,136 bytes, plus bucket and chain storage.

The 52-bit encoding, shift-xor and odd multiplications are reversible.
Twelve bits select a bucket. A local index locates possible equal keys and
the whole remaining 40-bit value is compared, preserving every multiplicity.
For each bridge the full walk is executed on both roots, most recent paid
page first, rejecting on a mismatch. Opening responses have already been
checked. The receipt counts these executions, index comparisons and bridges.
At 50 million local comparisons or a million bridges, a further step stops
with an unknown total. No exhaustion claim survives a cutoff.
`complete` certifies a total **string count**. `full_bank` additionally
requires every string in the offered list. Beyond 2,048 saved long strings
or on interruption, only a bounded subset of saved candidates is offered,
and the decision has no full-posterior interpretation.

With equal prior mass per law and uniform nuisance values, relative weights
on matching empty, Alias and long strings are 4 times 6^18, 6^17 and 1.
A candidate with at least half the offered weight has a pointwise modal
output on every future input. Otherwise rank offered strings by weighted
agreement over up to 8,192 independent synthetic scenarios split evenly
between permutation and arbitrary pages, using all four pages for Thread.
This is a Monte Carlo choice restricted to compatible words. Ties go to
the first in length then lexicographic order. Only a single word is deployed.

## Ambiguity

Each isolating order has at most 12 endpoint pairs. Thirteen orders give
at most 106,993,205,379,072 records of these pairs for 101,559,956,668,416
long strings. This count alone does not establish identifiability.
`distinct_at_least` counts different response profiles on 256 independent
test pages over all four roots. Any difference yields a valid separating
experiment with leading identity pages, also for Thread. The solver saves
one explicit example where available. Equal finite profiles prove nothing
about equality elsewhere.

* On permutation pages, a^12 b^6 and b^6 a^12 coincide. A permutation of
  four elements has order dividing 12. With constant columns a mapping
  to 0 and b mapping to 1 the two destinations are respectively 1 and 0.
* On **all** pages, a^15 b^3 and a^3 b^15 coincide. Every orbit has at
  most three transient steps before a cycle of length dividing 12.
  Consequently f^15 equals f^3 for any four-point function f. This
  identity persists through every page and both modes.

## Separate synthetic checks

`join_examples.json` records all sixteen fits on eight invented histories.
Four random long words admitted 3, 2, 2 and 4 candidates at 16. Two
selections matched the generating word. All four were unique at 32.
Two direct controls and an Alias were selected at both deadlines.
A repeated-power Thread example admitted 710 and 73 physically separable
strings respectively. The solver missed its exact spelling at both caps.
All counts and offered banks were complete. CPU ranged from 0.439 to 1.609
seconds with a process peak of 185,396 KiB. These include preparation of
the diagnostic record and exclude the external compiler, head and judge.
Times and process peaks vary on replay.

The tests include a constructed schedule measuring each multiplicity
modulo three and four. Least nonnegative residues 11,7,0,0,0,0 sum to 18,
so there are exactly 31,824 walks. The solver counts all despite storage
overflow. A separate enumeration of that support checks the 32-order
filter. An all-identity stress test checks the unknown-count path. These
synthetic checks make no claim about reserved or development outcomes.
