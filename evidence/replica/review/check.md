# Independent reconstruction of replicated mark behavior

Run from the evidence root.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest replica.review.test_check
OPENBLAS_NUM_THREADS=1 python -B -m replica.review.check
```

The signed calibration is sharp for this three-rule family. Use Set A
alone, then Set A and concurrent Clear B in each delivery order. The
uncomplemented answer triples are 101 for arrival, 111 for Set wins
and 100 for Clear wins. Their complements give three further distinct
triples. Two binary replies have only four possible paths even with
adaptation. Three therefore suffice and are necessary for deciding
the rule and sign uniformly. They cost three resets, three replies,
five operations, five origins and fifteen clock components.

## Why the programs suffice

All ticks from one source form a chain. A Set issued at tick t of
source i survives under Set wins exactly when every delivered Clear
has component i below t. It suffices to compare the largest delivered
Set tick from that source with the largest Clear component i. Empty
maxima are zero. A strict inequality implies a delivered Set exists.

Under Clear wins, a Set must cover every delivered Clear's local tick.
Keep the maximum such tick per source of Clears. For a fixed source
of Sets the clocks are ordered componentwise. Their componentwise
maximum is therefore the clock of a single latest delivered Set if
one exists, with positive local tick. Testing that clock against the
three Clear maxima is sufficient. Taking a maximum across *different*
Set sources would fail. On [16, 68, 224, 264] each of two independent
authors clears and then sets. Neither Set saw the other Clear. Their
combined clock covers both. The checked graph correctly returns zero.

## Replay

The independent reader constructs complete histories from local ticks
and predecessor sets. It requires strict inclusion for every proper
predecessor, rejecting missing ticks, cycles and missing causal
dependencies. Set wins has a second characterization on finite partial
orders. Some maximal delivered event must be a Set. A surviving Set
has a maximal successor or is itself maximal, and any Clear above it
would have removed it. Clear wins requires one delivered Set whose
predecessors include the entire delivered Clear subset.

The reader enumerates all 19 labelled single-tick orders and eight
operation assignments. It checks each multiset of delivery words
before preserving the fixture order for digests. This covers 18,240
short scenarios, with 9,120 distinct encoded words. Omitted events can
make different source histories produce the same observations.
A vector-maximum simulation independently regenerates all 256 longer
histories and their sampled deliveries. Every history has nine
created operations and sixteen deliveries. Of these, 206 omit at
least one operation.

A separate dependency evaluator reads the compiled D01 nodes and
applies simultaneous stores. The [receipt](check.json) matches all
206,544 individual outputs and the screen commitments including
both continuation witnesses. Outcome bits in the receipt are ordered
arrival, Set wins, Clear wins. The original compiler and inference
function are under test. No time or peak memory measurement is
verified. The finite stress samples do not cover arbitrary histories.
The state argument concerns the specified valid vector clocks and
the three declared rules only.
