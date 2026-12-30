# Exact scope of a suffix-register representation

Run from the evidence directory.

```sh
python -m unittest splice.review.test_suffix_check
python -m splice.review.suffix_check
```

## Sharp bounds within the stated class

Let V(w) be the column of bits returned by the possible responders after a
nonempty word w. A signed tag selects one fitted bit and optionally inverts
it. Two words using the same slot must have equal or complementary columns
across the whole family. Conversely one fitted bit per such class suffices,
using the representative word for orientation. This proves the slot minimum
under this readout rule. It assumes a single fixed tag-generating circuit
that can realize every responder with its own head.

For each positive suffix q form the function Fq(h) = V(hq) of the history h,
including the empty history. A literal is a constant tag. In the restricted
class each event selects a fixed literal, register or complemented register
for each new register and for its emission. Reads use the old state.
Substitute the instructions along q into its final emission. The result
is still a literal or a single signed register of the state after h.
Consequently one register cannot serve two nonconstant suffix functions
unless they agree or are complementary on all histories and components.
The sign must be common to the entire profile. This is a lower bound even
if extra output slots are available.

For sufficiency give each nonconstant class one register representing its
oriented suffix q, initialized to the tag of V(q). On event x its new value
is the tag of Fq(hx) = F(xq)(h), a predecessor with x **prepended**.
Take a signed copy of its representative, or emit a literal for a constant
function. The one-letter functions give the outputs. This realizes both
minima simultaneously in the abstract instruction class. A native graph
can still exceed its instruction, work, slot or register allowance.
Allowing data-dependent source selection, state recoding or bit arithmetic
changes the class and can invalidate the register lower bound.

For each responder, separately run q from every state accessible from reset.
Equality of these lists across q and r, with one common optional complement,
is equivalent to equality of Fq and Fr up to that complement. Each reachable
state has a witnessing prefix in its own responder. Different states need
no common reaching prefix across responders. A profile is constant precisely
when each individual list is constant. Those constants can vary by responder.
No joint state expansion is needed.

## Independent verification

The reader runs whole suffixes from raw reachable states. It uses a priority
queue ordered by length then word and does no component minimization. It
checks the canonical test words, orientation, initial tags, all event rules,
work counts and the first violated capacity. The D01 checker reloads each
program and symbolically propagates a channel index plus its unary value
table. Once the event is fixed, each selected wire in the restricted program
depends on at most one old register. This checks even unreachable tag values
independently. For the numerical-address control the address is fixed in
turn, leaving at most one varying bit per selected expression. No enumeration
of joint register vectors is used. Seven tests include corrupted routing and
gather instructions, literal-only outputs, empty-history distinctions, sign
sharing and resource failures. Forty small synthetic families were also
checked under reordering, unreachable states, complements and duplication.

## Addressed and broadcast controls

The rotating fixture has m bits and a pointer moving cyclically. Events are
advance, toggle at the pointer and probe. All m × 2^m configurations are
reachable by setting bits during a circuit and advancing to the final
pointer. At a common position a differing bit can be probed after rotation.
At different positions a probe distinguishes the addressed machines if
either selected bit is set. Otherwise first toggle both. For broadcast,
a probe exposes different vectors directly and a toggle distinguishes
different addresses when the vectors agree. Thus the flat forward state
count is sharp for both variants.

With addressed output only a final probe can produce a nonzero column.
It is one-hot at the final address, conditional on one current bit, possibly
toggled. The suffix functions are exactly the two polarities of that
*condition* at each relative address. These 2m functions are distinct and
none is the global complement of another for m ≥ 3, since each can emit
the zero vector and none can emit the all-ones vector. The slot count is
m+1. An explicit construction keeps the current and toggled probe tags
side by side at each offset. Rotate the pairs on advance and swap the
first pair on toggle. Those analytic equations agree with the compiler.

For broadcast, the suffix applies a relative mask of toggles to the full
vector. Every mask is reachable by advancing and toggling around the ring.
Only complementary masks are identified, so both minima are 2^(m−1).
The observed compiler limits agree with both formulas.

| Fixture | Flat states | Min. registers | Min. slots | Compiler |
| --- | ---: | ---: | ---: | --- |
| Addressed 3 | 24 | 6 | 4 | 28 nodes |
| Addressed 15 | 491,520 | 30 | 16 | 100 nodes |
| Addressed 16 | 1,048,576 | 32 | 17 | slot limit |
| Broadcast 5 | 160 | 16 | 16 | 76 nodes |
| Broadcast 6 | 384 | 32 | 32 | slot limit |
| Broadcast 7 | 896 | 64 | 64 | slot limit first |

All intermediate addressed sizes 3–15 and broadcast sizes 3–5 compiled.
The separate hand-built `addressed(m)` D01 control for 3–15 stores a
numerical pointer and m rotating bits. It uses a bit test and the address
to form the output tag, outside the restricted instruction class. Its
m+1 cells and 3m+17 nodes beat the restricted compiler on both counts
at every checked size. At m=15 this is 16 cells, 62 nodes and 1,055 bytes
versus 30 cells, 100 nodes and 1,668 bytes. This control uses the known
fixture mechanics. No automatic discovery follows from its existence.

## Reversal counterexample

Use seven states, reset zero and decoder i modulo two. Letter zero moves
around a seven-cycle. Letter one maps state zero to one and fixes all other
states. Start with the decoder's subset and take preimages under the two
letters until closure. The independent traversal finds all 128 subsets.
It verifies each by rerunning its positive witness from each state. The
starting subset has the positive seven-cycle witness. The longest witness
in this traversal has ten letters. Singletons distinguish all seven reachable
forward states. There are 126 nonconstant subsets and complement pairing
leaves 63 necessary registers. One output slot suffices. Adding an always-zero
responder prevents pairing opposite nonconstant masks, so the minima become
126 registers and two slots. Both exceed the 32-register limit. Both
forward controls use one numerical D01 register and seven nodes.

The exponential gap extends to arbitrary n ≥ 2 with three letters. Take a
cycle, an adjacent swap, and a map merging one chosen state into another
while fixing the rest. The first two generate all permutations. Conjugating
the merge gives every elementary replacement. Any function is a collapse
onto one representative per fiber followed by a permutation of the
representatives to the desired images. A singleton decoder therefore has
every possible preimage, giving 2^(n−1)−1 nonconstant signed classes against
n forward states. These are representation bounds only.
