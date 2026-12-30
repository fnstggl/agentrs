# Exact inversion on a clipped integer cascade

The inputs are six-frame tapes and seven observed readings per tape. Subtracting the
first reading removes the camera offset. A raw channel's current, difference,
previous and smoothed values are computed once per frame. No hidden program or
feedback from future tapes enters the inverse.

## Search

The generating support has two lag families. Each permits three current stages,
two differences, three lags of its family, four additive stages and four gains.
Each position has four possible channels and two signs. This gives
`2 × 560 × 70 × 8^8 = 1,315,333,734,400` syntaxes. Completeness refers to this
support and a separate identity control. Programs elsewhere in the executable
grammar need not be found.

A signed side value lies in [−8,8]. Each stage is nondecreasing on all 25 clipped
integers, including zero gains, rounding ties and saturation. An output interval
therefore has an interval preimage or an empty preimage. A bottom-up table also
stores each frame's reachable states for all smaller prefix inventories. It uses
the union of transitions for every channel and sign permitted by the next role.
These sets relax agreement of stage choices between frames.

Search tries a common suffix for every frame. It intersects each interval
preimage with the reachable set of the remaining inventory, discards an empty
intersection, and passes the span between the smallest and largest feasible
states to the next step. Taking the span can retain extra states inside a
preimage. It cannot drop a fitting program or admit a final mismatch. Every
retained state lies in the preimage of a valid suffix interval, and a zero-stage
prefix reaches only the observed input. Full candidates use the very same stage
sequence in every frame.

## Behavioral equivalence and choice

A terminal side state is specified by the current raw value x, previous raw
value r, and the smoothed prior h. There are five choices each for x and r.
For any fixed r, h lies in the five integers from r−2 to r+2. Every triple can
be realized on six frames. Four updates from zero attain all integers from −4
to 4. Choose four raw samples ending at smoothed state 2(h−r), then append r and
x. This independently realizes all 125 possibilities on each channel. Earlier
frames, including reset, also lie in this domain. Thus any two different output
functions disagree on a legal six-frame command. Equivalent functions cannot be
separated by longer tapes either. A restricted offered menu can miss a witness.

Reduced ordered decision diagrams represent the primary input and four such
side states. Exact branch comparison disambiguates hash collisions. For a uniform
independent length-12 tape, ten exact smoothing recurrences followed by r and x
supply the integer weight of each side state. Pairwise disagreement is counted
over `5^49` equally likely assignments, since only the terminal primary matters.
The selected program minimizes total weighted disagreement with retained
syntaxes. This is a medoid among those programs under equal syntax mass, as
obtained from the stated generation process with equal lag-family probabilities
and conditioning solely on exact observations. A different prior, a noisy
instrument or an out-of-support source changes that interpretation. If identity
fits, the solver gives that control priority separately.

## Interface and budgets

- `solve(rows)` returns `(program, stats)`. An empty program indicates the
  control or fallback. Check `empty` and `control_priority`.
- `enumerate_programs(rows)` returns the candidate list and counters.
  `complete=1` means neither search limit interrupted enumeration. The default
  limit is 60,000,000 candidate extensions plus per-frame interval tests
  (`stop=1`). Storage permits 32,768 structural matches (`stop=2`). A compatible
  identity is listed separately. `transition_images` counts primitive table
  images. `reach_images` counts union lookups for reachable input bits.
  These preprocessing counts are additional to `work`. Counters do not measure
  machine instructions or elapsed CPU.
- `separators(programs)` returns six-frame witnesses and diagram counters.
  Unequal pairs receive a distinguishing input, with duplicates removed. With
  at most 512 programs, up to three variable orders are attempted. Each stops
  at 60,000 nodes or when charging a branch would pass 25 million branch
  visits. The offending branch count is included. Counters sum all attempts.
  If these limits prevent exact analysis, `diagram_capped=1` and `exact_medoid=0`.
  A fixed-seed design of at most 2,048 terminal draws, reduced to fit two
  million program-draw pairs, then estimates a medoid. Empty witnesses in
  that case give no equivalence result. `full_medoid` in `solve` requires
  complete support, an exact comparison and no control override.
- `acquire(programs,menu)` maximizes disagreement of six-frame responses
  (ordered pairs with differing predictions), breaking ties by menu order.
  It charges one forecast frame per candidate and offered frame. This helper
  evaluates the full supplied menu.

## Component checks

Run from the directory containing all three runtime sources. The Python wrapper
uses NumPy and compiles the adjacent C++17 files once per process into a private
temporary directory. The compiler must support unsigned 128-bit integers.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_invert
python inverse_fixtures.py | cmp - inverse_fixtures.json
```

Tests include independent direct preimage sets for both lag families, exact
one-channel probability sums, input checks, controls and limit paths. The
fixture generator has its own deterministic keys, 200 programs alternating
lag families, a first tape with zero side channels until the last frame and
otherwise independent uniform values. Each program uses the same prefixes
and 16 fresh length-12 test tapes across all three budgets.

| Paid tapes | Unique syntax | One behavior | Exact terminal, first | Exact terminal, medoid |
| --- | ---: | ---: | ---: | ---: |
| 8 | 70/200 | 95/200 | 3175/3200 | 3178/3200 |
| 16 | 97/200 | 126/200 | 3191/3200 | 3192/3200 |
| 32 | 126/200 | 160/200 | 3198/3200 | 3198/3200 |

All 600 fixture searches retained the generating program and finished within
the search and diagram limits. All surviving predictions matched paid readings.
Every unresolved case had a feasible distinguishing probe. The optional
`split_*` counters describe one hypothetical witness purchase after each
prefix. It does not enter the reported terminal comparison. These are
component checks on generated examples. They do not establish a performance
bound on other workloads or a study result.
