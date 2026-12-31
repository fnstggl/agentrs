# Column inference and a limit on exact recovery

This is a conventional challenger and its own synthetic check. It uses the
public mechanics. It receives words and readings only. The forecasts below
come from separate constructed fixtures, with no development or reserved
draws and no D01 score claims.

## Exactness question

The two opening readings are 2 and 1 plus the display offset modulo 7. Even
grant the true law and offset to the buyer. For fixed random coins the
remaining 14 readings admit at most 7^14 different transcripts. Adaptive
words are determined by preceding replies. For exact behavior on all longer
jobs a late fitted shift does not enlarge this limit. On all-zero commands
the initial placement fixes the raw count for every permitted program, so
the correct shift must be the same for any identical prefix. More generally
two target functions agreeing on an all-zero job cannot both be produced
by different shifts of one fixed raw function.

A command pulse padded on the left by zero commands can be observed on
either legal longer length. Write n for its occupancy histogram and y for
the 13 raw readings. Then y[p] − y[p+1] = n[p] − n[p+4]. Step four cycles
through all sites and sum(n) = 6, fixing every occupancy. In Direct and
Dwell the first pulse applies every displacement. Unwrap site 12 as −1.
The possible intervals [2j−1, 2j+1] are ordered, sharing only endpoints.
Sorting with multiplicities recovers the six displacements, even at ties.
Seven such columns give 3^42 equally probable, distinct functions per law.

For Yield, restrict to one through five repetitions of one command, with
every sensor start. Direct enumeration in `rival_limit.py` gives 577
signatures of the 729 columns, with class sizes 1, 2, 3, 4, 5, 13 occurring
480, 66, 22, 2, 6, 1 times. The full behavior can distinguish more. The
seven-command restricted signatures have prior multiplicities given by
products of seven independent class sizes. Even a perfect choice of the
7^14 heaviest signatures covers only the mass below. The bounds hold also
averaged over independent random coins, under the uniform ternary prior.

| Law | Upper bound on all-input correctness of 16 freeze, even with late shift |
|---|---:|
| Direct or Dwell | 678223072849 / 3^42 ≈ 6.20e−9 |
| Yield | 14525103071553417 / 3^42 ≈ 0.00013275 |

These statements bound perfect all-input identification. They leave open
average predictive accuracy, success on a finite goal sample and the
performance of a rebuilt 32-order challenger. The law need not be unique.
For example a shared displacement at every mover preserves separation,
so all laws agree. Even for fixed Yield, all-zero responses and responses
(+1,−1,0,0,0,0) on every nonzero command both leave the reset unchanged
forever. Conversely commands 1 and 2 with respective columns
(+1,−1,0,0,0,0) and (+1,+1,0,0,0,0) on the word [0,0,0,1,2,2]
produce raw readings 3, 2 and 1 in Direct, Yield and Dwell.

## Computation

* Treat each nonzero command as a 729-way variable. For each law remove
  values inconsistent with unary words. Build Boolean pair tables by
  simulating the complete interleaved word, including zero ticks for Dwell.
  Broad tables use batches of independent partner values. Keep interactions
  between all movers within each simulation.
* Eliminate variables of degree at most two, choosing the smallest current
  product of domain sizes. Sum the product of incident factors and node
  weight over the variable. Multiply this sum into the remaining scalar,
  node or neighbor-pair factor, introducing a fill edge where needed. The
  distributive law preserves the sum over all compatible assignments.
  Reverse elimination draws use those same products at already drawn
  neighbor values. The three dynamic laws start equally weighted, so law
  weights are proportional to compatible counts. `eliminated` is 1 for
  a completed elimination or definite inconsistency. Arithmetic is double,
  so large integer counts can round beyond 2^53. Random draws use fixed
  local generator streams with finite precision and small modulo bias.
* If the plan fails or exceeds 16 million products for a law, use bitset
  propagation and 8,192 sequential importance trials. At each step select
  a small feasible domain favoring more remaining neighbors, and sample a
  value. Weight a completed branch by the product of available choice
  counts, treating failed branches as zero. Below 128 completions also try
  exhaustive search up to 750,000 assignments or 16,384 completions.
  Use a finished census if available. At the limit use the importance
  estimate if nonempty, otherwise the partial depth-first set. All such
  laws retain flag 0. These masses may be severely biased or miss solutions.
  The solver requests the general fallback for zero total support or words
  using more than two different nonzero commands. It first recognizes the
  old literal if the opening shift is 0 or 1 and all readings match.
* The buyer buys exactly two unary measurements per column after the
  openings. It compares all 16 five-tick placements starting with that
  command, remaining ticks optionally zero. It then adds binary proposals,
  24 sampled words per pair that would preserve a degree-two elimination
  plan within 3.5 million products for every surviving law. Unary options
  remain eligible. Each word yields all 13 sensor forecasts on 384 complete
  dynamic draws. Choose maximum empirical entropy excluding prior orders.
  The buyer commits to the order before asking, with an unshifted seven-bin
  histogram and offset for discretionary orders. The physical bill is
  32 resets, 160 commands, 32 sensor settings and 32 readings. Work counts
  include candidate evaluations, simulated assignments and repeated
  positions. They exclude low-level instructions such as retries to form a
  two-command candidate. CPU measurement includes all work.
* Fresh fits draw 768 programs and simulate 1,024 artificial goals split
  equally between lengths 8 and 11. The medoid maximizes total agreement
  with this empirical predictive sample. It fits every paid answer. A
  second choice starts from the medoid or an idle graph, takes up to three
  coordinate sweeps and tests all 18 single-entry settings plus 16 sampled
  alternatives per column on the first 512 goals. Keep a change only if
  agreement improves on the other half and overall. Both halves are used
  in selection. The paid head must still select the opening offset by
  maximum exact hits, lowest shift on ties. There is no additional minimum
  hit requirement on the edited graph. `hits` and `medoid_hits` expose
  both counts. The caller refits each released head independently.

## Separate fixture receipts

`rival_examples.json` keeps all four active synthetic groups across laws,
two literal controls and two dense dual groups across laws. Each group has
512 held synthetic jobs. Tests independently compare responses, head hits
and commitments. Only the fitted 16 and rebuilt 32 are scored here.

| Active dynamic fixtures | Medoid 16 | Edited choice 16 | Medoid 32 | Edited choice 32 |
|---|---:|---:|---:|---:|
| Direct | .3008 | .3047 | .8042 | .8042 |
| Yield | .3359 | .3696 | .7656 | .7656 |
| Dwell | .2876 | .3057 | 1 | 1 |

Both controls scored perfectly. The projected graph lost at least one
paid hit on 11 of 12 active and 3 of 6 dense 16-order fits, with a minimum
of six hits. All rebuilt choices fitted all 32 readings.
All 24 active dynamic fits completed elimination. Compatible counts ranged
from 870,912 to 1,447,352,660,544 at 16 and from 1 to 550 at 32. The
dense dual fixtures all required some wider search. Their edited choice
accuracies at 32 were .5430, .5205 and .5264 in the same law order.
These small, method-development examples retain misses. They cannot
establish a population ceiling. Measured peak process CPU times in this
run were 1.384 s per buyer and 2.921 s per fit, with process peak resident
set 226,220 KiB. Those figures exclude the external D01 deployment. No
worst-case timing bound follows.

Run from the evidence root on one CPU thread. Timing and resident memory
fields vary. The unit tests include an independent count over a three-way
cycle of binary constraints with four untouched columns and an explicit
unsupported schedule.

```sh
mkdir -p work/.cache/carousel
g++ -std=c++17 -O3 -march=native -fPIC -shared carousel/review/rival.cpp -o work/.cache/carousel/rival.so
python -B -m unittest carousel.review.test_rival
python -B -m carousel.review.rival_limit | cmp - carousel/review/rival_limit.json
python -B -m carousel.review.rival_examples
```
