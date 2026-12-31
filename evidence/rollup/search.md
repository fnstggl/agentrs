# Fresh symbolic search for rollup

From evidence/ use one CPU thread.

```sh
mkdir -p rollup/.cache
g++ -std=c++17 -O3 -march=native -fPIC -shared rollup/search.cpp -o rollup/.cache/libsearch.so
export ROLLUP_SEARCH_LIB="$PWD/rollup/.cache/libsearch.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest rollup.test_search
```

Call `tree, stats = rollup.search.fit(x, y, scale=1)` on the paid signed
responses and inputs, in order. Inputs have shape (n,8,6), responses
(n,8), both integral and n from 1 to 32. The answer is an uncalibrated
tree in the public grammar. The first entry of `stats['signs']` is its
fitted sign. `survivors`, `costs` and `signs` use identical ordering,
with at most 16 entries. Every call starts afresh, including its random
tape. No hidden states, target trees, generator or earlier fits are inputs.

## [Native method](search.cpp)

Evaluate a prefix expression over all active rows at once. A delay reads
zero on the first row. A moving aggregate includes only present values.
Seven leaves bounded by three and two temporal operators give an absolute
bound of 7·3·3² = 189. Use signed 16-bit intermediate values and wider
integer losses. Choose the sign minimizing total absolute error, positive
on ties.

1. Enumerate all trees of up to two leaves and two temporal nodes, and
   three leaves with up to one temporal node. Order commutative operands
   canonically in this enumeration. Keep a vector of actual outputs for
   each subtree. On more than four logs with an exact channel fit, stop
   after the two-leaf enumeration.
2. Seed multiple populations from good short expressions, recombinations
   and fresh seven-leaf draws. The latter contain all six channels and one
   repeat, adjacent binary reductions and two distinct window sites.
   Also allow alternative shapes, missing variables, repeats and shorter
   explanations. Reuse no training trajectories. Four restart schedules
   emphasize absolute error, the declared structural prior, squared error
   or the number of wrong tick predictions. All combine these with
   absolute error under the same fitted sign.
3. Use bounded tournament selection, mutation, subtree crossover, operand
   swaps, window relocation, reassociation, and joint changes of two
   operators. Occasionally detach an entire branch and try reattaching it
   with all binary connectors. Substitute cached small trees into an
   internal site, recomputing only its path to the root. The altered path
   executes across every tick, including effects on later outputs.
   Keep up to 52 candidates per generation. Suppress duplicates by
   complete syntactic key within the current bounded cache. Paid-output
   fingerprints encourage distinct behaviors during pruning. Fingerprint
   collisions and accidental sample agreement can discard useful trees.
4. Rank the archive by absolute loss, number of wrong ticks, class
   preference (installed, raw, exact prior, other), then size. Keep the
   first candidate for each distinct signed profile on 16 deterministic
   synthetic eight-row logs. These supply inputs only. This step removes
   some operational duplicates without proving functional equivalence.

Scale 1 allows four restarts with up to 24 generations each. Integer scale
up to 10 multiplies the restart allowance. Once any proposal fits exactly,
terminate the current restart after at least nine generations and stop
after at least two restarts, subject to the channel shortcut. Extra work
need not change a fit. All results remain marked incomplete. Neither a
zero residual nor an empty search front proves identifiability.

## Accounting and synthetic checks

Attempts divide into invalid or filtered proposals, syntax cache repeats
and actual full-data comparisons. Source counters split attempts into
enumeration, recombination, prior draws, mutations, crossovers, local
changes and context replacements. Rejected and duplicate attempts cost
work. `contexts` counts baseline evaluations for cached replacements.
`nodes` charges evaluated nodes including leaves, or just affected
ancestors after a cached substitution. `node_rows` also charges the final
synthetic profiles. Archive maintenance, sorting and generation overhead
enter elapsed CPU. No claim of equal CPU follows from proposal counts.

The [synthetic tests](test_search.py) use a separate evaluator to check all
returned losses and signs. During method development, moving whole branches
and changing paired operators improved recovery on 24 fixtures. A separate
post-freeze check used i from 100 to 123, `sample(796300+i, n)` and
`synthetic(529000+i, i%2)`, negating outputs when i%3 was nonzero. At
scale 1, all 24 fit exactly at 16, and 23 at 32. Mean fit time on this
worker was 0.17 and 0.20 CPU seconds. In the nested i=103 failure the
earlier fit had zero loss on all 32 logs, while the fresh fit had 268.
Scale 10 reached zero on restart five. This illustrates a search failure
and motivates retaining earlier fits and higher-work competitors. These
fixtures are independent of the pilot. No inference of universal accuracy,
learned structure or all-input equivalence follows.
