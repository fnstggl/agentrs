# Independent conventional challenge

The buyer and solver use paid orders and noisy reports. There is no clean intermediate state available to either. The synthetic trials below informed the choice of algorithm and schedule. The implementation was fixed before using any development tapes. The output is one permutation program or one control. The caller performs the final sign fit.

## Search and acquisition

The decoder first measures the two fixed controls with both signs. A control with fewer than 18% mismatches short-circuits search. Otherwise it guesses the structural sign from both repeated-key opening words, then fits Protect and Promote. An adjacent duplicate must yield a clean zero on the second assertion under Promote. Under Protect an observed true conflict persists. Their noisy evidence changes the relative search effort, with at least a quarter of the nominal proposals going to each mode. The final rule prefers a control within ten mismatches of the best structural cut. These choices are heuristics. No finite noisy transcript rules out either ordering.

A population tracks distinct low-error command maps. Before recombination, align the parents by maximizing matched directed edges and endpoints over all 720 vertex renamings, also considering complete reversal under Protect. Insert a random subset of aligned bindings by pairwise exchanges. Mutations include swaps, three-cycles, inverse-pair swaps and subsets of the nine edge exchanges induced by swapping two item names. One initial distribution favors putative inverse keys under Protect. The clean bits on opposite keys appearing anywhere in the same Protect word must disagree because the accepted orientations persist. This inference is soft on noisy reports. Descend by improving or occasionally accepting ties. Suppress duplicates and nearby predictions, preserving lower paid loss. Start on eight orders, carry the population forward at intervals of four orders and optimize again. On the final prefix also scan single-swap neighborhoods and partial item relabelings. The solver always starts from scratch on the requested tape.

The final search adds another initialization. For each word separately, simulate 12,000 independent random maps per mode and weight by exp(−1.12 × mismatches). Estimate the relative support for six ways two distinct assertions can interact, covering inverse, common source, common target, both possible directed chains and disjoint endpoints. Shrink small effective samples toward the prior. Sum log ratios across sessions, then use 32 bounded tabu searches over assignments to maximize the resulting pairwise score. Evaluate each seed on the actual whole reports. This temperature and the separate pairwise approximation give a source of proposals. Only the actual forward disagreement count ranks the final programs. The recorded `best` is that count after taking the better sign of the leading structural candidate. Neither the selected cost nor any list of survivors certifies optimality.

The buyer starts with the two prescribed orders. The next four include repeated suffix pairs. A recurring core of 15 keys expands to all 30, with two additional sweeps of the peripheral 15 keys in the final three positions of orders seven through sixteen. Thus every key appears by 16. Early coverage is uneven. Beginning with the seventh order, the buyer reuses a small population when the controls are a poor fit. It usually compares 192 prospective scripts using the sum of scaled predicted conflict variances and a bonus for low coverage. Every fifth prefix and control-like histories take one draw. This is a disagreement heuristic with correlated predictions. Event commitments hash the chronological orders and replies so far and the full next word. Conditional forecasts are ensemble means of predicted conflict bits with heuristic weights. They do not include display reversal or reporting noise.

The `tested` counter includes full evaluation of proposed maps, including repeats. `words` and `keys` count actual four-word batches with zero padding. `sim` counts independent maps used for word-level moments. `transitions` counts their individual simulated edits and the buyer's prospective edits. `candidates` counts pairwise contributions and `projections` counts neighborhood scores for the moment initializer. `trial` counts compared acquisition words. Nominal proposal targets are checked between search segments. Segment completion, warm evaluation and conditional moment seeds are charged in the actual counters. All session limits remain external.

## All-input distinctions

Ignoring report noise, the first two commands of a reset word identify inverse pairs by the second conflict. Reasserting the first key separates the modes. A third conflict on three distinct underlying pairs means a directed triangle. Trying orientations therefore recovers the unordered triangles. Distinct unordered edges occur together in a triangle precisely when they meet. The maximal cliques of size five in that adjacency graph are the six stars. Indeed three pairwise adjacent edges either share one endpoint or form a triangle, and no fourth distinct edge meets all three edges of a triangle. Thus the item names are fixed up to relabeling. Any orientation discrepancy must flip all or none of each triangle, so it is uniform throughout. Under Protect global reversal transposes every maintained relation without changing a conflict. Under Promote the sequence 0→1, 0→2, 1→0, 2→0 gives 0011 versus 0010 on the reversed dictionary. These are existential witnesses without a claim of affordable exact recovery.

The packed simulation stores six rows with an unused diagonal for purposes of precedence. Its first strict-matrix comparison failed. A Promote conflict can leave a marker at (a,a) because the pre-removal row of b contains a. The packed state consequently represents a strict order only after projecting away the diagonal. This never affects an observable result. Predecessors always explicitly include a, successors always explicitly include b, and a conflict tests two distinct items. On promotion only a is left as an insertion predecessor. Reusing the old row can therefore add only that diagonal bit. This describes an internal search representation. The issued dictionary has no self edge.

The standalone C++ test recomputes full transitive closure by a separate Floyd update. Traversal from empty through all compatible additions reaches 130,023 strict orders. Every order was checked for both modes on all 30 commands, first without any markers and then with all 64 diagonal decorations. Every conflict and off-diagonal successor matched. There were 1,088,460 conflicting commands per mode on undecorated orders. No frozen code was changed after this finding.

## Engineering limits

Initial unfocused distinct-key sweeps and aligned search often yielded clean accuracy around .64–.81. Reusing a small command set helped the Promote search, but an early version left nine commands unseen at 16 orders. The frozen variant adds both peripheral sweeps. In the same three paired synthetic examples this traded away one of the two perfect Promote predictions at 32. These are reused engineering examples. The algorithm remains sensitive to search, noise, ordering and the choice of coverage.

The receipt uses 128 fresh independent uniform words of length 36 per example, without the lag-copy modification. It is a solver check on disjoint synthetic dictionaries. Scores below count clean matches out of 4,608. Paid errors include report noise.

| Fixture | Mode | Matches at 16 | Matches at 32 | Paid errors at 32 | True map errors at 32 |
|---|---|---:|---:|---:|---:|
| 249 | Protect | 3250 | 3631 | 141 | 75 |
| 249 | Promote | 3251 | 3526 | 131 | 75 |
| 250 | Protect | 3304 | 3364 | 139 | 80 |
| 250 | Promote | 3275 | 3443 | 155 | 80 |
| 251 | Protect | 3266 | 3705 | 134 | 84 |
| 251 | Promote | 3128 | 4608 | 84 | 84 |

An explicit feasible map had lower paid loss in five of six final cases. The maximum observed buyer time was 1.373 CPU seconds, the maximum fit time 2.548 seconds and process peak memory 11,840 KiB. Times, close floating point choices and memory can vary.

From the evidence directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/precedence
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC precedence/review/rival.cpp -o work/.cache/precedence/rival.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off precedence/review/rival_closure.cpp -o work/.cache/precedence/rival_closure
work/.cache/precedence/rival_closure
python -B -m unittest precedence.review.test_rival
python -B -m precedence.review.rival_check
```

The library path can alternatively be set by `PRECEDENCE_RIVAL_LIB`. Compare the last output with `rival_check.json`.
