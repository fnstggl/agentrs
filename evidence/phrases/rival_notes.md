# Conventional conditional rival

The preregistration is [rival.md](rival.md). This solver receives two complete lists and no other installation-specific input. Build and check from the evidence root.

```
mkdir -p work/.cache/phrases
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared phrases/rival.cpp -o work/.cache/phrases/rival.so
python -B -m unittest phrases.rival_fixtures
python -B -m phrases.rival_fixtures
g++ -std=c++17 -O2 -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all phrases/rival_counts.cpp -o work/.cache/phrases/check_counts
work/.cache/phrases/check_counts
```

Use `phrases.rival.buy(x,y)` and `phrases.rival.solve(x,y)`. The module loads one native function. Each call starts afresh with a deterministic random stream depending on prefix length and call type. Clocks in the fixture receipt are costs of that run and will vary on replay.

## From readings to graph samples

Integrate display-normalized differences. For each new glyph k following i,j, the singleton, pair and triple totals can be evaluated at the observed previous totals. Enumerate the eight settings of R(j,k), R(i,j), R(k,j), requiring repeated references to agree and space edges to be absent. Keep only settings yielding the reported total under each public policy. Induction on prefix length proves this conjunction equivalent to the paid structural readings. Propagate forced bits and row cardinality. The procedure can leave correlated residual predicates. Test plain and one-key controls separately and prefer a compatible control if available.

For each possible quartet, scan the 24 columns of its latent common set. At a missing common base, every observed positive there forces that row's addition. At an included base, each observed negative forces a removal. Reject second forced exceptions in either direction. The state is the number of remaining inclusions and two four-bit masks. Unobserved columns can be summed out with binomial coefficients. Given p observed positives and n observed negatives, and indicators a and d for forced addition and deletion, the terminal number of choices for a row is

```
(d ? 1 : 12-p+a) * (a ? 1 : 12-n+d)
```

This counts actual histories with the exception multiplicity. Each labeled partition into six unordered quartets has the same prior weight before observing the rows. Sum products of quartet counts over disjoint covers by branching on a row of low degree and memoizing the remaining set. The mass uses double accumulation and is calculated **before** applying residual predicates. The independent enumeration fixture compares the native quartet recurrence with traversal of all 2,704,156 common sets in each of five test cases. Counts were 1,162,737,583,128,576, 144, 1, 278,784 and 0 respectively.

Sample covers proportional to those products. When summation clips, choose a quartet by local completion count until a known subtree is reached and include the proposal normalization in the weight. Sample the six groups in randomized order. After each, propagate forced literals into the remaining groups. Accumulate the ratio of conditional to original group count. Reject inconsistent particles. These are importance proposals. Finite sampling, truncation and self-normalization can produce inaccurate weights or miss modes. No posterior probability or exhaustive recovery claim follows from a concentrated sample. The fallback completes rows with twelve permissions and tries bounded exchanges to satisfy remaining predicates. That fallback can violate quartet compatibility. Prefer a cheaper matching simple model over a failed structural fit.

Select a single sampled representative by agreement with the empirical predictive distribution of up to 384 resampled programs. Use 128 independent 44-symbol proxy strings split between the two public regimes. No held strings or outcomes enter this projection. The exact graph equality tests on fixtures use generated truth only on the evaluation side.

## Purchasing and limits

The first discretionary query visits every glyph and repeats its last for policy detection. Then compare four greedily built chains. The main score is entropy of the next signed-normalized quote change conditional on the previous two changes, approximated over a bank. Diversity, future outgoing uncertainty and repeat costs help resolve near ties. Earlier than twelve completed orders, use independent row completions subject to forced bits for a cheaper approximation. Up to 224 resampled programs guide later chains. All symbols in a chain are decided before any answers to it are available.

With one remaining structural law, let u be the sum over rows of max(0, number of unforced entries minus one). If 0 < u <= 9 times remaining purchases, ask up to nine unresolved ordered pairs separated by spaces. A pair after a reset or a space has a second change of one or four under either policy after orientation correction. The last remaining entry in each row follows from its size. Thus u drops sufficiently on every such query for full recovery by 32, assuming truthful replies and a sound unique-policy elimination. This is a conditional argument. It does not assert the threshold is reached on every possible input.

The native solve allows 64 million prior states, 50 million cover scans and 40 million draw scans per policy, with 24,000 attempts and smaller early stops. Corresponding buyer bounds are six million, 3.5 million, two million and 1,400. A 524,288-slot memo table is limited to 75% occupancy. A CPU safety check at 3.8 seconds for fits or .55 seconds for a buyer call can interrupt search. Such an interruption is logged and may affect deterministic replay. Overall measured caps still apply. The counters `fixed_*` are literal counts prior to enforcing a quartet cover. `possible_*` is a survival flag rather than a proof of support. `pre_residual_mass_*` is -1 for an interrupted cover sum, zero for skipped or eliminated branches. `clip_events` counts limit encounters, which can overlap. `relaxed_rows` counts independently completed **matrices**. `compatible` counts accepted sampled points including repeats. `isolated` counts explicitly requested concluding pairs. The fitted point's paid errors are always recounted directly.

## Disjoint synthetic tests

The fixture file uses eight independent matrices on paired Optimal and Suffix installations. At 16 all sixteen active fits matched every paid answer, yet each had 6–30 wrong permissions. At cold 32 all sixteen recovered the exact policy and matrix with all 576 bits forced. Rival used 74–122 explicit isolated tests in these campaigns. Each campaign included one to four finite search limit events during buying. No emergency CPU stop occurred. This supports the plausibility of saturation on these schedules only. The frozen prefix error is a separate issue.

On this single-thread fixture run the maximum CPU costs were .529 seconds across 30 active decisions and .286 seconds per active fit. A separate unstructured purchase test took up to 1.980 seconds per fit. Peak high water was 25,036 KiB. These are rounded-up development costs before the separate graph export. The receipt includes uniform and isolated controls. An isolated pair followed by a space provides no discrimination between policies, so the two isolated schedules share the same answers. The solver chose the wrong policy in one of those two cases at each cap.

Early synthetic debugging caught two construction faults before freezing. A default empty relation represented the plain control despite matching its outputs. It now emits the actual Line specification. A native zero-based placeholder was briefly serialized as glyph 25 in trailing space positions. It now emits space. All stated timings and outcomes are from the corrected files, checked against the public interface.
