# Independent price and deployment readback

Development only. These checks use the recorded synthetic blocks and
public compiler contract. No new sensor queries enter any decision.

## Reproduction

Start in the evidence directory. The C++ replay uses the same standard
library random distributions, including the permutation routine.
Matching the native trial bytes requires compatible libstdc++, floating
point arithmetic and NumPy. Each command prints its companion JSON.
Run the extra triples commands for `meter_triples.json` and
`deployment_triples.json`. The aggregate check reads the saved receipts
and verifies their source commitments against the public archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest bitcost.review.test_bitcost_reader
python -B -m bitcost.review.meter bitcost passive coverage committee challenge
python -B -m bitcost.review.meter bitcost triples
python -B -m bitcost.review.deployment
python -B -m bitcost.review.deployment bitcost search-triples triples-triples
session=$(mktemp -d)
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=off bitcost/review/stage_counts.cpp -o "$session/stages.so"
python -B -m bitcost.review.read_stages "$session/stages.so"
python -B -m bitcost.review.panel "$session/stages.so"
python -B -m bitcost.review.service "$session/stages.so"
python -B -m bitcost.review.aggregate
```

## Coverage

* [Meter](meter.json) and [triples](meter_triples.json) account for all
  6,400 purchases. The script generates the sensor, Box–Muller noise
  and long goals separately. It regenerates both fixed schedules.
  Rebuilding the passive prefix of eight records and the 32 remaining
  records matched the combined archive without timing. A local check
  also matched the saved atomic rows. These comparisons cannot establish
  the chronology of the pause.
* The reader constructs D01 bytes directly and uses the existing
  independent integer interpreter in `aliases.review.reference`.
  A separate arithmetic implementation stores the last level and
  first difference, evaluating the integer code length by comparison
  against powers of two. All reference programs, delayed witnesses,
  label permutations, exact and reversed meter sentinels and 1,200
  reference refits match. The largest graph uses 13 cells and 71 nodes.
* [Deployment](deployment.json) and [triples deployment](deployment_triples.json)
  check 2,960 exports, 4,440 refits and 568,320 forecasts.
  They check each full assignment is balanced and the frozen 32-price
  stage reuses the 16-price graph. Rational normal equations on the exact
  binary64 inputs give the same hit decisions as the archives. The largest
  absolute forecast discrepancy is below 6e−14. Every retained search
  loss, constant fit and protected choice agrees. No overrun forfeited
  any fitted program. Pair error counts the symmetric difference between
  sets of equal-label channel pairs. On static laws pair fields carry
  no meaning.
* [Annealing](read_stages.json) independently reproduces all four saved
  stages on the first group, five laws, two caps and both dynamic
  hypotheses for the initial four buyers. All 80 runs, 20,971,520
  proposals and 10,240 retained snapshots match the source commitments
  and work counters. Other terminal searches, including the additional
  triples schedule, have retained-choice and bill checks only.
  [Committee](panel.json) replays all 448 adaptive banks and evaluates
  114,688 candidate probes. Both rankings, all forecast hashes, the
  672 constant actions and the reported counts match.
* [Aggregate](aggregate.json) checks the menu digest, all 240 scripts
  on 970 legal assignments, the triples acquisition, fitting and
  online charges. The offline menu search itself is outside the replay.
  All 37 methods, 24 source digests, censoring, costs, parameter and
  forecast agreements and 16,835 comparison adjustment match the report.
  The adjusted radius of 1.832 renders the paired inference inconclusive.
  The challenge and triples rules each score 1,024/1,024 on both changed
  laws with cold reconstruction at 32. The frozen challenge instead scores
  53 for Delta and 94 for Trend. This is a pilot ceiling on those
  realized goals at one cap.

## Challenge histories and conditional information

[Frontier](frontier.py) introduces anonymous classes in order of their
first member. Each next channel can join any non-full existing class
or open the next available name. A partial row on m channels, with
capacities c and u still-unused names, represents

    (36−m)! / (u! × product of cᵢ!)

full anonymous assignments. The unused names can be permuted freely.
An over-cap expansion only defers introduction of more channels.
All bought words touch already introduced channels. Filtering a row
on a decoded integer therefore inserts no assumption about the remaining
channels. Every supported continuation remains available. The reader
checks all observed masses, entropy, meter updates, support sizes,
commissioning and recovery. It verifies the selected inputs and structural
work identities on the buyer. The native mutation search that nominated
the entropy probes is outside the replay. Mutant and duplicate counts
are bounded and summed from reported values. The guard for an ambiguous
commissioning decision did not fire on these records.

The [service receipt](service.json) includes an evaluator-only diagnostic.
Condition additionally on the actual law, meter, exact integer answers
and the 128 goal words. Use the population model with a uniform balanced
assignment independent of meter, noise and goals. Each full anonymous
partition has the same number of labelings. Given fixed paid prices,
a deterministic buyer using public observations makes the same choices.
The noise likelihood then agrees on all partitions inducing the same
integer totals. In these histories every assigned integer was correct,
and all 36 channels were present by 16. This gives a uniform distribution
on the enumerated partitions within each conditioned history.

On a fixed goal, bit totals have the same parity as its length. Different
totals imply price gaps of at least 1.8. The .8 tolerance intervals are
disjoint. The maximum conditional expected hit fraction for any unrestricted
predictor given this extra information is exactly the sum of the largest
integer multiplicities over the goals divided by 128 times the number
of partitions. The receipt records the numerator, denominator and
mode-count vector digest. At 16, between 50 and 6,030 partitions remain.
The eight observed conditional optima average 13.699% for Delta and
13.903% for Trend. At 32 all 16 histories have singleton support.
The calculation concerns the indicated model and conditional cells.
It provides no population average, limit on a different buyer, or
deterministic bound on actual scores. A frozen graph with access to
later prices through refitting has a different information set.

## Operational comparison

The reader recomputes the conditional sets once per history, then the
public surrogate completions, representative choices and local swaps
at all four deadlines. It tracks the extra blocked expansion check
when a later request resumes. Separate cold and continuation counters
match the archives. All 400 calls agree on state commitments,
logical bytes, emitted programs, freshly calibrated prices, eligibility
and held grade hashes. The state hash covers the arrays, law, width,
integer totals and meter. The reported logical size additionally includes
the peak row count. The measured implementation retains its in-memory
objects. These sizes do not include allocator or interpreter overhead.

The recorded four-call CPU sums are 9.370 seconds carrying state and
18.568 seconds starting fresh. The 49.54% reduction exceeds 20% in all
eight group comparisons. The one-call difference is 6.50%. The checks
reconstruct recorded cost summaries, with no independent certification
of historical clocks or execution isolation. This is conventional
intermediate state. No learned retention was tested.
