# Independent reading of the itinerary development records

Run from the evidence root with one CPU thread and the project Python environment. The independent join can take about two minutes. It fails on excess support or comparison width, without reporting truncated counts.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=$(mktemp -d)
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared itinerary/review/read_walk.cpp -o "$d/score.so"
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared itinerary/review/read_join.cpp -o "$d/bridge.so"
python -B -m unittest itinerary.review.test_read
python -B -m itinerary.review.read_buy | cmp - itinerary/review/read_buy.json
python -B -m itinerary.review.read_search "$d/score.so" | cmp - itinerary/review/read_search.json
python -B -m itinerary.review.read_grades | cmp - itinerary/review/read_grades.json
python -B -m itinerary.review.read_grades --stages challenge | cmp - itinerary/review/read_challenge.json
python -B -m itinerary.review.read_join "$d/bridge.so" --export "$d/support.json" | cmp - itinerary/review/read_join.json
python -B -m itinerary.review.read_service "$d/support.json" | cmp - itinerary/review/read_service.json
```

## Data, calibration and controls

The reader regenerates all 120 measured tapes, fields, seals and replies from the declared distributions. Every pair of starts differs by one in both roots before the workflow. It composes all four possible page outputs before applying the starting records. All labels, common inputs by group and timing flags agree. The 3,840 purchases cost 203,520 moves, charging 192,000 input values, 7,680 terminal replies and one reset per purchase. The extra generation for integrity uses no additional evidence.

On Plain every structural case has a one-letter alternative consistent with both deadlines. Across the 16 cases there are 497 alternatives at 16 and 248 at 32. Each differs behaviorally from its associated source. Set the first page to identity, then let only the replaced field add one modulo four and all others be identity. The two walks differ by one at the end. Changing only handoff is also compatible in 12 cases at 16 and eight at 32. A constant first page followed by identity separates this pair. Neither simple change survives on Permute or Isolate. These are comparisons against each source. Distinct alternatives may agree with one another. The tests include identities on permutations alone and a global identity on all four-record maps.

The reader packs a pair of starts in one nibble, tabulates its image under each possible column, and checks every score digest, retained candidate, stable tie and choice. It scored 2,082,256 word proposals, sharing the initial library computation with Climb in the replay. The original searches counted 3,065,296 including repeated libraries. The expanded control adds the literal zero followed by an offset. It replaces a winner once in 960 decisions and loses all eight paid ties.

## Full Isolate support

The pulse fixes handoff and openings fix offset. For the remaining 13 paid pairs at 16, encode each ordered distinct pair as a digit in base 12. Enumerate the forward nine symbols, bucket by the first six digits, and store the other seven along with the word number. Enumerate the inverse suffixes and compare the remaining digits in each matching bucket. Every held-out trial within a longer paid prefix can then filter the exact set at 16. The independent reader shares indices for identical input pages and eight groups yield 24 distinct residual targets. It verifies the reverse order of the original bridge checks, candidate weights, synthetic vote selection, separations, rerun parity and every released support. It bounds the original collision comparisons and checks declared work, without reconstructing its internal hashing or bucket order.

All 80 main and 80 intermediate supports agree. The structural support is a singleton in six of 16 cases at 16, and all 16 by order 20. The ten ambiguous structural supports have legal behavioral witnesses. At 16 the selected program is exactly the true one in 12 cases and gets 3,311 of 4,096 fresh destinations. Refitting only the offset leaves these results unchanged. The fresh 32 selection recovers the true program in every structural case. Direct laws deploy correctly throughout, including ambiguous supports. The reported distinction counts remain lower bounds wherever finite probes leave candidates tied.

## Execution and operational limits

A separate D01 encoding is checked byte for byte. The shared integer and scalar interpreters check actual outputs on paid and fresh pages against the independent arithmetic, including intermediate page boundaries. Fresh counts by stratum, the pre-offset digest and calibrated output bytes, first ties, costs, and eligibility agree across 2,680 releases and 4,080 grades. Calibration uses only the paid prefix. No release missed its recorded cap.

The service reader checks 480 further grades with independent cache serialization, filtering, lookup counts, rolling state and timing sums. All schedules agree on outputs and quality. The largest recorded cumulative time is 3.25811 CPU seconds. Across 40 sequences the prices sum to 105.082 seconds for rebuilding, 27.454 for the fixed cache and 27.252 for incremental filtering. Incremental filtering reduces lookups from 1,458,964 to 538,564 but saves only 0.73 percent of cumulative CPU compared with the fixed cache. Both peak at 34,509 retained bytes. The recorded final-only comparator uses the last fresh service call including serialization and a fresh head, totaling 26.698 seconds. The original 32-order build plus original head totals 26.702 seconds.

Timing is an arithmetic check on archived measurements. The encoding fee is recoverable only as a difference from the original full build. Historical execution order, process isolation and individual time measurements have no independent attestation. These are eight reused development groups.
