# Independent reconstruction of conditional references

Run from the evidence root with the project Python environment and GNU C++ on one core. The exact menu replay uses the same standard library shuffle and random generator conventions. The readers share the prior itinerary review's public framing, simple controls and grade checks, plus the common scalar and batched D01 interpreters. They import no detour simulator, buyer, compiler, inference or grade code.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d=$(mktemp -d)
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared detour/review/read_table.cpp -o "$d/score.so"
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared detour/review/read_adaptive.cpp -o "$d/menu.so"
python -B -m unittest detour.review.test_read
python -B -m detour.review.read_orders | cmp - detour/review/read_orders.json
python -B -m detour.review.read_orders --buyers rival | cmp - detour/review/read_active_orders.json
python -B -m detour.review.read_choices "$d/score.so" | cmp - detour/review/read_choices.json
python -B -m detour.review.read_choices "$d/score.so" --buyers rival | cmp - detour/review/read_choices_rival.json
python -B -m detour.review.read_deploy | cmp - detour/review/read_deploy.json
python -B -m detour.review.read_deploy --buyers rival | cmp - detour/review/read_base_rival.json
python -B -m detour.review.read_deploy --stage conditional --buyers isolate | cmp - detour/review/read_conditional_grade.json
python -B -m detour.review.read_deploy --stage challenge --buyers rival | cmp - detour/review/read_rival_grade.json
python -B -m detour.review.read_specialist "$d/score.so" | cmp - detour/review/read_specialist.json
python -B -m detour.review.read_adaptive "$d/menu.so" --export "$d/active.json" | cmp - detour/review/read_adaptive.json
python -B -m detour.review.read_service "$d/active.json" | cmp - detour/review/read_service.json
```

## Evidence, timing and programs

For each page the independent calculation maps all four starts through nine transitions on the 16 possible predecessor/cursor states. Initial state is five times the page start. The two base-four digits are then identical. Only the cursor is carried between pages. The edge test is applied once. In the synthetic merge test, two different starts reach record 2 and both next propose record 0. Return sends one to 3 and one to 0. Stay sends both to 0. The tests also check a wrong reset, control grammar, corrupted evidence and a missing gather fee.

All 160 measured tapes agree with the coupled generator, 5,120 pre-answer seals and 10,240 displayed destinations. A trial charges all 50 input values, two terminal results and one reset. The four schedules cost 271,360 moves. Goals are reused across schedules. Replacing only the true test changes 1,385 of 2,048 paired goal endpoints. Keeping the predecessor from a previous page in Return would change 386 endpoints. These diagnostic counts use each distinct goal once.

All 2,320 releases and 3,560 grades agree. The replay builds the typed D01 nodes, prices every gather, compares all page-boundary results, checks scalar examples, refits the offset at each deadline and checks both strata. The 87 offset ties choose the smaller value. No recorded cap failures occur. The largest build plus calibration time is 0.839 CPU seconds rounded up. Peak recorded footprint is 110,340 KiB.

## Conventional candidates

A finite transition table checks all baseline proposal vote digests, whole-program rankings, retained candidates and first ties. The measured runs tested 4,914,793 structural programs. Sharing the initial library table with Climb in verification leaves 3,604,073 proposals to recompute, plus direct controls. The literal destination wins the comparison among direct controls on 11 of 320 prefixes.

For the isolated specialist, a three-step forward and six-step inverse join on derangements recovers primary candidates. The second run of a counting order reveals the second-page advance modulo four. Undoing this advance in the first run gives the first-page index in its three-cycle. The reader counts every size-nine histogram consistent with those residues. It packs remaining multiplicities in four-bit digits and expands all incident alternatives, requiring exact paid agreement. Across the two budgets this checks 19,708 complete assignments and their support digests. All Return cases fall back to the verified Climb decision.

Stay supports at 16 have sizes 14,580, 573, 24, 252, 197, 1,200, 216 and 360. The lexical 256-candidate cap removes truth in three cases. None of the eight chosen programs is the true one then. Every support has size one at 32. These counts refer to the Stay grammar. Residues alone happen to identify the unordered histogram of each measured Stay case by 32. Repeated-pair fixtures show this need not hold in general.

## Adaptive ambiguity and service

The third purchase permits 13 possible structural response pairs after removing the display offset. Short models give a different pair. A directed page without self edges or two-cycles prevents rejection. The first test cannot be a self edge. Any later return to a predecessor would reverse a previous edge on the same page. On identity pages, even a rejected reference goes to the original record. Each surviving primary list therefore represents every backup list under both tests until general pages are allowed.

The independent native replay explicitly stores each nine-symbol list. It regenerates menus, ranks entropy, checks all 464 structural and 696 short forecasts and performs full support filtering. This covers 196,880 candidate orders and 81,811,728 simulated pair outcomes. The sample is used for acquisition. Every support at the four decision times fits in the saved bank on these tapes. The reader deliberately fails on an unmeasured case requiring truncation.

At 16 there are 39 singleton supports. Stay group 984805 has two compatible words. Its first tie choice happens to match truth. Order 17 separates the two words with raw pairs (1,3) and (2,0) and display offset 1. The words disagree on 85 permutation and 56 arbitrary goals. Under an ideal equal-weight prior on those two worlds and the same exogenous inputs, even free per-input predictions can be correct in expectation on at most 1 − 141/512 = 0.724609375 of these goals. This conditional statement assumes no seed or roster lookup. It does not estimate the fixed panel average. Every measured support is a singleton by order 17.

The service replay filters the verified support, compares the exact state bytes, checks middle and endpoint choices, charged time and every head. All 480 grades are perfect. The cache tests 31 additional orders across 120 updates, incremental filtering five. The measured CPU sums are 22.129 seconds for fresh, 7.788 for cache and 7.823 for incremental filtering. The final-only fresh service call totals 5.623 seconds. Acquisition is separate at 7.845 seconds for all 40 workloads. The largest cumulative service time is 1.802 seconds rounded up. These checks establish consistency of the recorded costs and results. Historical process isolation, actual chronology and clock readings cannot be certified retrospectively. There are eight development groups.
