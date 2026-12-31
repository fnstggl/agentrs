# Independent readback of the assembly pilot

This development check uses the public pilot archives. The host, head and integer interpreter were implemented from the rules before viewing deployment bytes. Pilot decision arithmetic reads the recorded words and replies. No new purchases are made. Use one thread from the evidence root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest joints.review.test_setting joints.review.test_structure
for unit in history policy bank selection witness grades totals
do
    python -B -m "joints.review.joint_${unit}"
done
```

Each command after the tests prints the corresponding JSON receipt. To check one buyer's stored decisions or grades, append e.g. `joints info` to `joint_selection` or `joint_grades`. The binary64 rank digests depend on NumPy's arithmetic order. Separate comparisons allow absolute differences below 1e−12.

## Scope

* `joint_history` checks all 5,120 replies using independent bit sets and strict threshold comparisons. It checks bills, forecast prefix commitments, common random draws, four setup and replay series, goal generation and displayed prices. The first divergence of paired Mesh and Stop replies occurs at purchases 3–10. None of the 2,048 initial group goals needed replacement. The tests include forced exclusions.
* `joint_policy` checks both fixed schedules, all three buyers' chosen forecasts and all 552,960 Info scores. Independent integer likelihoods give a maximum Info discrepancy below 2.7e−15. A second calculation follows the recorded floating point order for the binary commitments.
* `joint_bank` independently recovers 5,634 distinct predicates from 17,544 probes, including all 3,072 selected menu positions. It checks the purchased indices, prefix posteriors, forecasts and reported work formula. Six searches report 659 candidates left outside refinement in total. The largest logged gap is 0.0001131 rounded upward. This check does not reconstruct the spectral bounds or certify the winner against those candidates.
* `joint_selection` checks 320 prefixes. For every catalog entry it derives the posterior from integer counts, then evaluates expected loss using the first two moments of the integrated mean and its cross moment with the entry's truth bit. All 677,120 MAP and Project values, 13-place selections and binary commitments agree. For Challenge it verifies the chosen and in-prior traces and heads, posterior, work identities and risk ordering. The separate native optimization is outside this check.
* `joint_grades` verifies all 1,600 stored graph decisions, 2,400 fitted heads and 614,400 held applications. Both 16 and frozen 32 use the exact same graph bytes. The latter receives a new count-based head. Rational head and squared-loss calculations differ from stored results by at most 4.45e−16. Per-law `structure` counts matches of all 256 held clean bits. Its scope is limited to those goals. Array order is 16, frozen 32, cold 32.
* `joint_totals` checks the report against grade and cost records. All 800 refits changed coefficients. The family of 1,100 paired contrasts over eight groups has simultaneous radius 1.63493. Every interval spans [−1,1]. Clocks and memory are reconciled from recorded fields only. Setup totals are separate from case-level sums, which include replay and judging.
* `joint_witness` uses the reference emitter to recover bytes for digest-only records. It independently validates all 1,056 changed catalogs, the clamp control and work counts. The legal conflict word [0,5,9,17] clamps mounts zero and two to opposite bits. A Mesh relation used twice against mount one forces them equal. Every Stop rule instead leaves at least one admissible value of mount one. The known-price upper limit uses privileged rates and describes a mathematical benchmark outside the fitted deployment.

## Why the byte check extends beyond the observed inputs

The standalone interpreter checks canonical bytes, integer ranges, data types, lookup limits and delayed writes. The transition checker starts every cell at one. It verifies that each cell's write depends on its own old value and at most the current token. On all 68 legal tokens plus the terminal pad, it evaluates each update for both old bits. Each result equals the conjunction of the previous bit and acceptance of that token under the cell's assignment. Numbering reverses the four coordinates between the independent host and the VM. Induction gives exactly the remaining simultaneous settings after every prefix. A separate pass checks the token-independent pre-write output against disjunction for all 65,536 states, sharing this result only for structurally identical terminal expressions including literals. This proves behavior for every allowed word for the checked bytes. The proof concerns the declared relation at each deployment. It does not establish that a chosen relation equals the hidden one.

The full reader used about 50 single-thread CPU seconds here. These diagnostic costs are separate from the measured study.
