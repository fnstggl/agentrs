# Deployment audit of the proposal intervention

These are development readbacks. The source, [equivalence proof](hall.md), record and D01 readers are shared with the earlier independent checks. I used the 42 proposal and 42 corresponding grade archives, existing six schedules, the conventional and starting graphs, goal records, the parameter ledger and local frozen numerical arrays. The archive and VM checks do not load the proposal solver, training implementation or grading code.

From the evidence directory, after the existing procedure has produced the frozen weights, reproduce guided_read.json with the following commands. Keep the helper outside published artifacts.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared reserve/review/guided_decisions.cpp -o work/.cache/reserve_decisions.so
python -B -m unittest reserve.review.test_guided_read
python -B -m reserve.review.guided_read --frozen work/.cache/reserve/frozen
```

Use RESERVE_DECISIONS to point to a different build path. Omitting --frozen runs the public portion alone. That verifies model digests against the public ledger, all standard choices, the independent random control and the binding of every reported alternative to a minimum-deficit member. It cannot recompute learned pair values or their alternative rankings. The supplied receipt includes those checks using the local arrays. Exact floating-point digest reproduction depends on the numerical backend.

## From bank to deployed program

I checked the bank format, first-seen name codes, distinctness, ordering, cap and prices for each fit. The separate C++ reader uses binary linear independence for Reserve and an augmenting-path bipartite matcher for the other two cases. Each graph runs against every paid word. A second state adds only observed admissions and charges the [rank objective](bench_search.md) on their independent basis, with direct error for the single-bench case. I compared literal decisions for first and selected members with the earlier Hall reader.

I regenerated the 192 proxy sessions from the declared algorithmic stream, separate from the scored goals. Every retained entry contributes to the prediction mean with weight proportional to exp(−1.8 times its excess deficit). I summed expected disagreement in frame order and compared only minimum-deficit candidates, preserving the 1e−10 improvement threshold and public-assignment priority. A separate test computes this risk directly with pairwise Hamming distances. I rebuilt the guide from the 16 or 32 paid sessions with integer counts and single-precision model arithmetic in the specified order, checked the logits and centered guide byte commitments, and repeated the affinity ranking among tied deficit minimizers. This includes the diagnostic alternative logged even where only the standard choice was deployed.

I bound the selected members to the actual serialized graphs. The D01 checker independently proves transitions and replays the paid and scored sessions, heads, eligibility, prediction hashes, errors and exact all-session equivalence. The 32 refit uses the identical program as the 16 freeze. The cold 32 has its own full proposal record. I compared every disabled main choice with the earlier contraction byte string and search counts. The zero arm uses the local checkpoint. Real, flat and fresh have identical prior and guide digests on the same evidence.

## Reading the receipt

Each buyer summary lists the score and counts of exact behavior and paid consistency in the order 16 freeze, 32 head refit, 32 cold. The start entry repeats its ordinary 32 value in the last position. The paired section measures correct-bit changes relative to the original flat proposal with ordinary selection. Positive is better. The eight by_history entries each sum over the six fixed schedules. Each mode and cap has forty-eight paired structural results per policy, all derived from just eight groups. There is no independence or confidence claim for the six repeated uses of each source. Ledger entries for work sum by solver call. Compilation and grade costs are separate and each deployed path includes the originating fit.

## Findings and limits

All 3,360 calls passed, including 78,506 retained entries and 480 flat main programs identical to the earlier conventional solver. I checked 4,320 deployed graphs and 6,480 grades. No path was disqualified. Peak recorded fit plus compilation CPU was 2.150 seconds rounded upward. Seven internal singleton caps were reached across the repeated runs. No fallback was used. Search counters and eligibility are checked from records and rank term counts. I did not replay annealing, establish bank completeness, reproduce every internal random draw, or authenticate measured clocks.

| Structural policy | Real 16 | Flat 16 | Real cold 32 | Flat cold 32 | Fresh cold 32 |
|---|---:|---:|---:|---:|---:|
| Reserve | .926629 | .923950 | .939351 | .934672 | .949653 |
| Fill | .907871 | .904032 | .966648 | .967509 | .971788 |

The real proposal changes 16 scores by 395 and 566 additional correct decisions on 147,456 decisions per policy. Fifteen of 48 Reserve and 28 of 48 Fill freezes fit their full 16-session tape. None matched the true all-session behavior, and none fit all 32 purchases with the frozen graph. Fresh spends more work and uses a different influence schedule. Its comparison cannot separate those two effects. None of these numbers establishes a general advantage.

Run `python -B -m reserve.review.guided_controls` to inspect two potential confounds. Across 2,160 frozen paths the head and the predicted held bits were unchanged after recalibration. In the 192 Route calls with a second ranking, all 1,240 retained members use a single bench, so every learned affinity is zero. The alternative always chooses index zero and differs from the main choice 20 times. Route performance differences on this control come from the tie convention.
