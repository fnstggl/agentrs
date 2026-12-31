# Paid fits, search and farther restarts

Run from the evidence directory with one numerical thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest reserve.review.test_bench_search
python -B -m reserve.review.bench_check
python -B -m reserve.review.bench_ambiguity rival
python -B -m reserve.review.bench_search
python -B -m reserve.review.bench_deep
```

These commands print the contents of bench_full.json, bench_local_rival.json, bench_search.json and bench_deep.json after the tests. They extend the [earlier checks](bench_initial.md) to the rival, regular fits and longer searches for uniform, distinct, doubled, rival and mix. The Hall reader, all-session comparison and independent D01 proof apply to both sets. I recovered 2,000 regular and control grades and 1,200 longer grades, with zero eligibility failures. The peak longer path was 4.570 recorded CPU seconds. Clocks and resident memory are read from records. The verification does not authenticate either.

## Distinguishing a failure to search from a failure to identify

Use the displayed coding recovered from the idle opener. Let A be all nonidle admissions in a paid word. For an observed nonidle refusal j let P be all earlier admissions in that word. The cold structural objective charges twice the deficit |A| − rank(A), plus rank(P+j) − rank(P) per refusal up to the capacity cutoff, nine earlier admissions for Reserve and ten for Fill. Sum over paid words. Zero is equivalent to exact agreement. In one direction all admissions must be independent and each refusal must lie in the span of earlier admissions. At capacity this is automatic. In the other direction an exact run satisfies all these conditions. For the paid structural cases the actual source attains zero at both caps. The single-bench branch uses the bit error count directly.

I checked the objective of the reported first and selected choices and the active first choices with Hall admission. I reconstructed the term and contraction counts, move limits, search and pricing relationships and limits on the implied forecast entropy. The receipt field `singletons` counts successful fits of the default modulo assignment. It is not a count of all singleton solutions. I did not rerun randomized search, certify the ordering or completeness of the hidden banks, or recover each internal trace and discarded forecast from the aggregate counters.

For each positive-loss structural choice at 32 I tried replacing one edge with any unused edge, or exchanging any two classes. There are 504 replacements and 276 exchanges. I held the fitted law fixed. Reserve uses binary elimination. Fill keeps all occupied-bench subsets possible in a matching of a greedy basis. By matroid augmentation the basis suffices to decide each rank increment. I cross-checked both extremes against the independent Hall evaluator. For regular search 49 of 80 choices missed zero, 32 Reserve and 17 Fill. Of those failures 17 had all 780 neighbors worse, 26 tied the best neighbor, and six had improving moves. No single move closed the gap.

The longer search still missed zero in 36 of 80, 24 Reserve and 12 Fill. Ten were strict minima under these moves, 20 had ties without improvement and six could improve. Two improved to zero. On mix Reserve 388707 exchanging classes 1 and 2 restored the exact all-session behavior. On distinct Fill 388706 exchanging 2 and 4 fit all paid observations while still disagreeing on [2,2,8,8]. The all-session test uses the earlier [equivalence proof](hall.md). These local tests cannot exclude longer paths, effective joint moves or a better global search. A consistent explanation alone need not identify a response on new words.
