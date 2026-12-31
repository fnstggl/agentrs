# Independent check of interval support

The [reader](support_check.py) consumes only the acquisition and fit records. It reuses the [arithmetic enumeration](arithmetic.py) and [scalar simulator](intervention.py) from the fixed-probe review. It imports no native solver, optimizer or source generator. From the evidence directory, with the archive extracted, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest intervals.review.test_support_check
python -B -m intervals.review.support_check intervals/.cache/public | cmp - intervals/review/support_check.json
```

## Independent counting rule

The 3,840 ordered descriptions yield 1,020 arithmetic classes by exact equality on the 4,897-row support-three grid. The [fixed-probe argument](intervention.md) establishes why this suffices. For each orientation separately, index payload pairs by the first tick of every log, where the unsigned difference d equals P−Q. Then apply the following necessary and exact checks.

1. With known previous totals a,b, the residual d−P+Q lies in {0,a,−b,a−b}. If the retained contributions are unique, they determine the new totals. Whenever an old total is nonzero they also force the corresponding trigger inequality. Intersect the possible arithmetic classes for each law. At an ambiguous common offset the filter stops processing that log and resumes at reset. No valid pair is lost.
2. For each surviving G, run forward over the **entire** prefix, including every skipped tick. The first total follows from G,P and the old state. The observed difference now forces the second total to be A−d. It must equal Q or Q+b. If b is nonzero this fixes a strict inequality or its complement on H, comparing against updated A for Cascade and previous A for Feedback. Intersect these masks over every tick and reset. Every remaining H realizes the entire trace by induction, and every consistent H survives. No branch or count limit is used.

Each signed arithmetic assignment receives the product of the four ordered multiplicities. The reader enumerates both Feedback orientations and checks exact swapped counterparts with identical mass before folding to the positive orientation. With M = 3,840⁴, a raw column-zero match contributes 2M and each alternative route M/5. A raw match counts once in the ordered tally. Every measured prefix has at least one nonzero reply. The reader stops on all-zero evidence because its unresolved sign would need separate treatment.

## What matched

The [receipt](support_check.json) covers 480 deadlines on 240 tapes and 240 additional active prefixes at 8, 12 and 24. The earlier active bank at 16 also appears in the fit receipts. Across 1,344 receipt instances, all signs, ordered counts, canonical cardinalities, masses, normalized shortlist weights and 3,245 listed program replays matched. All 480 expanded supports were complete. Twenty-six shorter receipt instances omitted compatible classes, including repeated records for the same prefix. Seventeen active controls at eight retained a structural explanation as well as a raw signal. Extending a prefix never introduced a new compatible assignment or changed its prior mass. The digest binds each prefix identifier, input-response hash and unfolded signed assignment list to its recomputed masses.

## Counterfactual separation

The only active structural prefixes with multiple canonical solutions at the two deadlines are Cascade groups 2 and 10. Within each set only H varies. After 16 purchases there are 40 and 13 alternatives respectively. After 32 each has four. The two additional logs in the receipt are **post hoc symbolic probes** built from the compatible arithmetic at 16. Both begin with (−1,−1,−2,0,−1,−3), giving A = −1 and nonzero B in both groups. Subsequent rows were chosen by scanning the legal input grid for splits of still-equal output histories, with a preference for retaining nonzero B and moderately negative A.

Direct execution of the two common logs gives 40 and 13 distinct response pairs, separating every alternative within each set. The four-member subsets at 32 are also separated. This establishes an upper bound of two additional reset requests for these particular 16-prefix supports, equivalent to 96 settings, 32 input tokens and 16 replies. Such probes could fit after 16. At 32 they are only a functional distinction beyond the exhausted budget. No additional answers were acquired or used for any measured decision.

This check establishes consistency of the single-device prior and support on the supplied tapes. It does not independently assess buyer compliance, rankings, graph delivery, future scores, historical timing or uncertainty outside the stated grammar.
