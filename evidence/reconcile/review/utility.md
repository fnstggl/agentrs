# Replaying paid exchange rewards

The [reader](utility.py) checks the [forced exchange experiment](../value.md) from regenerated practice, forced and values caches. Build the [draw helper](utility.cpp) and run these commands from the evidence directory.

```sh
export RECONCILE_UTILITY_LIB="$PWD/reconcile/.cache/libutility.so"
c++ -std=c++17 -O3 -fPIC -shared reconcile/review/utility.cpp -o "$RECONCILE_UTILITY_LIB"
python -B -m unittest reconcile.review.test_utility
python -B -m reconcile.review.utility reconcile/.cache | cmp - reconcile/review/utility.json
```

## Evidence and eligibility

The reader takes the initial practice pivots from the committed 500 blocks. It verifies their proposed law from observed channel frequencies and checks permutation validity. It replays every practice acquisition and forced pool with the public initial MT19937 state, independent rejection draws, reset events, substitutions, sensor outputs and coded labels. The first 16 purchases supply the original evidence. The independent first future pool supplies 30 ordinary outcomes. Each investigation with proposals obtains 15 more complete public pools with 32 replies each. Both fixtures are paid every time.

A linked channel of observed frequency numerator c has density numerator 2c + 48 × hit on denominator 80. An unrelated channel has numerator 5c. The reader changes exactly two factors for each proposed exchange. A paid link contributes the log of the new to old linked density ratio. A paid mismatch contributes zero. An unresolved report uses the ratio of sums of linked and unrelated densities. The reader compares these increments and conflict masses to a second calculation preserving the published binary64 evaluation order, checks every proposal, stable tie, cutoff and six-entry cap, and reproduces the pre-feedback commitments.

## Paired measurements

For both affected sites compute old and alternative products of c + 24 × hit. For share m, weight these products by 32−m and m. Divide their sum by 32 times the product of the two c values. Take the logarithm, multiply by 400 and round once. Add each unaffected site's rounded contribution and compare with 3,299. Share zero separately uses the exact unmodified likelihood decision. The [tests](test_utility.py) enumerate all hit histograms to check the unmodified integer scales. The audit also counts decision differences against the unrounded common-denominator mixture.

Each curve uses all 480 future inputs, with 30 from the original future pool followed by the 450 additional paid outcomes. The reader compares packed predictions and disagreements, applies the certified coding, and computes the paired changes in correctness against the zero-share decision. For the control it rotates the entire response sequence by one, including across pool boundaries. The first and last retained exchanges for each law and slot type receive a separate check at all 33 settings with the shared D01 compiler and VM. Every learning prefix is reconstructed in the original order and compared byte for byte with the features and both response matrices actually loaded.

## Audit results

* The [receipt](utility.json) covers 20,000 original and 20,520 additional public pools, 70,018,560 numeric entries and 1,136,640 adjudications including calibration. Of 10,000 investigations, 1,368 had a qualifying exchange. All others remain in sequence. Of 719,928 candidate exchanges, 2,969 qualified and 2,776 were retained. Equivalent density arithmetic changed no eligible rankings. The threshold by itself covers all nonzero rounded fixed-rule shares. The subsequent cap omitted 193 qualifying moves, 75 with a positive rounded fixed-rule share before considering conflicting edits.
* All 43,971,840 forced decisions and both reward curves per move passed. Across 14 sampled exchanges, the 462 graph settings matched all 221,760 corresponding decisions. The integer and unrounded mixtures differed on 77 decisions, 76 range and one peak. The measured integer decisions determine the rewards.
* The learning prefixes had 0, 21, 283 and 2,776 exchange curves. Peak accounts for 2,430 of the final curves. The kernel counts proposal rows. Several proposals may share a pivot and all 480 labels, so the denominator and shrinkage operate in units of proposals. A positive gain at some share occurred for 1,788 proposals with matched labels and 2,245 with shifted labels. Searching multiple correlated shares and retaining any positive excursion does not measure generalization.

This check accepts the recorded initial EM pivots. It does not independently repeat their search trajectories, materialize every graph, certify historical timing or prove isolation. It checks the data used to estimate utility. Forecast selection and development outcomes are separate.
