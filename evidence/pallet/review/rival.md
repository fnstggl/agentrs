# Contact reconstruction from the paid height trace

This is a conventional specialist. It consumes only a transcript, with no learned state. Its active policy calls the public simulator once per six-placement order. Each event commits the next word and paid prefix by digest, with a six-height forecast before that call.

## Calibration and conditioning

Subtract the display offset measured on the first block. Orders 3–13, one for each unknown type i, use

    [i@4, 0@2, i@0, 0@2, i@4, i@2]

in forward orientation. Call the first five readings m, g, r, h, l. Then the peak is m, left top g−4, right bottom g+m−r, right top h−g+(g+m−r)−4 and left bottom h+m−l. The contacts with the gauge are each over a single endpoint. At the fourth tick that endpoint is strictly above the old gauge because the new top exceeds its bottom by at least one. The fifth tick's new gauge dominates the other two sites left from the first tick. The solver also accepts any sixth command.

Only two center quantities per item remain, the top deficit from its peak and the bottom level. A deficit must be zero if both endpoints missed the peak. A bottom must be zero if both endpoints are positive. For each placement j with peak m_j and returned height y_j, use the known last covering placement h in each contacted column to write

    y_j − m_j = max(0, max over columns of y_h − deficit_h − bottom_j + mismatch_hj).

The zero follows from the required zero bottom. Thus recorded heights give exact local constraints even though individual surface heights are hidden. For Keyed, mismatch is XOR between binary outlet and inlet tags. If a contact's minimum contribution without a mismatch already equals the observed maximum, it cannot mismatch. If a positive maximum could come from only one predecessor type and requires its mismatch, the parity is one. Merge these forced relations and ground one remaining color to remove global interchange.

Tabulate each residual equality. Repeatedly multiply factors touching a minimum-product scope and sum out the chosen variable. The largest allowed intermediate has 262,144 cells. Counts use unsigned 64-bit integers, with at most 3^22 × 2^21 assignments after global color exchange. Reverse enumeration using the stored factors gives every supported assignment up to the listing limit. Larger sets use rejection-free draws with replacement using the conditional counts and floating-point uniforms. The solver declines an unsupported prefix or a separator over the cap. A flat exact fit takes an early exit, with no claim of hidden-profile uniqueness.

The Relief to Keyed mass ratio is p × 2^21 to q, where p counts compatible neutral profiles and q counts compatible profiles modulo global color interchange. The two laws have equal prior mass and each full permitted geometry has equal probability. When q=p the neutral solutions alone already cover the observable support. When p=0 all solutions must be keyed. The solver lists up to 768 in these cases, otherwise it approximates the relative allocation rounded to 768 slots, possibly dropping a rare law. No complete claim follows from that mixture.

## Equivalence, inquiry and choice

Every placement increases each covered column's height by at least one. A buried top's added mismatch at any later contact is at most one. Thus adding every older overlapping top into the displayed recurrence leaves the maximum unchanged. Each ordered pair of placements h,j contributes y_h plus a transfer number equal to the maximum of minus deficit minus incoming bottom plus mismatch over their shared columns. For a fresh two-command job the contribution before adding m_j is positive, since each top is at least three and each bottom at most two. Hence a two-placement job exposes that number. Single peaks and pair transfers characterize all jobs by induction. Reflection and translation reduce the overlap tests to 12² × (2+4+4) = 1,440 ordered pairs. Disjoint placements need only the peak. A disagreement can be exhibited by the first two commands of a legal order.

A positive `certified` field means all supported behaviors were enumerated and agree on this basis. Neither equality on a sample nor agreement on paid traces alone suffices. A fixture in the tests lowers a flat top center by one, or raises another type's bottom center by one. Each edit alone is invisible at every length. Together they reduce the second reading after commands 10,22 from eight to seven.

For acquisition, take at most 256 solutions, initially favoring the neutral law where feasible. From 16 onward emphasize remaining keyed alternatives if colors are disconnected. Score all 1,440 starts by reply entropy and extend a beam of up to 16 by all 120 commands per tick. The first peak is known. A short signature and final type are used to prune redundant continuations heuristically. When no separation appears, use seeded random orders. The opening and calibration forecasts are unconditional illustrative reference profiles with the known offset once available. They play no role in selecting those words.

For inference with distinct surviving behaviors, simulate 128 separate artificial jobs at each of lengths 12 and 16. Choose one profile maximizing average placement agreement with the retained bank across the jobs. The logged unrestricted majority is only a diagnostic on those simulations and that bank. Work records include factor entries, intermediate sizes, order rechecks, pair tests, model-placement counts, considered beam candidates, skipped duplicates and selected traces. They do not count CPU instructions.

## Independent fixture exercise

From the evidence directory on one numerical thread, with the cache directory available, run

    g++ -std=c++17 -O3 -march=native -fPIC -shared pallet/review/rival.cpp -o work/.cache/pallet/rival.so
    python -B -m unittest pallet.review.test_rival
    python -B -m pallet.review.rival_examples | cmp - pallet/review/rival_examples.json

The library override is PALLET_RIVAL_LIB. Timing goes to standard error and varies. The observed maxima in rival_cost.json are process CPU seconds per buyer and separate solve, plus Linux peak resident KiB for this exercise. They omit graph export and grading. These examples use a separate Python random stream and a direct exposed-column simulator. Mode 0 includes both display offsets. The fixed stress fixture uses arbitrary sixth placements, a seven-order parity script and a random suffix, with separate seeds from the active fixtures.

On seven active fixture groups at 16, one Relief and zero Keyed choices matched the generating behavior at all lengths. At 32 all seven of each matched with complete pair certificates. The slab and literal controls matched at both caps. On the separate 20 fixed stress groups all selected solutions reproduced paid heights but none of the two structural laws were recovered in full at either cap. These counts measure exact behavior. Placement accuracy requires separate grading. They establish neither worst-case recovery in 32 orders nor generalization to other laws.
