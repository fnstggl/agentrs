# What even unlimited four-press experiments cannot identify

The [checker](ambiguity.py) uses no development cases. It counts all 256 starting loads and all press words by propagating exact multiplicities of paired machine states. The [receipt](ambiguity.json) records disagreements after each horizon and an explicit twelve-press witness per pair.

## Exact event for independent uniform plain motions

Let R₀ = {0}. Write Rₜ₊₁ for Rₜ together with all Pₓ(i) for i in Rₜ. This is a search backwards from the sampled position through the last presses. Under plain motion the reply after a word x₁…xₜ reads position Pₓ₁(Pₓ₂(…Pₓₜ(0))). The coding bit is already known. Trying all starting masks therefore identifies this index for every word of length at most four. Shorter words can be extended with arbitrary buttons.

In particular, for each i in R₃ take a suffix reaching it and prepend x. This gives all three Pₓ(i). No experiment uses a source-map entry outside R₃. Distinct full maps can remain even when the future behavior is already unique.

* With at most one index outside R₃, bijectivity determines the remaining entries.
* If R₄ equals R₃, the observed part is closed under all three maps. Unseen entries never affect any future answer.
* Otherwise let r = 8 − |R₃| ≥ 2. Choose an index i in R₄ outside R₃. Swap Pₓ(i) with a different unexposed entry of the same button. All short experiments remain identical. A four-press suffix reaching i, preceded by x, now gives different sources. Prepend seven more presses avoiding x. These are common bijections and preserve the difference at exactly twelve. Some starting mask distinguishes the two sources.

Thus uncertainty about **behavior at length twelve** remains exactly in the third case, even when the true law is supplied as plain.

For a current reached set of size d with maps already exposed on s indices, the next frontier has size f = d − s. For each button its image is a uniform f-subset of 8−s unused outputs. Exactly f of those available outputs belong to the reached set, since all s previous images are there. All 8−d unseen outputs are available for every button. Conditional on the fully exposed history, the three unexposed map completions are independent. The count of ways they introduce exactly k new indices is

    choose(8−d, k) × Σ(j=0…k) (−1)^(k−j) choose(k, j) choose(f+j, f)^3.

Choose the new indices and apply inclusion-exclusion to require all of them. Divide by choose(8−s, f)^3. Start at (s,d) = (0,1), advance to (d,d+k), and repeat four times. The final pair has sizes |R₃| and |R₄|. The exact ambiguity probability is **88,519 / 2,150,400**, approximately **4.1164%**.

This probability concerns the existence of some distinguishing journey. It is much larger than a guaranteed error rate on uniform journeys. A conservative lower bound uses just one four-press suffix per newly reached index. For any preceding button x its unknown image is uniform among the r remaining output positions, even if the other two maps are given. On a random load let J be the number of marked positions among these r. The best predictor's conditional error is min(J,r−J)/r, averaged with J binomial(r,1/2). The suffix probability is at least (|R₄|−|R₃|)/81. This gives a lower bound at press five, hence on any error in the full journey. For the last press require that the seven earlier actions avoid x, multiplying by (2/3)^7. This preserves r distinct equiprobable positions, now permuted by the known maps. The resulting lower bounds on the plain law are 5,119,423 / 21,946,982,400 for a journey error and 5,119,423 / 374,984,769,600 for last-press error. They are loose distributional bounds on the stated law. They do not bound the realized accuracy of any particular development sample.

## Explicit ambiguities within and between mechanisms

Use index order 0 through 7. Button 0 maps i to i+1 modulo eight. Button 2 is the identity. The gated variants reverse button 1 when a latch toggled by button 2 is set, or when old mark 0 is set. Coding is ordinary.

For the three cross-law pairs let button 1 cycle 4→5→6→4, fixing all other positions. Its reversal only affects those positions. Reaching the sample position requires four more presses, so the short interface cannot see it. Load 32 followed by 210000222222 separates the memory mechanism from both others. Load 33 followed by 100002222222 separates the load gate from plain motion.

For three within-law pairs let button 1 instead cycle 0→1→2→0. Swap the images of indices 5 and 6 in button 0 for the second member of each pair. Every four-press experiment agrees. Twelve zeros on load 16 expose the change in all three cases.

Across all 136,048,896 journeys, the final disagreements range from 8,832,128 to 19,370,297 by pair. These fixtures were deliberately constructed. Their disagreement frequencies are not prevalence estimates.

Run `python -B -m shuttle.ambiguity | cmp - shuttle/ambiguity.json` from the evidence directory.
