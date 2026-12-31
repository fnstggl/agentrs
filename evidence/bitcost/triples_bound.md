# Separation, noise and remaining aliases

From the evidence root, using the package containing these files, run

```
python -B -m unittest bitcost.test_triples
python -B -m bitcost.triples
python -B -m bitcost.triples_bound
g++ -std=c++17 -O3 bitcost/triples_menu.cpp -o /tmp/bitcost-triples
python -B bitcost/make_triples.py /tmp/bitcost-triples > /tmp/triples_menu.json
cmp bitcost/triples_menu.json /tmp/triples_menu.json
```

The final generation command prints setup charges to stderr. The retained setup records 629,680 script trials and 58,623,261 synthetic blocks including failed trials and bucket construction. It counts generator execution separately from toolchain compilation. The exact scripts are the portable input. Reproduction of their search also depends on the C++ standard library's shuffle and the floating point build. Timings are machine dependent.

## Clean controls

The signed residual code length simplifies to 1+2 bit_length(|r|), including zero. Using one channel, values [6,4] cost 14 under Raw, 12 under Delta and 16 under Trend. With independent contexts they all cost 14. Histories [4,10] and [6,10] have equal readings after either prefix under each temporal law. Both end at 10. Appending [14] costs 5 versus 1 additional bits for Trend. The second delayed record is observable in a terminal total.

The exact script test reconstructs the 15, 37, 77, 140 and 216 possible assignments at successive representative counts, independently using the literal signed index. Both laws separate every pair of candidate assignments with their two responses. At five representatives the 216 assignments include any unrepresented sixth group. Relabeling fresh groups in order of appearance keeps this true by induction. The real balance constraint only removes candidates. At 16, however, only channels 0 through 18 have appeared on this schedule. Granting their exact memberships, let r be the residual sizes of the six groups. Exactly 17! divided by the product of r! and by the factorial of the number of untouched groups gives the count of balanced, unlabeled completions. Its minimum is 2,858,856. For a changed pair of channels, [6,4] assigned in that order detects whether their memberships agree. This ambiguity affects future responses and leaves a legal completion choice.

## Probability under independent meter noise

Fix any temporal installation. The guarantee is for an independent Gaussian population experiment, before execution limits. The same conclusion need not hold conditionally on particular pseudorandom keys. Only the temporal laws have this bound.

Orient all prices with the true sign for the analysis. A mistaken initial sign needs noise of magnitude at least 24. A mode error with correct sign requires the ramp minus empty noise difference to have magnitude at least 5. Compare subsequent choices with the deterministic sequence that would follow all correct decisions. For any of its 24 probes with bit count B, the clean count is among the candidates and 0 ≤ B ≤ H where H is 90 or 108. Its residual after the clipped scale estimate lies between

```
e_probe − e_empty
e_probe − (1−B/H) e_empty − (B/H) e_high
```

Here e denotes signed meter noise. Each endpoint has standard deviation at most √2 times .12. Smaller than .9 in absolute value guarantees correct nearest-price decoding, including at the minimum scale. The union bound over both endpoints of 24 probes is 48 erfc(.9/.24), under .00000546. This uses the first possible error on the true path, with no assumption that adaptive errors are independent.

For the final prescribed ridge head, the true path includes counts 0, 9, ramp, H, H, 0, H, H. Let b be their mean and D one plus their centered sum of squares. At goal count t the variance of the fitted reading is at most .12² times (1/8 + (t−b)²/D). Indeed the ridge covariance is bounded by noise variance times the inverse penalized information matrix. Adding more observations decreases this inverse in positive semidefinite order. The absolute slope-shrinkage bias in the prediction is at most .1 times the largest legal count divided by D, by centering the full sample. Errors on a whole interval of counts are bounded by the two endpoint errors because the fitted prediction and target are affine. Maximum counts are 216 for Delta and 262 for Trend, with its first record costing at most nine bits.

Combining the Gaussian tails in [the arithmetic check](triples_bound.json) bounds the chance of hitting **every** legal goal at 32 from below by .999988 for Delta and .999989 for Trend. This is a computationally specified conventional challenge. A clean construction alone would not establish performance under the actual sensor.
