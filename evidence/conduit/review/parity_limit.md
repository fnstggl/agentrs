# What a single quadratic threshold can express

This is a population bound for the first proposal grammar on the five-layer mechanism. It applies to ideal structure selection, arbitrary real gains and all singletons. The sparse bound counts distinct nonzero quadratic monomials after collecting duplicates. It is valid even if they are chosen with the correct wiring in hand.

| Score class | Through minimum error | Staged minimum error |
|---|---:|---:|
| All quadratic terms | 0.250758% | 0.235086% |
| At most 24 pair terms | 3.498701% | 3.280033% |

These lower bounds concern expected errors on the registered fresh law. They preclude exact representation, but leave the 95% quality target open. Observed quality below these upper limits can still reflect the prior, acquisition, estimation, quantization or optimization. The bound cannot identify which one. A finite panel can exceed the population limit. The calculation uses no actual pilot draws or additional purchases.

## Reduction to 30 fresh bits

A signed literal is affine in its input. An equality of two signed literals scored as ±1 is their product. After a fixed display flip and threshold, this gives a sign polynomial of degree at most two. A consistent tie convention can be made strict by an arbitrarily small bias shift on the finite domain.

Through depends on 30 current bits. Staged on a noninitial tick depends on 12 previous and 18 current bits. On an independent transition condition on the remaining 30 irrelevant bits, leaving 30 independent uniform active coordinates. On a copied transition identify the previous and current coordinates, also leaving 30 independent uniform bits. The substitution preserves the degree and cannot increase the number of pairs. The marginal frame stays uniform even across longer runs of copies. At reset Through still has its uniform frame, while Staged may be exactly correct by gating. Thus the Staged lower bound is multiplied by 15/16. The argument allows separate coefficients on each conditional event and assumes no other state or routing.

## An eight-input obstruction and its mass

Use canonical edge order. The following independent block choices describe one eight-corner test in Through.

* The first twelve bits are 65 or 129.
* The next six bits are 26 or 53.
* The final twelve bits are the first masks in increasing order whose backward reach sets are respectively track masks 2 and 5.

The assembled 30-bit words, Staged equivalents and labels are in `parity_limit.json`. The delivery label is one exactly on even parity of the three choices. Every input literal is a function of one choice at most. Every quadratic score term therefore ignores at least one choice. Its alternating sum on the eight corners is zero. Correct strict classification on all eight would instead give a strictly positive signed sum. At least one error is unavoidable.

The script also checks 24 weighted copies of this argument across different blocks. It enumerates all 4,096 prefix masks and all 4,096 suffix masks and groups them by the forward or backward set of available tracks. For each certificate and each of its two reach sets per side, sample a representative uniformly from that bucket and use it across the whole cube. Alternation holds for every realization. The sum of the eight conditional error fractions is at least one. Charge that inequality by the row weight. The script checks that the total charge at every triple of reach set, central mask and backward reach set is no larger than its number of physical words. This proves at least 2,692,494 errors out of 2³⁰. The finite packing was found with a linear program. No optimizer or numerical tolerances enter its verification.

## Stronger bound with 24 pair terms

Replace the first and last layers by their six binary endpoint indicators, each the OR of two disjoint contacts. Keep the 18 internal contacts. A 24-bit compressed word with h active endpoints has capacity 3^h, its number of original words. To realize a random representative, sample for each endpoint an independent nonempty two-bit pattern, uniformly from 01, 10 and 11. Use the same pattern whenever that endpoint is active across an entire test. Inactive endpoints have both physical bits zero.

Consider a rectangle of compressed words x, x XOR A, x XOR B, x XOR A XOR B. The flip sets A and B are disjoint. Search for rectangles where the two diagonal labels agree and are opposite to the other two labels. Subtract the sum of the two off-diagonal scores from the sum of the diagonal scores. Constants, singletons and terms missing either flip set cancel. A crossing pair with coefficient w contributes

```
w · (bit_i(x) − bit_i(x XOR A)) · (bit_j(x) − bit_j(x XOR B))
```

in zero-one coordinates with i on A and j on B. For all four strict decisions to be correct, at least one nonzero crossing term must contribute in the required direction. This determines which sign of w can help from the diagonal label and the two anchor bits. If the pair has r endpoint members, both physical differences survive the random representative with probability (2/3)^r. A pair inside one endpoint can never cross. A union bound over all 24 original terms therefore bounds the fraction of realizations on which any term can help.

The C++ checker constructs a packing with integer rectangle charges. For each corner it deducts that charge from its capacity. It checks every accepted alternating label again using a separate scalar reach calculation and verifies the crossing signs. An oriented compressed pair may accumulate at most 1,200,000 times (3/2)^r charge. Hence each fixed physical signed pair can cover at most 1,200,000 in expectation. Equivalently the checker sorts all upper charges by physical pair, rounding up. Across all 24 terms this removes at most 28,800,000 from 66,367,020. The residual 37,567,020 must be paid by errors. Since every physical word is sampled uniformly within its compressed corner, the total corner charge at each compressed word being within capacity suffices. A word's simultaneous use in different tests cannot evade this accounting.

The search first uses two-bit flips on each side and then adds deterministic proposals with three bits on one side. The ordering, extra proposals and charge cap are choices for producing a stronger valid certificate. No claim of packing optimality is needed.

## Independent sanity check

A separate exact dynamic program counts 680,226,255 successful words out of 2³⁰. Always predicting delivery yields 63.3510%. A threshold of at least 14 active contacts gives 807,584,498 hits, or 75.2122%, and is optimal among predictors using only that count under uniform inputs. The count uses the 30 relevant coordinates. For Staged on independent transitions this benchmark requires the correct time assignment. It is a representation check, with no inference credit.

From the evidence directory, use assertions enabled and a single thread.

```sh
python -B -m conduit.review.parity_limit
g++ -std=c++17 -O3 -march=native conduit/review/rectangle_limit.cpp -o /tmp/rectangle_limit
/tmp/rectangle_limit
python -B -m unittest conduit.review.test_parity_limit
```

Compare the two outputs to `parity_limit.json` and `rectangle_limit.json`. The compiled packing takes around half a minute on the development CPU and keeps about 34 MiB of arrays. The Python tests exercise the direct witnesses, malformed packings, and receipt identities. Rerun the compiled checker to validate the sparse packing itself.
