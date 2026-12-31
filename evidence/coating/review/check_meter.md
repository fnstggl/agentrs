# Independent coating feasibility check

Run from the evidence directory with Python 3.10 or later. The reader uses only the standard library. It imports no host, compiler, D01 runtime, search or archive code. Replay took about two CPU seconds.

```
python -B -m unittest coating.review.test_check_meter
python -B -m coating.review.check_meter | cmp - coating/review/check_meter.json
```

## What reproduced

The reader recreated the entire preflight record byte for byte. It regenerated the draws, the independent and walk goals, all 280 purchases including repeats, prices, correlation arrays, and the 5,120 goal replies. A separate emitter shifts full sets of points into position and extracts consecutive four-bit pieces. The resulting 40 canonical D01 programs match their digests. An independent interpreter checked all 51,810 prefix counts on the main lines against whole-board set updates. Its supported instructions cover the emitted subset. Extra tests exercise wrapping, reset, delayed reads after a write, malformed graphs, overflow, stale saturation and exact fitting on singular data. The measurement interface must still validate token bounds. A pure mass graph itself ignores the token value.

| Law | Nodes | Registers | Table entries | Static charge | Max bytes |
|---|---:|---:|---:|---:|---:|
| Keep and Flip | 5 | 1 | 0 | 5 | 100 |
| Offset | 10 | 2 | 0 | 10 | 176 |
| Single | 128 | 16 | 5,376 | 5,504 | 15,927 |
| Double | 256 | 32 | 13,824 | 14,080 | 38,415 |

Double uses every permitted node and register. The longest table has 256 entries. Each address is 16 times a previous four-bit layer plus the incoming four-bit piece. The second layer receives only pixels already present in the old first layer. By induction the stored layers represent at least one and at least two impressions, respectively. The terminal expression counts the updated layers, and every delayed store becomes visible at the following step. All count arithmetic stays in range. The emitted graph contains the translated stamp data and the manually supplied layer updates. Portability here concerns canonical integer operations and state confined to one request. It does not imply learning the operator.

## Identifiability with access to all legal requests

Write f_A(m) = floor((Am+4)/8). For any listed scale f_A strictly increases on nonnegative integers. The sign is revealed by the first reading. On [0], [0,0], [0,0,0] the mass controls give three distinct magnitudes, Double gives two with the last repeated, and Single and Offset give one. In the latter branch [0,1,0,1,0,1] yields a magnitude of at least 116 for Offset and at most 110 for Single. For all laws except Single, magnitude increments from mass 17 to 34 identify A because the 15 possible increments are distinct. Offset can use [0,1]. The first reading then identifies B.

For Single write C(v) for the overlap of the stamp and its shift by v. The pair mass is 17 + d(v), with d(v) = 17 − C(v). The 64 overlaps sum to 17² by counting ordered pixel pairs, so the increments d sum to 799. If two scales A < A′ produce equal measured increments after baseline cancellation, exhaustive arithmetic over all 105 ordered scale pairs and d,d′ in 0 through 17 gives 884 equalities. Each requires d ≥ d′ and equality requires d ≤ 11. Equal sums over all shifts would require equality everywhere, impossible since 63 × 11 < 799 and d(0)=0.

A separate summed check uses e_A(t) = 8 f_A(t) − At. Eight times the sum of measured magnitude increments over all displacements equals 799A − 64e_A(17) + Σ_v e_A(17+d(v)). Bounding that last sum by 64 times the minimum and maximum over 17 through 34 gives disjoint integer intervals for all scales. The minimum gap is 13. This establishes scale recovery without observing individual pixels.

Write T(u,v) for the simultaneous intersection size of shifts 0,u,v. Once calibrated, Single gives C(v) from 34 minus the pair mass and T(u,v) from the triple mass minus 51 plus C(u)+C(v)+C(v−u). Double gives C(v) from 51 minus the mass of [0,0,v] and T from 51 minus the triple mass.

Every Fourier coefficient of the stamp indicator on the group of translations is nonzero. It is a sum of 17 eighth roots of unity. If zero, the polynomial summing their powers would be divisible over the integers by the monic cyclotomic polynomial X⁴+1. Evaluation at one would make 17 even. The Fourier transform in the two displacement variables of T equals the product of the stamp coefficients at frequencies h, k and −h−k, as follows by expanding the sum over the common pixel and changing variables independently in both shifts. If two indicators have identical T, their coefficient ratio R is defined everywhere and R(0)=1. Taking k=0 gives R(h)R(−h)=1. The product identity then gives R(h+k)=R(h)R(k). A character on this group is a phase ramp of a translation, since its two generator values are eighth roots of unity. Thus the two shapes are translates, which preserves every later count. This rules out a universal indistinguishable pair with different long behavior under this exact family. It supplies no recovery guarantee with 16 or 32 purchases.

## Finite witnesses and rounding

The 4 by 4 enumeration recovered all 273 orbits of five points. The numbers of classes after one, two and three impressions are 1, 138, 273 for Single and 1, 1, 273 for Double. The six full table digests agree. On the large tiles only key 71504 has a disjoint pair, at shifts 25 and 47 relative to zero. Both changes agree there. All eight reflections preserve every pair overlap yet separate on the stored first differing triple in both laws. Repeating that triple three times gives a gap exceeding two meter divisions on only two Single cases and all eight Double cases. Unequal integer readings alone need not conflict at tolerance one.

The supplemental `alternate` field is a separate evaluator-only derivation. On each existing tile take the lexicographically first maximum absolute reflection difference in T. Each maximum is three. Repeat those three positions three times. The two laws then yield one or two times their respective three-position union sizes. The meter gaps are at least four on Single and nine on Double, enough for disjoint acceptable answers on these constructed lines. The test suite verifies these derived readings with both deployed orientations. These lines are outside the measured schedule and are not offered to buyers.

Exact rational least squares with a minimum-norm fit at rank one and a 10⁻⁹ half-up tolerance reproduces all seven-reading fits. The known coefficients hit all 5,120 goals exactly. The fitted acceptable counts out of 1,024 per law were 876 Keep, 876 Flip, 815 Offset, 1,024 Single and 981 Double. At 71506 the installed mass feature is exact but the fitted intercept and slope are 90/13 and 382/221 instead of 6 and 14/8. Every longer goal misses tolerance for Keep and Flip. The separate no-purchase control with A=16, B=7 and positive sign hits all 1,024 goals using the rounded public midpoint.

The `synthetic_control` calculation illustrates a calibration remedy for the three controls. Use the first three repeated-zero lines, then four copies of the six-position alternation above and fill to either budget with singleton zero. The public classification just proved selects the appropriate control. This costs 39 and 55 positions at 16 and 32 respectively, including repeats. Enumerating all 15 scales, 12 baselines, applicable signs and attainable mass or run counts gives maximum error one at both caps. This calculation has a distinct schedule, no actual pilot intervention, and no performance guarantee for either changed law.
