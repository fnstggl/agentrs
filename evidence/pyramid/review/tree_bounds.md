# Information available from the averaging meter

This is an independent development check. Run from `evidence/` with one CPU thread and assertions enabled.

```
python -m pyramid.review.tree_bounds > /tmp/tree_bounds.json
cmp /tmp/tree_bounds.json pyramid/review/tree_bounds.json
python -m unittest pyramid.review.test_tree_bounds
```

The checker derives public worlds, packing, prices and all 61,440 goal readings independently. It differentially checks those values against `pyramid.host` and `pyramid.port`. No pilot tapes, fitted models or scores enter it. The identification examples use invented permutations and the separate reference meter only. I read the published measurement strategies before tightening my initial 24-purchase construction to 21. No development device was queried adaptively here. These are mathematical and functional checks, without timing, D01 export or independent gate approval.

## Distinguishing the mechanisms

Let D act on any nonnegative vector by taking the three successive layers of integer quotients. In Carry the cumulative output through frame t equals D on the vector of cumulative inputs through t. Each node's cumulative output is the quotient of its cumulative child sum, by the telescoping remainder equation. Apply this up the three levels. Differences recover individual Carry answers.

The two mandatory purchases disclose orientation, with no dependence on the tap, hierarchy or rounding policy. A reversed display never agrees with the same integer under identity. A constant 3 frame except for a 2 on channel zero gives 3 only for Tap after orientation. Two such frames give 2,3 for Carry and 2,2 for Drop or Flat. Drop and Carry on the same tree agree on every single frame from reset. Two is the shortest possible witness.

On a background of 3 put +1 and −1 on distinct channels. The normalized first answer is 3 iff the channels share a bottom triple, otherwise 2, because the deficit survives and the positive increment alone does not. With +3 and −3 the increments that reach separate bottom outputs are ±1. Thus the same test checks membership in a common nine-block. Flat reports 3 on every zero-sum probe. A partition can contain no more than two companions of any wire in a bottom triple, so three such comparisons suffice to exclude every tree from Flat. The two membership relations completely determine the hierarchy. Sorting triples and blocks removes all equivalent orders. There are 27!/6^13 trees, since each internal node has six child orders. Distinct canonical trees admit a one-frame separator even across rounding modes.

Two distinct taps differ on a frame with complementary excursions on their two candidate channels. Identifying an arbitrary tap takes at least five informative frames, even adaptively with known law. At fixed input the 26 choices can change the numerator by at most seven, giving at most two replies. Five frames suffice. Give channels 1 through 26 distinct five-bit labels in complementary pairs, set channel zero to 3 and the others to 2 or 4 according to a bit. The total is 81 and Tap gives 2 or 3 according to its bit. This also proves that all five kinds and parameters are behaviorally separated, modulo display calibration and child reorderings.

## A universal legal price

An initial construction used two commissioning purchases, two diagnostics, seven and four purchases for two coarse stars, then six and three for the fine stars. The initial Carry variant needed one fewer diagnostic. The final construction in `reconstruct` combines those tests.

1. After commissioning, give channel zero a unit dip then surplus on constant 3 frames. Tap gives 3,3. Flat and Drop give 2,3. Carry gives 2,4. Two more frames in this same committed purchase use perturbations 3(e1−e0), 3(e2−e1). Drop has compared the two peers of anchor 1. Carry has compared the two peers of anchor 0 on cumulative inputs, because the dip and surplus cancel. Tap uses the five-bit construction above in two further purchases.
2. Against the first anchor test 23 more peers, omitting the last of 26 by known cardinality. This takes six purchases. Flat has more than eight matches by the second of these and is already determined. After 22 coarse comparisons against a true tree, at least four peers in the anchor's block are known. The last spare frame can therefore compare the anchor to the first known member at unit amplitude. This member cannot be the final omitted peer of the later fine star.
3. Of the 18 remaining wires, compare one anchor with 16 peers. Its last relation is forced. The third block is the complement. Within each of three blocks take seven of eight comparisons from its first anchor, minus the one already bought. Then use four of five comparisons from the next anchor in each six-wire remainder. These rounds cost four, five and three purchases.
4. Every batch is simultaneous. For Drop use 3 plus each desired perturbation. For Carry use 3 plus the difference from the preceding desired perturbation, resetting the latter to zero per purchase. Decode using cumulative replies relative to 3t. The negative anchor stays fixed within each coarse batch including the mixed final slot, and every fine perturbation has magnitude one. The submitted coordinates stay in 0 through 6.

The maximum is 2+1+6+4+5+3 = 21 purchases, 798 actions, 2,268 settings and 84 replies. The two openings count. Continuing to 32 can cost ordinary padding. This construction certifies an exact cold solution at 32 on its own schedule. It does not imply exact earlier frozen prediction. Neither the exact optimal price nor a general guarantee at 16 follows.

## Information limits for exact identification

For total S, the exact loss S−27D equals the sum of the nine bottom remainders plus three times the sum of the three middle remainders plus nine times the root remainder. This ranges from 0 to 54. The deficit floor(S/27)−D is 0, 1 or 2. All three are possible for the same input under different trees, as the test demonstrates. Deficit 2 requires S divisible by 27 and all remainders 2. At this same S deficit 0 requires all remainders zero. For Carry use cumulative readings separately within each purchase, a bijective change of the response vector.

**Adaptive worst case.** Restrict to the N/325 trees containing one known bottom triple, where N = 833,712,928,048,000,000. On any chosen input these trees have the same remainder at that triple. Thus both extremes cannot occur and at most two outcomes are possible. At least 52 informative frames, or 15 purchases including the two openings, are needed even if probes could adapt between frames. The calculation uses a single structural law with orientation known.

**Fixed schedules.** Under a uniform tree, one can delete one rare answer per informative frame before seeing any replies. Its probability is at most p = 59049/743642900. For nonmultiples of 27 the third answer is impossible. For multiples, classify each channel by residue mod 3 and let c be the color counts. Among uniformly permuted slots, write P(m,r,c) for the chance all m successive triples have residue r. Raise the polynomial summing the color-count monomials for valid ordered triples to power m, and divide the coefficient at c by its multinomial denominator. The checker does this by exact integer convolution. The probability of the all-zero extreme is bounded by P(9,0,c). For the all-two extreme additionally expose the unordered bottom triples. Their placement among the nine slots remains uniform, even given the bottom constraint. Thus the chance of passing all middle constraints is at most max P(3,2,·) = 9/28. Maximize the smaller of P(9,0,c) and (9/28)P(9,2,c) over c to get p. Ignoring the root constraint preserves the upper bound.

For m fixed informative frames, union bound the deleted answers. The remaining observations have at most 2^m transcripts. Even unrestricted exact recovery has probability at most min(1, mp + 2^m/N), including randomized schedules independent of the tree. At 16 purchases m = 56, giving 0.09087643 rounded upward. Even 59 fixed informative frames cannot suffice universally. A fixed prefix of 52 followed by four arbitrary adaptive frames has success at most 52p + 2^52 3^4/N, below 0.442. These are full behavioral identity bounds under the uniform prior. They impose no corresponding ceiling on approximate goal accuracy, on this finite seed list or on unrestricted adaptive selection at 16.

## Carry requires 13 trits

Every remainder vector is reachable in one frame with identical zero root output. To realize desired node output d and remainder r, recursively request child outputs (d+r,d,d). Starting at d = 0 gives legal leaves no larger than six. The residual vector completely specifies future behavior.

For two distinct vectors choose a bottom node on a path with unequal base-three codes c = r_bottom + 3 r_middle + 9 r_root. Target the larger code. Feed that bottom triple a sum of 3−r_bottom and one sibling triple constant 2−r_middle. Feed one sibling nine-block constant 2−r_root. Other inputs are zero. Constants reproduce themselves for arbitrary residuals. The root result is the floor of (27−c_target+c_actual)/27 by nesting the three quotients, giving 1 for the larger code and 0 for the smaller. Consequently the precise minimum number of deterministic frame-boundary states is 3^13 = 1,594,323. Binary storage requires at least 21 bits. This is a state-count statement, independent of the width of a VM cell. Tests cover all 351 code pairs on every path plus arbitrary full vectors.

## Start-feature collision check

For each public world, group the 1,536 held positions by the starting Flat output and count the most frequent target in each bin. Even choosing these modes in hindsight leaves the following total misses across eight groups. The last column fits only the better of identity or reversal in hindsight. Either is an optimistic lower error bound on the corresponding head trained from a paid prefix.

| Law | Any deterministic head | Identity or reversal |
| --- | ---: | ---: |
| Flat | 0 | 0 |
| Flip | 0 | 0 |
| Tap | 1,154 | 1,156 |
| Drop | 4,744 | 6,290 |
| Carry | 5,725 | 6,201 |

The receipt includes the first equal-input collision by recording and frame (zero-based) per changed case. A separate exact count covers all 8^27 equally likely one-frame inputs. Convolve pairs of raw total and node output over three independent children, dividing the reduced coordinate only after combining all three. Tap uses the other 25-channel sum plus the replaced and duplicated values. Minimum arbitrary-head error is approximately 0.09373645 for Tap and 0.39239140 for Drop or the first frame of Carry. The latter increases to 0.51843504 under the two allowed choices. These one-frame probabilities do not model later residuals or temporal correlation.
