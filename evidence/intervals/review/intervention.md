# Fixed interventions and the hidden common offset

The [fixed schedule](probes.json) contains 32 reset logs, including both compulsory logs. It uses no meter responses. Use the same chronological prefix for every case. From the evidence directory the following checks require Python and NumPy.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest intervals.review.test_intervention
python -B -m intervals.review.late_probe | cmp - intervals/review/probes.json
python -B -m intervals.review.intervention | cmp - intervals/review/intervention.json
```

## What the first twelve purchases identify

The final row of the second compulsory log follows seven zeros. Together with the first rows of the next ten logs, this measures a signed payload difference at eleven points. Reversing the sign exchanges the payload order. I chose ten rows by greedily splitting sampled pairs of still indistinguishable functions, then froze them as literals in the [designer](late_probe.py). The [certificate](intervention.py) verifies the entire finite prior independently of the selection heuristic.

Every arithmetic expression has at most three inputs. The difference between any two candidate differences is a sum of such terms. In the inclusion-exclusion expansion about zero, a component indexed by a set of four or more coordinates vanishes. Each summand omits at least one coordinate in that set, so its signed contributions cancel in pairs. Consequently equality on every row with at most three nonzero coordinates implies equality everywhere. The [arithmetic enumeration](arithmetic.py) uses exactly 4,897 such rows.

There are 1,020 arithmetic classes and 1,040,400 ordered class pairs. The eleven replies are integers in −18 through 18, encoded injectively in radix 37. The checker compares every collision with a representative on all 4,897 rows. The eleven measurements distinguish all **793,977 difference functions**. Of these 652,240 have a single oriented class pair, accounting for 9,264,000 of the 14,745,600 ordered syntax draws. The zero difference alone has 1,020 class pairs. Additional reset openings cannot separate two pairs representing the same function.

### Raw controls

A signed raw column has 40 ordered payload aliases for each polarity. One identity is min(a+b,c) − min(b,c−a) = a. The later rows of the unchanged schedule remove every raw alias by purchase 12. To match raw observations, the residual after subtracting the current payload difference must always be zero. Whenever the prior difference is nonzero, the old totals are unequal. Every nonzero old total must therefore be discarded and the updated state equals the current payload pair. At the next tick the previous totals are known. The checker applies necessary reset inequalities where the old difference is nonzero and the old state is known by this argument or from the first tick. Across the 960 alias and law combinations, only ten complete candidates pass these necessary conditions. Direct execution rejects all ten.

A **separate** diagnostic log starts with all threes, then all zeros, then (−3,−2,−1,1,2,3), followed by five zero rows. Every first-tick total belongs to {−3,0,3,6,9}. A difference of magnitude three rules out two negative totals. In Cascade the next zero row either preserves the difference or leaves the negative A. In Feedback it preserves the difference for nonnegative totals and otherwise leaves A or −B from the negative total. Thus a dynamic device mimicking the first raw reply has a nonzero second reply. A raw device gives zero, and rows one and three identify its sign and column. This test is absent from the fixed schedule.

## Where information is lost

For old totals a,b and retain flags u,v, the unsigned residual is ua − vb. The four possibilities are 0, a, −b and a−b. If a,b are nonzero and have different magnitudes the two decisions are recovered exactly once payloads, sign and old state are known. Zero contributions can make the flag irrelevant. Collisions of **different updated states** require a=b≠0 with equal flags, or a=−b≠0 with unequal flags.

The [examples](intervention.json) use no development systems. Both laws can start at (2,2) with a visible zero. Changing just the sixth reading on tick two from zero to three resets both totals to zero instead of keeping them. Both reports and five following zero-row replies agree. The identical final input then produces 1 or 3. Any number of intervening zeros works. The two logs cost four purchases including commissioning. A third log separates the specified structural twins even allowing different fitted signs. Another fixture distinguishes two pairs with the identical first-row difference |x₀−x₁| by revealing an earlier common addition.

Some arithmetically distinct controllers agree on every stream. For Cascade write u = max(x₀,x₁), G = u−x₂ and P = max(u,x₂). Compare H=P with H′=max(min(x₀,x₁),x₂), keeping Q fixed. If G≤0 both H values equal x₂. Otherwise A resets to P and neither H value exceeds P. By induction the two state trajectories coincide for every input. Choosing an unrelated Q gives nonzero reports. Feedback also admits cell exchange with sign reversal. These equivalences rule out unique structural recovery while preserving prediction.

## Later-row design and recommendation

I optimized the remaining rows offline against 192 invented arithmetic pairs of twins. The designer draws 32 alternatives per free position, mixing uniform values, ternary rows and balanced permutations. It minimizes summed log₂ candidate counts for the two triggers, with small penalties for unobserved states, zeros, equal magnitudes and large feedback thresholds. For this surrogate only, the law, sign and payload pair are known. At an ambiguous residual the procedure stops filtering for that log. This conservative relaxation retains all compatible trigger choices under those assumptions. No measured case enters the design.

On 256 separate invented twin pairs, the checker counts exact conditional trigger pairs. Fixing G forces A by forward execution, since B is recovered from A and the previous difference. The next forced B must be either Q or Q plus its old value. If those disagree the allowed H values satisfy a strict comparison or its complement. Intersect these constraints across the full tape. The counts below give the number of synthetic cases with a single surviving arithmetic trigger pair, out of 256 per column.

| Schedule | Cascade 16 | Feedback 16 | Cascade 32 | Feedback 32 |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 231 | 245 | 242 | 253 |
| Same starts with uniform tails | 229 | 236 | 247 | 255 |
| Uniform discretionary logs | 230 | 235 | 245 | 254 |

Use the fixed schedule as a common conventional control. Its first-row and raw-control separation are exact within the prior. The conditional experiment shows no uniform advantage of its later rows. Unknown payloads, law and sign can leave additional ambiguity. This diagnostic establishes neither a forced accuracy tie nor a lower bound on forecast error.
