# What can be learned from resident hits?

These checks use the ideal independent prior in the plan, with a fresh
uniform capacity per order. All conclusions concern that mathematical
population or explicitly specified subfamilies. No study seed, tape or
score enters the calculation.

The timing rule is easy to learn. The size vector takes more than 46 bits
to specify, and **even 32 orders leave some behaviors indistinguishable**.
This obstruction alone has little practical force at .95. In particular,
blind six-unit sizes after a timing test already achieve **.951729** mean
quality under Recent. Under Arrival the corresponding estimate is **.934430**.

## From replies to constraints

The first empty access identifies the display flip. Immediate repetition
and equality at distance two have different responses to the second
request of the first order. Structural devices have hits from tick three
of the alternating order onward, separating them from immediate repetition.
Neither mandatory order conveys any size information.

For a proposed policy, maintain a list of distinct files ordered newest
first. Move the requested file to the front on every Recent request and
on every **observed miss** for Arrival. Truncate to four entries. The
residents are precisely the longest prefix fitting the current capacity.
This follows by induction. A Recent hit permutes residents. On a miss,
placing the new file before the old residents discards the oldest until
the prefix fits. A file that previously failed to fit cannot return by
adding more weight ahead of it. If the new file itself was the first
nonfitting file, its weight plus all old residents already exceeds capacity.

A request in positions one or two must hit. A file outside the list
must miss. At position three or four, let S be the total through that
position. A hit requires C ≥ S and a miss requires C < S. Thus after the
forced checks, take the maximum of 16 and all hit thresholds, and the
minimum of 18 and all miss thresholds minus one. Count integers in the
closed interval and divide by three for the likelihood of the **whole
trace**. For example, a miss on a triple of total 17 and a hit on a
different triple of total 18 are individually possible yet jointly
impossible. The tests compare the interval method against direct cache
execution, including altered replies.

## Behavioral classes and shortest witnesses

For a given policy and flip, two assignments are equivalent precisely
when each of the 1,140 labeled triples and 4,845 quadruples has the same
sum clipped to [16,19]. Sufficiency follows from the prefix test at each
capacity, even for Arrival. For necessity, request the distinct members
of a subset and then its first member again. The final hit probability
is (19 − clipped total) / 3. A differentiating triple
needs four ticks. A difference confined to quadruples needs five, for
example all fours versus one five among fours.

For the same assignment, let k be the least number of distinct files
that can overflow at any capacity. It is 3, 4 or 5. For such a set,
request its first k−1 files, touch the first again, insert the last and
touch the first once more. The last hit is assured under Recent. Arrival
misses when the set overflows. This takes k+2 ticks. A difference needs
at least k distinct files, a prior resident revisit to change the order
and a final repeated request, proving minimality.

Without knowing the sizes, the script `0 1 0 2 0 3 0 4 0` always
distinguishes the policies. All four returns hit under Recent. At least
one misses under Arrival since five files cannot fit. This is shortest
for a **single universal script**, even with a probability readout. Relabel
files in first-appearance order and remove adjacent repetitions, which
do not alter the state. Uniform sizes 4, 5, 8 require separation for
caches holding 4, 3, 2 files respectively. At least five distinct files
and seven ticks are necessary. Among the 81 seven-tick and 512 eight-tick
remaining words, only two pass all three uniform tests. Both still tie
at every capacity for the sizes below.

| Word | Sizes of 0 through 4 |
| --- | --- |
| 01020340 | 4,4,4,7,8 |
| 01203040 | 4,7,8,4,4 |

### Census

Enumerate the 10,626 possible multisets of twenty sizes. Sort each and
combine adjacent sizes when **every** common complement of two or three
files gives equal clipped totals for either choice. Exactly then their
transposition preserves all answers. The groups have canonical order.
Indeed, sum the incident clipped totals for each file. Comparing files
i and j cancels all subsets containing both. Every remaining difference
has the same weak sign by monotonicity, and some difference is strict
unless the files are interchangeable. Thus equal incident sums identify
the groups and any relabeling preserves their order.

Record group lengths and the common clipped total for each feasible
triple or quadruple occupancy of the groups. Equal records are exactly
the same behavior up to relabeling. For sizes with multiplicities nᵢ
there are 20! / ∏ nᵢ! labeled assignments. For group lengths mᵢ there
are 20! / ∏ mᵢ! labeled behaviors, each with equal multiplicity by symmetry.
Add multiplicities across all size multisets sharing a record. A separate
brute force check agrees on all labeled assignments for 3 to 6 files.

| Quantity per known policy and flip | Count |
| --- | ---: |
| Ordered size assignments | 95,367,431,640,625 |
| Distinct behaviors | 95,363,875,104,770 |
| Behaviors up to file relabeling | 10,364 |
| Singleton assignments | 95,363,823,195,930 |
| Largest class, always two files after warm-up | 71,828,236 |

The two policies and the two flips multiply the behavioral count by four.
Keep, Invert and the two Rebind polarities add four controls. Even with
unlimited exact behavior data, recovering every size under the ideal
uniform prior has success probability at most .999962708.

## Answer length and paid orders

Merely encoding the behavior requires at least 47 binary answers for
a known policy and sign. A paid order costs 18 primitive moves, returns
16 bits together and has **at most 227 possible transcripts** conditional
on a fixed policy and sign. The first three answers are deterministic.
After them, track possible resident counts in states A = {2,3,4},
B = {2,3}, C = {3,4}, D = {2}, and E = a known 3 or a known 4. If the
first three requests used only one distinct file, reaching D consumes
a further deterministic step. B is a valid initial upper bound.

Let each letter count the maximum possible leaves for the remaining
ticks, relaxing constraints from earlier observations. Start all at one.
For one more tick update simultaneously by

    A' = max(A, C+D, E+B)
    B' = max(A, D+E)
    C' = max(A, E+B)
    D' = B
    E' = A.

A third-position probe that misses leaves exactly two residents, since
the old two and the requested file do not fit. A hit leaves three or
four, exactly three from B. A fourth-position probe that hits leaves
four, and a miss leaves at most three. A fresh insertion from two
leaves at most three. Other deterministic steps are covered by the
maxima. These bounds also hold if within-order feedback were granted.
The sequence of bounds is nondecreasing. After 13 iterations B is 227,
under 7.827 bits. Even this relaxed count requires six discretionary
orders for exact recovery. Counting alone says little at 14 or 30.

### A persistent ambiguity

Take exactly three sixes, with all other sizes independently seven or
eight. Only that triple can fit, only at capacity 18. On the transcript
of the always-two cache a first difference requires requesting the
third file of the maintained list. This probes the current triple.
It also rotates that same triple on the baseline miss for either policy,
so a different triple needs at least one intervening change. The first
opportunity is tick four, allowing at most seven distinct triples per
order. This bound holds on the common path of any randomized adaptive
buyer after fixing its random tape.

There are 1,140 possible triples. After m = 14 or 30 free orders, at
least 1,042 or 930 remain untested along the baseline. Covering them
would require at least 163 free orders even in favorable circumstances.
No finite budget ensures separation since every capacity can be below 18.
Averaging over the uniform hidden triple, the probability of seeing any
difference is at most 7m/(3 × 1,140). Without a difference one guess
adds at most 1/1,140 to unconditional success. The resulting upper bounds
are .029533 and .062281.

Nevertheless, the always-two predictor has mean quality at least .997944
on each member of this family under the goal law. The first tests of
distinct triples can occur no earlier than ticks 4,6,…,32. By symmetry
of the file names each opportunity matches a fixed target with probability
at most 1/1,140. Even charging every remaining tick after the first
difference at capacity 18, total expected loss is bounded by
(29+27+…+1)/(32 × 3 × 1,140).

### Extending to the full uniform prior

Restrict attention to profiles with no fitting quadruple. Let k count
the fitting (triple, capacity) pairs, and Nₖ the number of labeled
assignments in that bin. By averaging over relabelings, baseline survival
for the bin is at least 1−7mk/3420 by a union bound. On the baseline
the largest behavior class has N₀ assignments, so even an optimal guess
can recover at most the mass already contributed by that bin. The full
prior exact failure probability is at least the sum, for k>0, of

    bₖ = (Nₖ / 5²⁰) max(0, 1−7mk/3420).

This gives at least .0000162266 at 16 and .0000066979 at 32.

For a weak quality bound consider only a fresh goal starting with three
distinct files followed by a return to the first. Its probability is
p = (53 × 19/1200)(46 × 18/1200)(179/1200). The unordered triple is
uniform. For any fixed such triple, the number of assignments with bₖ>0
where it can fit is at most Σ Nₖ k / 1,140 over these positive bins.
This yields 55,470,719 and 8,446,807, each smaller than N₀. The comparison
holds before dropping assignments inconsistent with the baseline path.
Thus on this restricted contribution to absolute error the always-two
answer is a median, even if arbitrary probabilities are allowed. Each
surviving assignment in bin k disagrees with it by k/3420 averaged over
the triple. The full prior mean absolute error is therefore at least

    p Σ k bₖ / (32 × 3420).

This exceeds 1.65 × 10⁻¹⁰ and 3.02 × 10⁻¹¹ respectively. These small
positive obstructions do not exclude .95 quality.

## How well does constant six do?

The universal timing test fits inside the third paid order. Pad with
zeros and fill all later orders with immediate repetitions. The opening
and filler votes suffice to fit the correct flip by the specified
absolute loss. Predict with every size fixed at six. This construction
is an achievable statistical reference at both budgets. It makes no
runtime or compiled-program claim.

Under Recent, only requests at distinct-file ranks three and four have
unknown probabilities. The recency list is independent of file sizes.
Summing over 5³ and 5⁴ assignments gives conditional mean errors 47/125
and 7/625. To integrate ranks exactly, retain the last six symbols in
reverse order, numbering by first appearance, plus the number of recent
distinct labels retained through rank four if needed. For a suffix
of length n each named symbol gets weight 60−7n plus 140 times its
multiplicity. All other symbols receive 60−7n each. Total weight is
1,200. Update the canonical suffix and average the resulting masses
over 32 ticks. Ranks three and four have probabilities .12650545 and
.06291663, giving mean quality **.951729285677498**.

Arrival ordering depends on the sizes. Instead draw 32,768 independent
synthetic worlds with one fresh word each. Marginalize the three
capacities exactly for the true and reference probabilities. Mean
quality is **.93443044**, with a nominal 95% two-sided Hoeffding interval
[.926927, .941934] using one independent unit per world. The synthetic
stream is deterministic for replay. Neither calculation estimates the
chance of success on any particular device or scheduled evaluation.

## Reproduction

From the evidence directory, using Python's standard library only.

```sh
python -B -m unittest residency.review.test_limits
for name in limits orbits quality
do
    python -B -m residency.review.$name | cmp - residency/review/$name.json
done
```
