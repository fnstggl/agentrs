# Priority routing • exact behavioral checks

Run `python -B -m unittest lanes.test_equivalence` from the evidence root. The modules use only the Python standard library. The tests use constructed networks and independent scalar routing. They do not read pilot cases.

## Two binary waves suffice

Only final-stage switches can be delayed. After any number of waves greater than one the terminal vector depends only on the last two inputs. Delayed decisions use the preceding wave's **input to the last stage**, so no earlier decision can influence it.

A cut at level t replaces priority x by the bit for x ≥ t. Both min and max commute with every cut, acting as AND and OR. A current-wave lane with the prior fixed is therefore described exactly by a 256-bit truth table. Bit m records the response to a binary assignment with the lanes in m high. An integer output is the sum of its seven threshold bits. A strict comparison u > v is true precisely when some cut has the u bit high and v low.

Each lane has at most one switch. Let A be its current truth table after an all-zero prior. Let B be the alternate table. For an oriented delayed pair (i,j), the event table Q is Aᵢ AND NOT Aⱼ. Both lanes share Q. The integer switch activates if any prior cut is in Q. Direct lanes and dormant switches have Q empty and B equal to A.

These triples are canonical. Different A tables yield a witness with zero prior. When A agrees and Q differs, choose a binary mask in the symmetric difference as **both** waves. The active switch exchanges different bits, and the other side uses its baseline. When Q agrees, is nonempty and B differs, choose any active binary prior and a current assignment separating the alternate tables. Different polarities are separated by the all-zero calibration. Thus the signature is necessary and sufficient, including ties. A separating current assignment for a common polarity can always be refined to a permutation with the high lanes above the low ones. A prior may require ties.

`signature(rule, reverse)` is a hashable key. `difference(a,b,flip_a,flip_b)` returns a legal request or `None`. `separate(left,right)` works on keys. `predict(rule,reverse,waves)` checks two through four waves. The checker accepts one to four perfect-match stages, including the original adjacent counter and any final delay subset. The registered generator separately controls how many delays are proposed.

## A complete fixed reference

A permutation supplies seven nested nontrivial cuts. `design.chains()` covers all 254 proper nonempty masks with 70 permutations. To extend a symmetric chain by one lane, append its largest member with the new lane to the old chain. The other chain is a copy of all but the old largest member, with the lane added to each. These chains partition the enlarged lattice and remain symmetric by size. Complete each to a maximal chain. There is one chain per four-element mask, and every permutation visits only one such mask.

On each permutation X compare (X,X) with (zero,X). The first evaluates every switch as direct. The second reveals the baseline A. Both outputs are permutations, so their relative transpositions identify exactly the delayed pairs triggered by X. The larger pre-swap value identifies the first endpoint. Every nonempty Q has a cut covered by some X. Consequently the baseline tables, paired alternates and all Q are recoverable. `design.reference()` includes calibration and 140 comparisons, **outside** the paid caps. `design.paired(opening,extra)` uses seven zero-prior twins and an eighth supplied comparison at the actual budget.

## Exact endpoint probabilities

`disagreement(a,b,flip_a,flip_b,ties=False)` returns the numerator and denominator for a different **whole terminal vector** under two independent permutation waves. The first two waves of a four-wave test integrate out. Use `ties=True` for independent uniform priorities with replacement. `risk(left,right,ties)` accepts signatures. `permutation_key` groups cases conditional on a common calibrated head. `permutation_difference` supplies a rich witness when one exists.

A switch fires when the prior chain hits its event table. For a set S of events, count the priors avoiding every event outside S, then subtract counts of proper subsets by Möbius inversion. This gives the exact joint branch frequencies. Conditional on a branch pattern and common polarity, the current chain must hit the union of the eight table differences to cause a whole-vector error.

Permutation chains are indexed by all 8! orders. Under replacement, the seven masks are weakly nested, permitting empty and repeated cuts. Start with one path at the empty mask. At each level sum over all subsets of the new mask and zero forbidden states. This counts every allowed wave once. For opposite polarity, matching outputs must have complementary priority multisets. Peel equal numbers of highest and lowest remaining lanes at each of four levels. Check that the high-output mask in each model equals the low-output mask in the other. With distinct priorities peel one of each, otherwise permit any common count and exhaust the lanes at the middle cut.

## Limits on identification under the caps

* Even all permutation tests can miss a legal distinction. Repeat the adjacent counter three times. Reverse the orientation of its first pair in stage four. Compare direct against delaying this pair and a second, already sorted pair. The reversed pair always triggers on a prior permutation. A prior tie leaves it unswapped. The two laws disagree with probability 7/64 with replacement.
* For each of the 70 four-lane sets S, `design.rare_twin(S)` sorts S and its complement separately in three stages. The last stage compares min(S) to max(complement). Delay this edge and a dormant within-group edge. The target edge swaps exactly when S is strictly the top four. One wave can trigger at most one such set. A repeated request distinguishes none of these twins. A fixed two-wave comparison distinguishes at most two. Therefore any fixed design after the registered opening misses at least 54 twin pairs at 16 and 22 at 32. This lower bound concerns the whole family. It gives no such bound for adaptive choices or a particular sample.
* Each rare twin differs on independent permutation waves with probability 2 × (1/70) × (69/70) = 69/2450. The chance that independent passive probes miss the distinction is about 79.57% after eight and 50.38% after 24. Once S is identified, a reset prior and a permutation putting S first distinguish the two immediately.

## Conventional controls

After calibration group candidates by signature, keeping their prior masses. If all remaining keys agree, further observations cannot improve exact behavioral identification. For a small complete posterior, `design.medoid` minimizes exact expected whole-vector error among the supplied candidates. This bound is conditional on those candidates and weights. It need not attain an unrestricted per-output posterior vote.

`design.maximize(keys,weights)` chooses the most separating current permutation by **weighted pairwise absolute output distance**. At a fixed prior and binary cut, sum positive mass times negative mass across lanes. The sum of these gains along a permutation chain equals the weighted sum of absolute differences, by monotonicity. A subset dynamic program finds the best chain. The default 256 binary priors guarantee positive gain whenever two calibrated keys differ. To maximize this metric over every prior, pass `design.all_priors(keys)` as the third argument. It enumerates one representative per attainable union of switch events over a strict chain of proper cuts. This can be expensive. The objective is a one-step separation criterion, with no guarantee of minimizing final error at a finite horizon.

Exact conventional identification can force a tie on a realized transcript even though universal fixed identification fails. Count surviving behavioral classes separately for permutation-only and full behavior. For ambiguous cells, report mass, exact risks and a legal separating request alongside empirical accuracy. The constructed examples give no pilot estimates or gate decision.
