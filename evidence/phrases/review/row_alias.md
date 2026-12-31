# Paid ambiguity and fresh disagreement

Post hoc development checks on saved words. No new device calls or policy tuning. The [prior bounds](phrase_bounds.md) do not use any of these buyer outcomes. From `evidence/`, set numerical libraries to one thread and run with assertions enabled.

```
python -m phrases.review.row_alias > /tmp/row_alias.json
python -m phrases.review.row_alias rival > /tmp/row_alias_rival.json
python -m phrases.review.rival_support > /tmp/rival_support.json
cmp /tmp/row_alias.json phrases/review/row_alias.json
cmp /tmp/row_alias_rival.json phrases/review/row_alias_rival.json
cmp /tmp/rival_support.json phrases/review/rival_support.json
python -m unittest phrases.review.test_row_alias
```

## Which single-row changes can be hidden?

Hold the other 23 rows, orientation and pricing rule fixed. For each candidate quartet including the unknown row, intersect the exact one-edit neighborhoods of the other three rows. Separately count all partitions of the remaining twenty rows weighted by their available centers. For each possible center of the unknown row enumerate all 144 replacements. Count all feasible latent descriptions, including duplicate ways to obtain one matrix. The true row has the same latent multiplicity in each of the 24 calculations, checked against the unrestricted cover count.

For each prefix fix the observed costs up to the previous step. Matching the new change is then a Boolean condition on the current pair and two inward links. A bitset intersection applies it to all alternatives for the same edited row. The conjunction is sufficient by induction. Every reported alternative is also rerun freely on the entire transcript with its own changes. For the other pricing rule, a condition already violated by the original matrix eliminates every alternative whose changed row is absent from the local expression. Thus the second calculation permits a policy switch with zero or one row changed. No common set or quartet assignment is presumed known in either count.

Each entry is the number of installations with a same-policy alternative, followed by the sum of distinct alternative matrices over the eight groups. The actual matrix is excluded. A zero rules out single-row repairs of the specified kind only.

| Buyer | Optimal 16 | Suffix 16 | Optimal 32 | Suffix 32 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 8 / 3,226 | 8 / 3,023 | 8 / 561 | 8 / 389 |
| Isolate | 8 / 16,024 | 8 / 16,024 | 8 / 3,617 | 8 / 3,617 |
| Tour | 8 / 1,756 | 8 / 1,432 | 8 / 222 | 8 / 157 |
| Resolve | 8 / 1,815 | 8 / 2,578 | 3 / 6 | 2 / 6 |
| Rival | 8 / 674 | 8 / 566 | 0 / 0 | 0 / 0 |

Every alternative in the table gives at least one different reading on the 128 registered fresh words for its group. For each installation the receipt gives an alternative maximizing fresh disagreements against the original within the specified neighborhood. The witness lists row, removed permissions, added permissions, shortest separating word and the two unoriented change vectors. For two compatible worlds differing on D fresh positions, any common predictions miss at least D across the pair. Thus at least one suffers at least ceil(D/2) misses. This is a two-world worst-case statement. It gives no such error guarantee on either named installation alone.

## What can an ideal readout achieve?

The conditional calculation reveals the pricing rule, sign and all rows except one. Under the public sampling model each consistent partition and list of centers generates a given matrix with equal probability. Row orderings, swaps and the unused Key draw contribute common factors. The posterior weights on the remaining row are therefore exactly the integer multiplicities after the paid filter, assuming buyer decisions use only previous replies and independent randomness. This conditions on the abstract generative law and treats the recorded fresh inputs as exogenous. It does not supply the generating seed or restrict the hypothesis space to the eight realized draws.

On each fresh position choose the most frequent change under those weights. This gives exact minimum expected misses even allowing unrestricted separate decisions at all positions. The receipt's `conditional` tuples list row, number of alternative rows, weighted minimum misses and total weight. Divide the third by the fourth for expected misses over 5,632 positions. Determined rows contribute zero. The summary averages these rates over 24 masked-row contexts per installation and eight installations. It also gives the largest individual rate. These contexts are dependent. Their risks cannot be summed to infer the difficulty of hiding the full matrix. At 16 even the largest single hidden-row risk under Rival was below .01 in each law. Existence of a paid alias alone is weak evidence about the size of an accuracy gap.

**Measured paired limit.** Only Isolate has equal paid words and replies between the two structural policies for a common group. This occurs for all eight pairs at both caps. With equal inputs and common randomness, any paid-only procedure must give common predictions. Fresh target disagreements are 544, 597, 572, 590, 569, 479, 572 and 540. This forces at least 4,463 misses across 90,112 positions. The pooled score is at most 0.95047275. Five pairs have more than twice the 281 misses allowed per installation at .95, so cannot both reach that target. The pooled score bound also holds in expectation for independent random tapes drawn from the same law. The pairwise exclusion uses common predictions. It concerns paired policies and does not limit other buyers.

## Positive certificate on Rival

The separate `rival_support` checker does not use the generated matrix to derive the solution. It accepts only paid words and replies in `solve`. It tests Line and all Keys and considers each policy independently. It identifies coincident permission addresses, rejects links to spaces and enumerates the truth table of each prefix equality. It propagates every value shared by the surviving assignments, enforces exactly twelve permissions per row, and repeats to a fixed point. Under the known equalities every deduction is necessary. A determined matrix is tested on the full transcript by the independent path relaxation or suffix scan. Partial domains need not be globally feasible.

All forty Rival records have one globally determined explanation at 32, even among row-balanced matrices without quartet restrictions. This includes Line, Flip and Key with display orientation. Comparison to the actual source follows solving. The first sufficient prefix for this propagation rule was 12 for both line controls, 3 for Key, and in group order

* Optimal — 31, 32, 31, 30, 31, 31, 31, 31.
* Suffix — 30, 29, 31, 30, 30, 30, 29, 29.

The certificate uses simple monotone propagation. A different solver could settle a case earlier. In `rival_support.json`, a policy field is null for a contradiction and otherwise counts forced cells. The checker makes no claim about the buyer's internal inference, general 32-order sufficiency, hidden group identification, D01 execution or measured solver cost.
