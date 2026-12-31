# Independent readback of three additional buyers

The check used the full raw archives before reduction. It matched each
compact receipt to the original transaction, including the six top-option
values, chosen probabilities and gains for each prior, full event hashes,
costs and compressed source digest. All 40 earned replay commitments match
those receipts. The reader checks the recorded 65.54 CPU seconds for replay
by summing measurements, without a fresh timing claim.

Across 120 histories it recovers the original group draws, paid responses,
fixed synthetic horizon, order menus, every rule's candidate vote digest,
pre-update masks and final bit masks. It reranks the **recorded** gains
under the three priors. It checks selected forecasts against evidence ratios
in the independently fitted deployment log, with maximum disagreement below
5e−15. It checks the full experimental charges, including counterfactual
scoring, and confirms that the surrogate goals differ from all grading goals.
Regenerating the gains and all unchosen probabilities from scratch is outside
this reader.

Earned and neutral first differed at purchase two on every case. On the
earned histories the neutral prior would change the next question on 492/600
early and 308/640 later decisions, including 132/320 in the final eight.
The comparison uses the actual offered words, checks the entire common
history before divergence and matches choice-index counts. A late difference
on this diagnostic asks what would happen on the same history. It does not
simulate an alternate history, or prove which particular prior evidence
caused that difference. The three actual paths cost 7,792, 8,593 and 8,635
actions for earned, neutral and scrambled respectively. With the live graph
held as the deployment procedure, neutral purchases had higher realized
quality than earned purchases on both changed laws at both caps.

The pilot readers check another 720 true-program refits and 5,040 selected
exports over three budgets, covering 967,680 scored predictions. These
checks include interventions, exact conventional posterior calculations
and every challenger final program's two-vote local optimality. The joined
report retains all four original buyers exactly, with 147 methods, 56 source
archives and 269,010 simultaneous comparisons in total. The recomputed
diagnostic distances differ from the report by less than 1.1e−15. The
limits in the two preceding review notes still apply.

## Reproduction

Use the evidence directory, the same single-thread environment and
`RESOLVER_REVIEW` library from [the pilot](review_pilot.md), and the original
full tapes. If only compact tapes are present, first follow the experiment's
library setup and expand them with `python -m resolver.pack expand`.
These readers print receipts and use the adjacent published results when
checking downstream aggregates. The first three invocations correspond to
`extra_earned.json`, `extra_neutral.json` and `extra_scrambled.json`. The
other outputs are `terms_active.json`, `dialogue.json`, `acquisition_read.json`
and `buyer_read.json`.

```sh
for tag in earned neutral scrambled
do
    python -B -m resolver.review.acquire_read "$tag" resolver "$RESOLVER_REVIEW"
done
python -B -m resolver.review.terms_read resolver earned neutral scrambled
python -B -m resolver.review.acquire_read dialogue
python -B -m resolver.review.acquire_read aggregate
python -B -m resolver.review.buyer_read
python -B -m unittest resolver.review.test_acquire_read
```
