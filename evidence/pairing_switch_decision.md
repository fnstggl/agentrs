# G2. The cost of merging cases too early

[Pre-grade plan](https://github.com/fnstggl/agentrs/blob/0b41250d4b85eb88b22bedd284515496a2bf1f18/evidence/pairing_switch_plan.md) · [Scores and uncertainty](pairing_switch_results.json) · [Raw trials and checks](pairing_switch.tar.xz.b64) · [Post-hoc audit](pairing_ambiguity.json) · [First trial](pairing_decision.md)

G2 failed. Retire the allocation proxy. This was its second experiment. Keep all earlier failures. No transfer, human comparison or recursion gate opens.

The change lets the learner consider that its bias toward familiar groupings may be wrong. Both explanations cover the same graph space. One gives extra weight to partitions that explain other experiments. The other treats partitions of equal depth uniformly. Their mixture begins with even odds. Each purchased observation updates both the graph probabilities and the odds of transfer helping. The balanced buyer deliberately gives both explanations an equal voice at every purchase. The final reader uses the odds inferred from the data. All arms start at the same eight and use unaltered live labels. Every buyer is paired with all three readers.

## Accuracy on pairs with neither endpoint observed in the job

|Buyer and reader|Familiar 16|Familiar 32|Recombined 16|Recombined 32|
|---|---:|---:|---:|---:|
|Original buyer, mixture reader|92.87%|91.50%|62.30%|62.89%|
|Balanced buyer, mixture reader|90.04%|88.18%|68.16%|68.75%|
|Flat buyer and flat reader|77.93%|75.88%|72.66%|70.12%|
|Balanced purchases, batch mixture reselected at each cap|90.04%|96.19%|68.16%|83.20%|

The balanced buyer helped on recombinations by 5.86 points at both counts [1.95,9.18] and [1.37,10.35]. It cost 2.83 and 3.32 points on familiar roles, beyond the two-point tolerance. The simple flat strategy had the best point estimates on recombinations among these frozen graphs. The live graph tied the exact cold mixture at 16 and lost by 14.45 [9.18,19.34] at 32 on recombinations. Removing a routing bit cost 9.57 and 8.79 points on those jobs. The live lead over the one-cut library at 32 was uncertain [−2.93,10.94]. Both unchanged and relabel controls were perfect without the cut. Results are exploratory paired bootstraps over eight histories. No matched-work or learn-to-investigate claim. 5,120 clean interpreter executions checked 128 recipients. The test does not train end-to-end weights.

## Why the final 16 observations did so little

The following is a post-hoc calculation on the original labels. Assume a noiseless job inside the enumerated language. Try every partition pair, discarding those that place contradictory observations in one cell. A withheld answer is forced only when every survivor has an observed label for that cell and those labels agree. Check against truth after the fact. An unseen cell with unknown label prevents identification.

Across 32 recombinations with balanced purchases there were 512 held-out pairs. At 16 the median job still had 36 consistent partition pairs. Only 48 answers were forced. At 32 the median was one and 339 answers were forced. The graph fixed at 16 missed 91 of these 339, versus seven for a new batch choice. For each frozen cell count forced positive and negative answers and sum the smaller count. Even an oracle assigning outputs to the fixed cells must miss at least 41 of these 91. Those errors require a change to what the graph distinguishes. Other errors may be recoverable by fitting. This bound applies to the specified lookup readout and sampled inputs only.

A fixed single graph can retain conditional distinctions, for example a shared feature with a branch computed from an additional observation. The key test for a future source is whether a *small* learned representation preserves just the distinctions needed for later learning, with no inference-time graph search or unbounded raw-input bypass. Require array-level functional cuts, an equally expressive conventional learner and a full restart. A deterministic incremental update and a replay of that exact update on the same data and random stream are equal by induction. Such equality is an integrity check. It supplies no positive evidence for a strict continuation advantage.

## Reproduction

```sh
d=$(mktemp -d)
base64 -d pairing_switch.tar.xz.b64 | tar -xJf - -C "$d"
python -m lab.pairing_switch_check "$d"/h*.jsonl | cmp - "$d/check.jsonl"
python -m lab.pairing_switch_check < "$d/check.jsonl" | cmp - pairing_switch_results.json
python -m lab.pairing_ambiguity "$d"/h*.jsonl | cmp - pairing_ambiguity.json
```

To regenerate acquisitions use an empty directory and python -m lab.pairing_switch SEED DIRECTORY for 83011 through 83018. CPU timing varies. The check script also scores the best member after seeing test labels as a hindsight diagnostic. It does not participate in selection. Results retain every arm, including failed ones. The regression suite listed in edge_decision.md plus test_pairing passed 51 tests.
