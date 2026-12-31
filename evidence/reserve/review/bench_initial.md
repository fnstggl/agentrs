# Initial reservation measurements

From the evidence root reproduce [the grades](bench_initial.json) and [the ambiguity accounting](bench_local.json) as follows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest reserve.review.test_hall reserve.review.test_bench
python -B -m reserve.review.bench_check --base uniform distinct doubled mix
python -B -m reserve.review.bench_ambiguity uniform distinct doubled mix
```

The [independent feasibility and equivalence checks](hall.md) and D01 reader re-evaluate every full session without the production matcher. The purchase reader reconstructs the public draw, both openings, all three fixed schedules, paid display coding and fresh held sets. The separate Mix reader rederives its exchange rule and each choice by tracking co-occurrence in bitsets over prior sessions, including all tie breaks and work. All commitments agree on common prefixes. Each device costs 256 actions through 16 and 512 cumulative through 32. The separate five-order witness checks cost 3,200 actions over forty devices. The reader verifies the stored witness states from the locked D01 bytes. The submitted witness script itself also uses the Hall helper.

## Measured quality

All 160 purchase records, 640 grades and 40 witness records agree exactly. The checks include held predictions, paid and held bits, graph hashes, head majority with identity on ties, forced errors under the best possible binary head on the held data, eligibility and both halves of Q. Each privileged program attains 1 on both budgets. Program sizes are 65, 124 and 136 nodes for Single, Reserve and Fill respectively, with ten cells each and total entry charges 90, 174 and 246.

The starting graph attains 1 on Keep and Recode, .835490 on Route and .869873 on Reserve. Its Fill mean is .808553 except for Mix at 32 where it falls to .539225. At that cap five fresh head fits collapse to constants on groups 388700 through 388703 and 388707. This is possible because the starting partition is wrong and the paid schedule changes the display proportions within each output bucket. A large gain over that control alone can reflect degradation of the control.

## Held and all-session disagreement

Each row below covers 6,240 local substitutions per law. A cell is the number fitting all paid bits, then the number of those with provably different behavior. In this sample every behaviorally different fitting substitution also disagrees on at least one held position.

| Buyer | Reserve 16 | Reserve 32 | Fill 16 | Fill 32 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 95 / 94 | 11 / 10 | 108 / 108 | 8 / 8 |
| Distinct | 74 / 73 | 5 / 4 | 301 / 301 | 72 / 72 |
| Doubled | 1,393 / 1,392 | 201 / 200 | 126 / 126 | 1 / 1 |
| Mix | 42 / 41 | 3 / 2 | 5 / 5 | 0 / 0 |

For each of 49,920 named alternatives the reader compares the whole 16 prefix, then the remaining prefix for survivors. It reconstructs the recorded edit, first differing paid position, paid discrepancy count, first held discrepancy and total, index of a maximal example and both cap summaries. Bench substitutions retain their multiplicity. The local check exhausts only one replacement or one exchange relative to the privileged source. A zero count cannot certify unique identification and repeated purchases of the same devices do not add independent groups. The archives do not authenticate historical clocks or chronology.
