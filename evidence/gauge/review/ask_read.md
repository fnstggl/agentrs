# Acquisition readback for six gauge policies

From the evidence directory with the matching frozen model snapshots reproduced
in the usual cache, run the following on one CPU.

```sh
python -B -m gauge.review.ask_read
python -B -m gauge.review.ask_near
python -B -m gauge.review.ask_ties
python -B -m unittest gauge.review.test_ask_read
```

The three outputs correspond to the three like-named JSON receipts.
The primary check also accepts a subset of policy names. Its receipt
combines two disjoint runs. Runtimes here were about 106 CPU seconds
combined, 23 for slope sensitivity and 13 for the near-tie analysis.
Five tests cover menu binding, conditioning, entropy calculations,
blind inputs and altered messages.

## Decisions and meters

All 240 histories and their zero-purchase replay records matched. Every
history has 32 resets, 256 tokens, 768 field settings, 32 requests and
256 responses. The cost is 160 actions through order 16 and 320 through
order 32, totaling 76,800 across all policies. Each acquisition meets
the reported CPU and memory limits. Acquisition receipts sum to 71.586
CPU seconds and replay receipts to 62.326. This readback uses recorded meters.

Before consuming each response the reader checks the prefix commitment,
chosen template, bound word, eight forecasts and message hash. The
first two words are the anchors. The next four are pattern ten. All six
use the literal forecast 0.5. The remaining 26 decisions per history
include 99,840 offer scores in total. The reader regenerated all 61,440
response bits, including repeats, using the independent monitor and the
group's uniform stream indexed by order and tick.

## Feedback and controls

The following counts are out of 1,040 decisions per policy. Repeats
count an identical earlier whole word. The response intervention keeps
each recorded word prefix and replaces every earlier bit with zero.
This tests dependence at those inputs. It does not measure the value of
a new rollout or simulate a missing-observation symbol.

| Policy | Repeated order | Different choice if all earlier bits zero |
|---|---:|---:|
| Horizon | 314 | 887 |
| Myopic | 302 | 843 |
| Blind | 310 | 0 |
| Scrambled | 283 | 892 |
| Joint | 248 | 994 |
| Variance | 326 | 896 |

Blind's ordering and all its choice scores use only the first 16
geometric features. All five cases within each group have identical
Blind orders. Its edit bank and display prognosis still use the replies.
Replacing prior bits changed its forecast for the original word at all
1,040 decisions. The other policies have at least one difference among
paired cases in every group. These are eight groups, with correlated
decisions within each.

## Numerical qualifications

For the five edit-based policies the reader checks frozen tensor and
normalizer commitments, reconstructs 72 edits and a first-occurrence
mask per decision, compares two likelihood reductions, and verifies
the selected edit, all offer scores, feature and bank hashes. Variance
uses distinct edits. Two input summaries of edit scores, maximum and
standard deviation, include duplicate positions. The unconstrained
maximum fell on a duplicate in 11 Horizon, 13 Myopic and 9 Scrambled
decisions. The selected edit always passed the mask.

Forty eligible slopes below 1e-12 in magnitude were exactly zero by
integer likelihood products. The stored calculation gave 13 negative
signs among them. Setting these small slopes to their exact zero changed
13 ranking vectors and no winning edit or action. No committed forecast
for the original word moved by more than 1e-10 in that check.

Joint integrates over all 256 replies. The reader conditions local gains
with integer likelihood products, retaining shared calibration and
mechanism. The binary64 receipt order reproduced every state hash,
probability, score and choice. Independent summation matched information
within 1e-12 but had another first maximum on four menus. Summing
individual-tick information would give a different maximum on 101.

For each of the 47 top pairs within 1e-12, the reader compares sorted
integer mixture numerators and weighted binary noise counts. Equal
spectra prove equal joint information for three pairs. For the other 44,
60-digit decimal entropy calculations favor the recorded choice on all
four summation disagreements. They favor the alternative on **nine
other decisions** by at most 8.96e-17 nats, all on Keep or Invert at
orders 26 through 32. The operational Joint maximum thus depends on
floating point even with exhaustive conditioning. The decimal calculation
uses high precision without certifying an interval. The tie receipt
lists group, case, one-based order, recorded pattern, independently
summed pattern, then where applicable the competing pattern and
recorded-minus-competing information in nats.

## Scope

The independent bases are `gauge_source`, `gauge_read` and
`returns_review` in this review directory. No producer or training
code is imported. The review uses the archived model hashes, local
frozen arrays, shared PRNG and PyTorch primitives. It preserves
operational summation order where the committed bytes require it.
The reviewer also worked on earlier gauge methods. This audit covers
only the six inquiry histories, with no training verification, solver
assessment or deployment scores. It cannot authenticate actual process
isolation or the wall-clock time of a commitment.
