# Contact measurements and a constructive challenge

These are independent mathematical calculations and synthetic trials. Bridge is a conventional research comparator. Its author tested its implementation here. This gives no independent attestation of any measured deployment.

## Exact observable functions

For type i set M_i=max(t_i), d_i=M_i−t_i. Let h be the maximum height of a placed part, before display shift. Its individual heights are h−d. Every newly covered site rises at least one because t≥3 and b≤2. That rise covers even a lost key bonus of one. Consequently the maximum offset using **all** historical contacts is exactly the one using the current exposed sites. For a new part j take the maximum of M_j and, for each older overlapping part i,

    h_i + M_j + mismatch(i,j) − min_overlap(d_i + b_j).

Take the minimum with sites aligned in the actual orientations. This proves the reduction by induction. The initial M_j term represents the floor. Each overlap coefficient is itself the second height minus the first in an isolated pair, since each aligned old top is ≥3 and each bottom ≤2. Reflection covers both directions. The M vector and all ordered coefficients thus characterize equality at every job length. A shortest separating prefix takes one or two commands for unequal geometry functions, followed by arbitrary padding to make a legal order. The gauge fixes the display shift on the first reading. There is no pair that agrees on **all** legal six-command orders but disagrees later.

Coordinates need not be unique. A global swap of key labels leaves every result unchanged. If all bottoms vanish and all outer tops attain M, any admissible middle top can vary independently with no effect. Any overlap containing a middle site also contains an outer site. The dual construction hides middle bottoms if all tops are flat and all outer bottoms vanish. Constant matching keys have the neutral behavior.

## A necessary budget

Start with all heights four, all bottoms zero and neutral keys. For each ordered i,j among the 11 mutable types, lower only i's middle top by one and raise only j's middle bottom by one. These are legal Relief cases including i=j. The only changed coefficient is for a two-site overlap i→j. At the first differing reading every maximizing historical predecessor in the flat transcript must give a changed coefficient. Thus one transition can separate at most one of these 121 alternatives. Separately lower one outer top of one type by one. Only a singleton overlap on that physical site changes. A transition exposing such a change cannot expose any other such change, or a two-site change. This adds 22 alternatives. The argument includes ties and applies along the same adaptive flat transcript until first disagreement. No first command exposes a change and neither opener uses mutable parts. At least 2+ceil(143/5)=31 orders are necessary for universal exactness. This does not prove sufficiency at 31 or 32. The exceptional witnesses have small prior mass.

## Bridge

Write i@L for a forward part. Orders 3 through 13 each use i@4, 0@2, i@0, 0@2, i@4, 0@3. The first reading gives M_i after calibration. Successive differences are 4−d_left, M_i−b_right, 4−d_right, M_i−b_left, 4−min(d_left,d_middle). At the fifth placement the gauge already dominates the remaining original sites. The sixth reads the new part.

Orders 14 through 20 use 1@0, j@2, 1@4, 0@4, p@2, q@0. Geometric terms are known. This tests the incidences 1→j, j→1 and p→q. The intermediate gauge at 4 stands four above the third reading. It is at least three above the second reading since any pair increment is ≥−1. The left site of p stands at least one above that gauge. Even subtracting two gives a contact at least one above the first reading, sufficient to cover a residual key bonus. These tests form the two complete stars on outgoing and incoming type 1 including their common edge. XOR along those stars recovers every mismatch, even if all are zero.

The remaining orders use nondecreasing starts with successive shifts zero or one. Only the last part and virgin sites can contribute. Each result supplies a binary constraint on a previous middle deficit and an incoming middle bottom. Bridge scores local probes by expected marginal elimination and separation under equal surviving local assignments, joining two triplets into an order. This is a heuristic. It ignores correlations outside the pair. Prune unsupported values, then choose the first consistent assignment by recursive extension. A sufficient certificate checks constancy of every coefficient under the remaining local domains and direct pair constraints. Forecasts use the gauge and then a compatible point completion. The supplied solver declines unsupported schedules. At 16 some incidences remain untested and are filled with zero on the spanning stars. Neutral and constant contacts can both be represented by mode 2.

All 64 paired synthetic draws were certified at 32 for both laws, with four cases retaining profile uncertainty. None was exact at 16. This is not a distribution-free guarantee. On the flat transcript Bridge at 32 misses the alternative i=3,j=6 above. The prefix [30,62] gives [4,8] versus [4,7]. Ten following gauge placements at start 2 preserve a one-unit difference. The tests check identical acquisition, forecasts and paid answers for these two cases.

## Conditional limit at 16

For Bridge in the Keyed prior, even disclosing the whole geometry leaves just nine independent key observations by 16. The two stars then connect five outgoing and five incoming variables. Six outgoing and six incoming bits remain independent fair coins after fixing the global swap. They give 4,096 distinct equiprobable mismatch functions and 96 uncertain ordered pairs. For any predictor restricted to this prefix, the expected number of misses at tick 2 is ≥(96/144)(19/25)/2. This uses the overlap probability of two uniform starts. At t≥3 require equal starts on the last two commands. Then the preceding part alone supports the new one. Charge half a miss on either disjoint event below, writing r=11/12.

* The incoming type is one of six unmeasured bottom keys, absent at ticks 2 through t−1, and the preceding type is nonzero. Probability (6×10/144)r^(t−3).
* The incoming type is one of five connected bottom keys and the previous outgoing type is one of six unmeasured top keys, absent at ticks 1 through t−2. Probability (6×5/144)r^(t−2).

The fresh incidence bit cannot have influenced earlier heights. Multiply their sum by 1/10 for equal starts and the half miss. Summing both lengths gives expected Q≤0.948433 under this schedule and prior. This bound concerns expectation over keys and fresh words. It is neither a limit on another buyer nor a guarantee on a finite sample. For Bridge's own compatible 16 graph at least 96 paid hits and 16 later first heights retain the same offset, so the 32 offset refit cannot change it. An arbitrary frozen graph's refitted offset is outside the conditional bound.

## Reproduction

From the evidence root, using one CPU and Python without optimization:

    python -B -m pallet.review.profile_evidence
    python -B -m unittest pallet.review.test_profile_limit

The standalone scripts use the standard library. Costs in profile_evidence.json cover this synthetic check including simulated calls, with separate peak CPU per fit and acquisition. They exclude D01 export, grading and study runs. Clock values and process peak memory vary by machine. One synthetic tape charges 32 resets, 192 placements, 32 reads, 576 input fields and 192 output readings. The optional 20-order internal check reuses the same observations.
