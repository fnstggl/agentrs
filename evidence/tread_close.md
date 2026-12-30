# Retire navigation. The right movement graph survived, but the deployed graph lost it.

[Second registration](https://github.com/fnstggl/agentrs/blob/af5d946539464135cdcde014e2d708871943493e/evidence/tread_followup.md) · [Policy](lab/tread_plan.py) · [Paired results](tread_final.json) · [First study](tread_decision.md) · [Offline ambiguity analysis](tread_attribution.json) · [Exact counts](tread_bound.json)

G2 failed. Keep the original buyer for comparison and reject the extra planning here. New histories and terrains. Equal purchases, different routes. Percent correct on fresh routes after fitting an output table with no graph changes:

|Change|Original 16|Planning 16|Original 32|Planning 32|Restart 32 on planning evidence|
|---|---:|---:|---:|---:|---:|
|None|82.62|76.56|95.12|92.19|93.55|
|Relabel|84.38|77.15|94.73|90.04|92.38|
|Two commands|65.19|65.67|74.61|76.37|92.87|
|Three commands|68.75|64.45|80.57|73.24|92.38|

The proposal is to plan a second trip conditional on the outcome of the first. It spends 13.92 vs 0.85 CPU seconds on acquisition across the 128 development jobs. Partial timing only. It leaves *more* incompatible test answers mapped to the same state. The changes in error floor were +0.78 [−5.08,+5.86] and +5.86 [+0.39,+11.33] percentage points on two and three. Actual accuracy changes at 32 were +1.76 [−2.44,+7.32] and −7.32 [−12.79,−2.25]. Sharing the old passive 16 trips gives +2.05 and −7.71 points. The negative on three survives this control. At 16 the loss on keep and relabel violates the two-point tolerance. Intervals are exploratory paired resampling of eight complete histories.

## Why committing at 16 fails

This is diagnosis after all outcomes, never an input to the solver. Each arm is analyzed using only its own prefix. [First](lab/tread_bound.py) give an ideal reader the original command order, the actual family and the full movement distribution. Enumerate all accepted commands, grouping isomorphic wirings with their generation multiplicities. Count all consistent balanced aperiodic floor colorings out of 12,672 possibilities. This assumes random draws before host rejection and no knowledge of the RNG seed. The columns give cases with only one compatible movement graph given this extra information, out of 32:

|Panel and buyer|Two at 16|Two at 32|Three at 16|Three at 32|
|---|---:|---:|---:|---:|
|First original|10|29|13|29|
|Second original|5|29|9|29|
|Second planning|3|28|8|31|

A unique movement graph still leaves uncertainty in the colors. The posterior expected accuracy ceiling is conditional on this idealized prior and side information. It does not bound every realized sample. Even with privileges the expected score at 16 for the second planner is 76.62% and 77.35%. The environment has 180 distinct two-change movement graphs but only 12 three-change graphs under known initial command order. More edited commands need not mean greater difficulty.

[Next](lab/tread_attribution.py) check the actual candidate sets. The true behavior partition remains in the live search on **every** structural case at both caps. The reader retained a mean of 10.09 and 12.47 candidates for the new buyer at 16, dropping to 1.25 and 1.03 at 32. The part of the system still learning already contains a better explanation. Only the graph chosen at 16 can reach deployment. It combined alternatives on 4/64 altered jobs. Lookup weights cannot recover two conflicting answers in one state.

An offline uniform mixture over the same 560 possible motions, enumerating balanced aperiodic floor completions, scores 73.95% and 73.30% at 16 and 95.90% and 95.80% at 32 on planning data. This uses additional prior knowledge and continually updates a distribution. It is neither a single executable frozen graph nor an estimate of the isolated benefit of averaging. It cannot qualify for G2. The direct same-learner batch restart alone defeats the promotion claim. Exact chronological replay also reproduces the live result by construction at 16.

## Decision

Retire the source after this second test. Stop enlarging the table of mutually exclusive states. Test whether one shared computation can encode *independent* unresolved effects and let a cheap new readout use evidence about each. Count actual state, support, bytes and work, and compare with known linear realization methods. Do not weaken the restart baseline, advance E–H, or infer recursion or human performance.

## Reproduction

From evidence, with Python 3.12, NumPy 2.3.5 and a single BLAS thread:

```sh
d=$(mktemp -d)
for f in tread tread2; do cat "$f".txz.b64.* | base64 -d | tar -xJf - -C "$d"; done
python -m lab.tread_final "$d/tread2" | cmp - tread_final.json
python -m lab.tread_bound "$d/tread1" "$d/tread2" | cmp - tread_bound.json
python -m lab.tread_attribution tread_bound.json "$d/tread1" "$d/tread2" | cmp - tread_attribution.json
python -m unittest test_tread test_tread_host test_tread_plan test_tread_verify test_tread_bound
```

Fresh acquisitions use python -m lab.tread_compare H DIRECTORY/hH.jsonl per history then python -m lab.tread_compare grade DIRECTORY/h*.jsonl in an empty output directory. Timing varies. File keys in tread_attribution are panel prefix, change, buyer index and horizon. 841 is first, 842 is second. Arm zero is the main buyer, arm one is blind in the first and original active in the second. The second run preserves all predictions, candidate indices, root hashes, purchases, bills and all negative outcomes.
