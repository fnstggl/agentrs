# D09 development registration for missing components

Original G2 in [INVENTION](INVENTION.md) and [TICKETS](TICKETS.md) remains binding. This is a new development challenge, not a replacement for failed experiments or an independent confirmation. Hold E through H. Do not change the historical ledger or use any sealed results.

## What changed

The first pilot at d636825 used a bank of partitions recovered from commissioning traces. An unknown local function could invalidate the entire set. At 30eb4b0 we added synthesis from contradictions, saved the interrupted screen (40 rows, donor unpack error) and repeated all 192 rows with the unpack fixed. Those histories 40–47 and 60–67 are development only. Neither a tie at saturation nor a gain over an empty candidate set counts. The new experiment gives competitors a fallback that can synthesize both internal gates from scratch. The old disagreement acquisition rule and the 3-input decomposition are engineering choices. The operational definitions of the latent bits, their bindings and the output maps are inferred. A new rule need not be outside the grammar.

## Fixed protocol before drawing the panel

Run lab.relay_trial for each integer history 600 through 631 with three serials 0 through 2. Include every recipient. Each history gets 20 earlier installations, 5,120 practice traces or 20,480 commands. Rebind the input pins by construction, without supplying the identity or wiring. Panel members comprise fork (one recurring part), bridge (two), alien (redrawn interior), transplant (rebind a donor part alongside another part), unchanged and relabeled. Chance overlaps count. Only the examiner can compare the donor to the true canonical function. A serial receives a fresh bank. The host pairs the donor and recipient. This is a test of reusable content within one synthetic family, not learned routing, cross-domain transfer or continual learning.

Start at eight traces of five commands. Offer 48 six-command tests per step. Observe a reply after the buyer commits, with a maximum of eight purchases. If it stops, freeze immediately and use independent passive traces for the remaining paid refit slots. Keep one graph at 16 and 32. Read 16 more fixed seven-command traces at the latter budget. Thus 40, 88 and 200 labeled command outcomes, including repeats. Fit two terminal labels from zero, retaining the partition including its truth masks. Also swap the first and final 16 traces for a cross-fit diagnostic. Serialize the actual program. Verify both budgets in clean processes. Sever the first internal connection (otherwise duplicate a direct input) then restore. Compare purchases when forecasts are frozen, suppressed, or lack the novel partition generator. These controls do not constitute a trained blind investigator.

Primary quality at 16/32 is accuracy over the contexts absent from all 32 traces, secondary over the entire 256. Pair within history and average the three serials. Bootstrap 20,000 whole history resamples with replacement (numpy default_rng 79351, percentile .025/.975). Require positive lower bounds in every structural panel at both budgets versus frozen-library empirical risk minimization and restart, including same evidence at actual stop, full cold at each budget, and larger exhaustive disjoint ternary search. Also report no growth and a random consistent selection. Require that the severed graph loses the advantage, restoration recovers it, and control minus learner upper bounds on keep and relabel are below .02. No promotion without matched work, genuine nonsaturated structural witnesses and independent verification. Account for trial CPU and peak memory separately. Comparators get the same prior where applicable and the same labels. No enforced wall-clock cap or all-in efficiency claim. The at-stop cold solver can reconstruct exactly the same hypothesis set by intersecting constraints. Expect no G2 pass if this explains the result.

## Secondary mechanism test

Does handing over the single induced internal rule help on the next installation before its first purchase? Primary for this diagnostic only is accuracy on all contexts unseen at eight (remove the first eight traces only, no mask based on subsequent choices). Compare to removing it, swapping in another equally practised donor and the exhaustive solver without a bank. Give all three bank arms the exhaustive fallback on empty support. Require positive lower bounds against all three together. Also report exact recovery, novel admission, downstream use, equal-size swaps, full accuracy and persistence at 16/32. A benefit only at eight is a prior advantage, never a G2 pass. If restart ties again, retire this proxy for restart superiority. Do not weaken restart or tune the panel.

## Reproduction

From evidence, use Python with NumPy and a C++ compiler. Each output file must be new.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -fPIC -shared -o lab/relay_library.so lab/relay_library.cpp
python -m unittest test_relay_verify test_relay_grow test_structure_gate
mkdir /tmp/relay_fixed
seq 600 631 | xargs -P 7 -n 1 sh -c 'python -m lab.relay_trial "$0" 3 /tmp/relay_fixed/"$0".jsonl > /tmp/relay_fixed/"$0".bill'
```

For prior development records, decode each .jsonl.gz.b64 with base64 -d and gzip -dc. Run the old pilots at their original commits. The abort and retry share cases and must never be pooled.
