# A new state fixes interactions and costs the learner its delay test

[Registered comparison](https://github.com/fnstggl/agentrs/blob/1fa7c9bef4586a1721b2381c1e6598cee06e2c21/evidence/propagation/contrast_plan.md) · [Raw summary](contrast_results.json) · [Counterexamples](witness.json) · [Acquisition and export](../lab/contrast.py) · [Grader](../lab/contrast_read.py) · [Original failures](decision.md)

**Recovery passes. Retention and G2 fail. Retire this host.** Keep the cold solver as a comparator. No promotion or broad efficiency claim. The original stage ledger is untouched.

## What changed

The learner measures how much two adjacent events depart from the sum of their separate bills. From those measurements it infers a signed numerical state to write after each event. On the next event, the generated graph reads that state and updates an accumulator. The program also carries the inferred delay equation. It contains both mechanisms when needed. The acquisition rule, rank-one factorization, test vocabulary, and compiler were supplied. There was no prior training on other devices. The ability to choose a smaller experiment budget was not tested.

Exact final bill accuracy (%). Each entry uses 16 rate draws and 96 evaluation streams per draw. A slash separates 16 and 32 readings. Fixed schedules can use the opening but no later responses for their choices. Cold uses the same readings as live, a separate least-squares temporal estimator and the shared context factorization.

| Case | Live | Cold | Fixed schedule | Isolated pulses | Cut context write |
|---|---:|---:|---:|---:|---:|
| Single predecessor |100/100|100/100|69.14/100|11.07/11.07|11.07/11.07|
| Shared predecessor |100/100|100/100|100/100|4.04/4.04|4.04/4.04|
| Signed predecessor |100/100|100/100|100/100|3.97/3.97|3.97/3.97|
| All active predecessors |100/100|100/100|100/100|4.04/4.04|4.04/4.04|
| Keep and inverted, each |100/100|100/100|100/100|100/100|100/100|
| Rolling |100/100|100/100|33.92/33.98|100/100|100/100|
| Reversing |100/100|100/100|100/100|100/100|100/100|
| Arrears |100/100|100/100|6.71/6.77|100/100|100/100|
| Delay plus rolling |3.97/3.97|3.97/100|3.58/3.65|100/100|3.97/3.97|
| Mixed reversal and signed context |100/100|23.37/100|32.03/100|3.97/3.97|3.97/3.97|

The four primary cases give 6,144/6,144 correct bills per cap. Each clears the paired lower bounds against pulses, context removed with refit, and a single disconnected write with the head unchanged. Restoring the graph reproduces its bytes and scores. The fixed schedule falls behind only on single predecessor among these four at 16 (+30.86 points [13.41,48.50] live advantage). Cold ties on every primary case. The mixed early lead over cold is +76.63 [58.46,93.95] and disappears at 32. The live temporal solver tries sparse integer completions where the batch algorithm rounds its minimum-norm solution. This simpler explanation survives. Replaying live from the observations reproduces the graph and choices exactly.

## Why the delay miss is decisive

The earlier pulse buyer solves all 16 delays. Live loses 96.03 points [94.92,97.07] at 16. Three probes now test adjacent pairs. At the freeze each event has been isolated at ages 0–3. Four measurements determine four prices. There is no fifth measurement to say how they recur. This is an information limit on these chosen observations, not a universal sample lower bound.

[After scoring](../lab/contrast_witness.py), construct both the live finite graph and the later cold cyclic graph from each transcript. Erase prices and fit both on the first 16 only. Both fit every observation exactly with identical prices on all 16 histories. Already recorded reading 23, one event and four idle steps, separates them in every history. On [89401](89401.json) finite predicts 0, cyclic predicts −3, observed −3. The finite graph with its initial prices misses 10 of the later 16 in every history. The other graph with its initial prices gets all 32 right. Refitting the wrong graph cannot create a missing feedback path. The intervention that would matter here is to predict where two still-plausible structures first disagree before the freeze. No retrospective graph substitution earns credit.

## Audit and costs

176 cases, 176 fresh Python interpreters. Within each case identical bytes share evaluations. 691 distinct within-case evaluations, each on 96 streams of 12, 20 and 28 commands. The separate reader reproduced correct counts and absolute errors via convolution plus pair sums and checked wiring with only head weights removed. Both caps use the same live wiring. The study used 25.02 parent and 32.83 child process CPU seconds, excluding subsequent analysis and development. On primary cases 16 readings took 28 commands and 32 took 110. The earlier buyer had longer probes. Timing and unique evaluation counts include shared work. No equal total work, trained blind, external verification or general architecture credit. Seed resampling used 20,000 paired draws. Cases share code and environmental assumptions. This is internal development evidence only.

From evidence with single-threaded BLAS run python -m unittest test_propagation test_contrast, python -m lab.contrast_read propagation and python -m lab.contrast_witness propagation. Regenerate into an empty directory with python -m lab.contrast_panel H DIRECTORY/H.json per H in 89401–89416. The two pilot records and draft failure remain. No further accounting panel.
