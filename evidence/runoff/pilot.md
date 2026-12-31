# Noisy runoff, D09 development

**Hold.** More search over the paid squared error does little here.
A better experiment helps. A single early graph still has to commit
to connections and capacities before many of the informative tests.
Proceed with the [experience intervention](learning.md). This is a
diagnostic setting with little room at the strongest fresh endpoint.

## What the measurements identify

[Two independent derivations](review/check_flows.md) and the
[flood construction](review/flood.md) suffice to recover all links
within 16 noiseless measurements. The starting count cannot distinguish
flooding different inlets with identical volumes. In the two-link
restriction, 1,944 models give only 1,404 different solo directions
under unknown scale. Joint tests separate all 1,944. The setup
has physical signal. Calibrating the correct graph with ten noisy
measurements sufficed on all 5,120 longer goals. That fit has access
to privileged structure.

There is no certainty on a finite Gaussian tape. Even if everything
except a sink capacity is given, distinguishing 5 from 6 with equal
priors at gain 0.85 has best possible error about 10.17% at 16
and 3.13% at 32, since no legal probe can change the count by more
than one in this pair. This concerns exact identification. Many
such mistakes leave predicted means within the two-unit tolerance.

## Goals within tolerance out of 1,024

Columns are the graph at 16, the same bytes refitted at 32, then
a full fresh construction at 32. All eight groups contribute under
each law. Coverage and variance use identical opening and solo
experiments. Flood is a separate adaptive particle design. The
profile and posterior rows within buyer reuse the very same data.

| Buyer | Solver | Direct | Transit |
|---|---|---|---|
| Uniform | Local search | 479 / 508 / 664 | 529 / 595 / 700 |
| Uniform | Profile | 479 / 508 / 664 | 516 / 593 / 700 |
| Uniform | Posterior | 710 / 734 / 771 | 689 / 712 / 819 |
| Coverage | Local search | 797 / 806 / 1019 | 747 / 760 / 1020 |
| Coverage | Profile | 787 / 808 / 1019 | 752 / 767 / 1020 |
| Coverage | Posterior | 763 / 772 / 1019 | 751 / 762 / 1019 |
| Variance | Local search | 679 / 700 / 1012 | 723 / 732 / 1004 |
| Variance | Profile | 710 / 735 / 1012 | 699 / 710 / 987 |
| Variance | Posterior | 743 / 751 / 1007 | 764 / 766 / 959 |
| Flood | Particles | 910 / 940 / 1020 | 905 / 931 / 1016 |
| Flood | Profile | 848 / 908 / 1019 | 941 / 962 / 1014 |
| Flood | Posterior | 896 / 918 / 1021 | 913 / 953 / 1015 |

The remaining observed room at the best fresh endpoint is three
and four hits respectively. The four additional decisions per 128
requirement applies to the comparison to no growth only. The
arithmetic comparison with the same number in the flood note is
context for sensitivity. Any real competitor still requires strictly
positive paired support at both budgets. This screen cannot establish
it. For example, the [complete table](summary.json) gives the raw
vectors and a common two-sided 95% Hoeffding radius of 1.8614 in
fraction units for all 26,105 within-law, same-deadline pairwise
contrasts. Clip each interval to [−1,1]. There are eight independent
groups conditional on a fixed algorithm tape. Precision is unresolved.

## Failure localization

* Coverage with local search recovers 17 and 14 of 32 directed links
  at 16, all 32 in each law after rebuilding. Of eight setups only
  two per law meet the 90% target at 16 and just one per law after
  refitting that graph. Every fresh coverage rebuild meets it.
* Flood particles at 16 already recover 30 and 32 of 32 links.
  Correct destinations alone do not ensure correct quantitative
  predictions. At 32 all links are correct and only one and three
  of eight setups have every capacity right.
* Across 240 local locks the full profile search improves paid
  squared error twice. Both are Uniform at 16, Local 82103 by 0.1314
  and Transit 82107 by 0.3681. Among the remaining fits, alternate
  explanations can predict differently at the same fit. On Uniform
  Local, posterior selection reaches 990 / 1013 / 1013 against
  421 / 454 / 890 for local search. A plain profile also harms
  Flood Local at 948 / 937 / 948. Retain every rival.
* Exact arithmetic changes 16 tied variance choices, all on mass
  controls, and one truly different tied local graph. At 82101
  Coverage Transit the deployed 111 / 113 could have been 117 / 115.
  Retain the binary64 results. See the [independent audit](review/check_panel.md).

## Work and reconstruction

Across four buyers there were 5,120 paid resets and responses,
29,060 ticks, 87,180 settings. Preflight separately used 400
readings and 2,000 ticks. The three local designs took 37.03 CPU
seconds buying, 84.08 locking, 26.92 grading. The flood buyer took
about 7.3 user seconds. Trial costs exclude setup and compilation.
The [independent conventional solver](review/envelope.md) represented
420 billion assignments for 320 prefixes and drew 983,040 conditional
samples. Selection and wrapper costs totaled 380.71 CPU seconds
and grading 21.79 seconds. Seventeen Uniform solves exceeded three
CPU seconds. Treat these as extra work. There is no equality of cost
claim. Full solver verification is limited to derivation, synthetic
checks, witness scores, conditional accounting and deployment. The
solver author contributed that check. No independent approval.

The complete local search including every ordered forecast digest,
the 4,320 deployment fits and all 40 flood trajectories matched when
replayed in reverse case order on recorded replies. This used
158.99 CPU seconds and no new information. The independent deployment
reader also recovered 2,053,471 intermediate D01 counts. A first
aggregation stopped on a local variable shadowing the logarithm.
The fix only changed report code. The two-inlet exploratory failure
and numerical limits of the solver are recorded in its note.

From evidence, with BLAS, OMP and MKL at one thread, use

```sh
python -m runoff.replay runoff/replay.json
python -m runoff.summary runoff/summary.json
python -m runoff.review.check_panel | cmp - runoff/review/check_panel.json
python -m runoff.review.envelope_check runoff | cmp - runoff/review/envelope_check.json
```

See [solver commands](pooled.md), the [preflight](review/check_flows.md)
and [flood notes](review/flood.md) for the other executable checks.
No retained-computation or late revision evidence on this screen.
No claims of superiority, replication or external review.
