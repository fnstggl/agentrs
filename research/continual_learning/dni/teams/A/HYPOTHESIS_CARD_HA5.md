# Hypothesis card: H-A5, separability-triggered growth (STG). Proposed new id; the coordinator assigns the final one

Written 2026-12-10 ~06:45 UTC, after H-A4 failed (run fa5783412c41) and before any H-A5 run.

## Why this hypothesis

ITG's interference trigger isolated the wrong regime: 29 of 46 rotations, 10 of 54 permutations. On the same 100-task
mix seed 0, the evidence splits by regime:

| system | final | perm | rot |
|---|---|---|---|
| dense 1.8M + replay (D-1000, run 8fc485452cd9) | **0.856** | 0.821 | **0.897** |
| NC-route (router + fresh columns, run cfeeda65db5a) | 0.773 | **0.868** | 0.662 |
| ITG | 0.746 | 0.795 | 0.689 |

So the best of the two families differs by regime. The premise of H-A4 was "isolate only where separable". This card
tests that premise with the trigger measuring **separability itself** instead of interference.

## Claim

**STG** works as follows:
- train the new-vs-old discriminator first;
- if its conformal gate is fully open on ≥ θ = 0.9 of the new task's training inputs (the task is separable from
  everything old), learn the task in a certified column and leave the trunk untouched;
- otherwise update the replay trunk on it and add a gated trunk pointer (as in ITG).

On the 100-task mix, seed 0, STG beats **both** D-1000 and NC-route by ≥ 0.02 final accuracy.

## Fixed in advance

- θ = 0.9.
- Everything else is identical to the ITG run: trunk 1000, replay of trunk-served buffer-train halves, 100-image
  buffer per task, columns without laterals, band 0.5, disc wd 0.1, 10 epochs, summable α schedule.
- α is now reported as α_eff.
- One run (seed 0). Seed 1 only if B1 holds and time remains.

## Killer baselines and outcome branches

The killers are D-1000 (dense + equal-byte replay, 1.8M) and NC-route. STG's total params will exceed 1.8M. An
equal-total dense arm is needed only in B1.

- **B1:** STG ≥ max(0.856, 0.773) + 0.02 = **0.876**, and column-served forgetting ≤ 0.01. Then run the equal-total
  dense arm if time allows; otherwise report as "beats 1.8M dense + replay, equal-total pending".
- **B2:** within ±0.02 of 0.856. Tie: no accuracy merit.
- **B3:** < 0.836. Refuted.
- **Diagnostics:** the number of permutations and rotations sent to columns (predicted: ≈ all permutations, ≈ no
  rotations); trunk-served forgetting; α_eff sum.

## Budget

About 20 CPU-min on CPU 48, shared with the running H-F1 control.

## Changes after the card was written

1. **06:47.** The first seed-0 run (`--pointer_vs all`, i.e. the ITG trunk pointer) was **stopped at task 29**. It
   had not been recorded.
   - Trunk-served rotations were acquired at only 0.60-0.69, against about 0.91 for D-1000.
   - Suspected cause: the trunk pointer's gate is certified only against ALL old inputs, so on overlapping rotations
     it opens on just 11-19 % of inputs. The rest falls through the chain to perm columns, whose gates are
     uncertified on future inputs.
   - Change (pointer v2, `--pointer_vs col`): the pointer's discriminator is trained against **column-served**
     buffers only and calibrated on their held-out halves. The route goes back to the trunk unless the input lies in
     a certified column region, so column protection is unchanged.
   - A seed-1, 14-task smoke run showed little capture with either variant: weight on columns 0.014 vs 0.000,
     rotation accuracy 0.777 vs 0.779. So capture may not be the whole cause.
   - run.py now reports the trunk-served tasks' weight on columns and their trunk-alone accuracy, to settle it.
   - θ and everything else are unchanged.
   - The same pointer issue may have depressed ITG's trunk-served tasks (run fa5783412c41). ITG's main finding (which
     tasks the trigger isolated) does not depend on it.

## Outcome: branch B3, refuted (discovery)

| system (100-task mix, seed 0) | final | perm | rot | forgetting | total / active | run |
|---|---|---|---|---|---|---|
| STG (pointer v2) | 0.816 | 0.865 | 0.758 | 0.013 / 0.19 | 11.6M / 4.4M | 597d19959eec |
| D-1000 dense + equal-byte replay | **0.856** | 0.821 | **0.897** | 0.051 / 0.18 | 1.8M / 1.8M | 8fc485452cd9 |
| NC-route | 0.773 | **0.868** | 0.662 | 0.013 / 0.29 | 9.0M / 0.17M | cfeeda65db5a |

Diagnostics:
- The split was as predicted.
- Column-served forgetting is 0.003, the certified fraction 0.989 and integrity 0.0. Σα_eff is reported in the run
  json.
- Trunk-served capture is 0.29: trunk alone 0.879 vs model 0.758.

The equal-total dense arm was not run (B3).
