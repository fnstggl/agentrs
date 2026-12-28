# Preregistration: does research on real training improve itself from generation to generation?

Written 2026-12-28 03:15 UTC. Known: `PREREG_TRIALS.md` is decided (V39); the same experiment on its twelve youths (seeds 1001 to 1012, V40). Confirmatory: **twelve fresh youths, seeds 1101 to 1112**, none generated. The examination (88 targets, seed 2000) is the one already used; no setting was chosen on it, but the claims below were written after seeing it, so only the youths are new.

**Youth:** 144 made-up targets (four kinds of dense problems), 256 update rules each trained once from a fresh start. Cut into four parts of 36 targets.

**A generation:** somebody chooses 16 rules for every target of its part (576 trainings, rule of Thompson with fixed knowledge). **A fresh learner, that knows nothing else, learns its list of rules from these outcomes only** and is examined on networks on real tables, convolutional and recurrent networks (regret after 1, 2, 4, 8 experiments, every kind counts the same). So the learner measures the worth of the chooser. Each youth is lived in 40 orders of its targets; the unit is the youth.

**Choosers of the same part:** random (I0); frozen ancestor (knows the first part, chosen at random: I1); descendant (knows its whole line, every part chosen by the generation before: I1, I2, I3); equal ancestor (a line whose parts were all chosen by I1, as many trainings known); random experience (as many trainings known, all chosen at random); told (all outcomes of all earlier targets).

| Claim, third generation | Comparison | Margin | Development | Expectation |
|---|---|---|---|---|
| the third descendant's experiments teach more than random ones | random minus descendant | 0.02 | 0.043 | SUPPORTED |
| more than its frozen ancestor's | frozen ancestor minus descendant | 0.01 | 0.013 [0.003, 0.022] | uncertain, rather SUPPORTED |
| more than an ancestor's with as many trainings | equal ancestor minus descendant | 0.01 | 0.005 | **UNSUPPORTED** |
| experience it chose itself makes a better chooser than as much random experience | random experience minus descendant | 0.01 | 0.002 | **UNSUPPORTED** |
| every generation is better than the one before | random minus I1, I1 minus I2, I2 minus I3, each | 0.01 | 0.030, 0.008, 0.006 | UNSUPPORTED |
| there is still something to gain | descendant minus told | 0.01 | 0.027 | SUPPORTED |

Decision: mean at least the margin and 95% interval above 0, **over youths (12) and over targets (88)**; UNSUPPORTED if one upper end is below the margin; else INCONCLUSIVE. Code: `evidence.claim_heirs`. Refused: other settings, one youth or one chooser under two names, another examination, incomplete lines.

**Recursive improvement is claimed only if the second, third and fourth claim hold together.** The second alone does not show it: the descendant has seen three times as many trainings as its frozen ancestor.

**Knowledge given by a person (Claude):** the 256 rules, how outcomes are turned into a list, Thompson's rule, that knowledge is handed on. **Learned:** which rules are worth trying.

**What a negative result would mean.** In a fixed set of update rules, better choices of experiments do not feed on themselves; how much was seen decides. It says nothing about research that creates new kinds of rules.

## Freeze (2026-12-28 03:15 UTC, before the first confirmatory run)

Code: export `0d7dddef5a71`, queue `queue_heirs.txt`, worker 17.
