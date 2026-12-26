# Results on the final worlds

Rebuilt from the raw records by `python -m swm2.discovery.tables`. Difference in mean log unexplained error, positive = the first named is better (0.1 is about 10%, 0.7 is half the error), 95% intervals over laws. *Shown* = lower end above 0, or above the margin named. *Against* = upper end at or below it. Worlds were drawn after the freeze and used once.

## Learning worlds

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| declared learner against the best engineered learner, practised laws | +1.044 | +0.746 to +1.404 | 220 | 11 | **shown** |
| the same on combinations and laws never practised | +0.590 | +0.396 to +0.781 | 240 | 14 | **shown** |
| the same in three independent simulators | +0.309 | +0.006 to +0.487 | 90 | 3 | **shown** |
| the same in Crucible worlds | -0.558 | -0.692 to -0.415 | 73 | 4 | against |
| the untrained architecture against the engineered learner, independent simulators | -0.333 | -1.578 to +0.315 | 90 | 3 | open |
| asking for an entity nobody measures, worlds that hide one | | | | | not measured |
| the same question in worlds that hide nothing (may lose 0.05) | | | | | not measured |
| doubt about the own experience, fresh Crucible worlds (second freeze) | | | | | not measured |
| doubt in practised laws (may lose 0.05) | | | | | not measured |

## Which mechanism

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| learned form of laws against none, equal training | +0.608 | +0.512 to +0.712 | 220 | 11 | **shown** |
| the same on laws never practised | +0.381 | +0.285 to +0.478 | 240 | 14 | **shown** |
| learned revision of old evidence, long predictions, all laws | +0.011 | -0.027 to +0.069 | 220 | 11 | open |
| activations grown inside one world | | | | | not measured |

## Learning from experience

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| 2,200 practice worlds against 16, practised laws, first guess not counted | +0.560 | +0.395 to +0.723 | 220 | 11 | **shown** |
| against 64 | | | | | not measured |
| against 256 | | | | | not measured |
| 2,200 against 16, laws never practised | +0.585 | +0.360 to +0.824 | 160 | 10 | **shown** |
| against 64 | | | | | not measured |
| against 256 | | | | | not measured |
| control: the same training with another seed | | | | | not measured |

## A new kind of world

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| after 32 worlds of a new law, other worlds of it | +0.418 | +0.249 to +0.595 | 160 | 10 | **shown** |
| after 8 worlds | | | | | not measured |
| after 128 worlds | | | | | not measured |
| start from experience against random start, same 32 worlds | | | | | not measured |
| familiar worlds with the new member (may lose 0.05) | -0.009 | -0.018 to +0.001 | 440 | 7 | **shown** |
| familiar worlds if the learner itself practises the new law | -0.561 | -0.805 to -0.355 | 440 | 7 | against |
| new member against rehearsal of all old worlds, new law | | | | | not measured |
| the same on familiar worlds (may lose 0.05) | | | | | not measured |
| control: a member of another new law | +0.036 | +0.004 to +0.070 | 160 | 10 | **shown** |
| ten new laws in one unlabelled stream | +0.301 | +0.156 to +0.455 | 160 | 10 | **shown** |
| familiar worlds after the stream (may lose 0.05) | -0.022 | -0.090 to +0.046 | 44 | 7 | open |

## Choice of experiments

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| learned choice against the best fixed rule, whole episodes | | | | | not measured |
| whole episodes against the engineered learner | | | | | not measured |

## Real network training

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| physics experience against a random start, 24 worlds | | | | | not measured |
| the same, 88 worlds | | | | | not measured |
| the same, 264 worlds | | | | | not measured |
| control: physics weights against shuffled ones | | | | | not measured |
| against a random start with four times the steps | | | | | not measured |

## Self-improvement

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| improver with practice: end of its lineages against the untouched ancestor, equal compute | +0.176 | +0.119 to +0.237 | 220 | 11 | **shown** |
| blank improver | -0.011 | -0.035 to +0.007 | 220 | 11 | open |
| guessing improver | | | | | not measured |
| improver that knows a good change | +0.213 | +0.142 to +0.288 | 220 | 11 | **shown** |
| control: the ancestor trained again with another seed | | | | | not measured |
| improver after its practice against the same one before, one round | +0.093 | +0.087 to +0.098 | 660 | 4 | **shown** |
