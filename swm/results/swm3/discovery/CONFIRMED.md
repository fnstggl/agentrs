# Results on the final worlds

Rebuilt from the raw records by `python -m swm2.discovery.tables`. Difference in mean log unexplained error, positive = the first named is better (0.1 is about 10%, 0.7 is half the error), 95% intervals over laws. *Shown* = lower end above 0, or above the margin named. *Against* = upper end at or below it. Worlds were drawn after the freeze and used once.

## Learning worlds

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| declared learner against the best engineered learner, practised laws | +1.044 | +0.746 to +1.404 | 220 | 11 | **shown** |
| the same on combinations and laws never practised | +0.590 | +0.396 to +0.781 | 240 | 14 | **shown** |
| the same in three independent simulators | +0.309 | +0.006 to +0.487 | 90 | 3 | **shown** |
| the same in Crucible worlds | -0.558 | -0.692 to -0.415 | 73 | 4 | against |
| the untrained architecture against the engineered learner, independent simulators | -0.333 | -1.578 to +0.315 | 90 | 3 | control: none |
| asking for an entity nobody measures, worlds that hide one | +0.359 | +0.215 to +0.621 | 21 | 6 | **shown** |
| the same question in worlds that hide nothing (may lose 0.05) | -0.002 | -0.005 to +0.000 | 60 | 6 | **shown** |
| doubt about the own experience, fresh Crucible worlds (second freeze) | +0.220 | +0.154 to +0.333 | 43 | 4 | **shown** |
| doubt in practised laws (may lose 0.05) | -0.015 | -0.040 to +0.001 | 66 | 11 | **shown** |

## Which mechanism

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| learned form of laws against none, equal training (4,000 steps each) | +0.352 | +0.284 to +0.423 | 220 | 11 | **shown** |
| the same on laws never practised | +0.215 | +0.149 to +0.283 | 240 | 14 | **shown** |
| with the longer training of the declared line (10,500 against 4,000 steps) | +0.608 | +0.512 to +0.712 | 220 | 11 | **shown** |
| the same on laws never practised | +0.381 | +0.285 to +0.478 | 240 | 14 | **shown** |
| learned revision of old evidence, long predictions, all laws | +0.011 | -0.027 to +0.069 | 220 | 11 | open |
| activations grown inside one world | -0.042 | -0.082 to -0.007 | 120 | 10 | against |

## Learning from experience

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| 2,200 practice worlds against 16, practised laws, first guess not counted | +0.560 | +0.395 to +0.723 | 220 | 11 | **shown** |
| against 64 | +0.178 | +0.110 to +0.260 | 220 | 11 | **shown** |
| against 256 | +0.047 | +0.011 to +0.084 | 220 | 11 | open: not beyond the second training (+0.037, -0.017 to +0.095) |
| 2,200 against 16, laws never practised | +0.585 | +0.360 to +0.824 | 160 | 10 | **shown** |
| against 64 | +0.093 | +0.016 to +0.184 | 160 | 10 | open: not beyond the second training (+0.033, -0.041 to +0.102) |
| against 256 | +0.026 | -0.018 to +0.073 | 160 | 10 | open |
| control: the same training with another seed | +0.060 | +0.003 to +0.115 | 160 | 10 | control: difference |

## A new kind of world

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| after 32 worlds of a new law, other worlds of it | +0.418 | +0.249 to +0.595 | 160 | 10 | **shown** |
| after 8 worlds | +0.371 | +0.119 to +0.628 | 80 | 5 | **shown** |
| after 128 worlds | +0.518 | +0.253 to +0.772 | 80 | 5 | **shown** |
| start from experience against random start, same 32 worlds | +0.967 | +0.673 to +1.315 | 160 | 10 | **shown** |
| familiar worlds with the new member (may lose 0.05) | -0.009 | -0.018 to +0.001 | 440 | 7 | **shown** |
| familiar worlds if the learner itself practises the new law | -0.561 | -0.805 to -0.355 | 440 | 7 | control: loss |
| new member against rehearsal of all old worlds, new law | -0.037 | -0.051 to -0.018 | 80 | 5 | against |
| the same on familiar worlds (may lose 0.05) | +0.096 | +0.076 to +0.119 | 220 | 7 | **shown** |
| control: a member of another new law | +0.036 | +0.004 to +0.070 | 160 | 10 | control: difference |
| ten new laws in one unlabelled stream | +0.301 | +0.156 to +0.455 | 160 | 10 | **shown** |
| familiar worlds after the stream (may lose 0.05) | -0.022 | -0.090 to +0.046 | 44 | 7 | open |

## Choice of experiments

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| learned choice against the best fixed rule, whole episodes | -0.021 | -0.033 to -0.008 | 66 | 11 | against |
| whole episodes against the engineered learner, practised laws (area under the error of whole courses) | +0.136 | +0.105 to +0.165 | 66 | 11 | **shown** |
| the same, laws never practised | +0.027 | -0.011 to +0.061 | 29 | 10 | open |
| the same, other simulators | -0.001 | -0.049 to +0.040 | 18 | 3 | open |

## Real network training

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| physics experience against a random start, 24 worlds | -0.030 | -0.062 to +0.001 | 72 | 4 | open |
| the same, 88 worlds | -0.077 | -0.107 to -0.035 | 72 | 4 | against |
| the same, 264 worlds | -0.066 | -0.091 to -0.040 | 72 | 4 | against |
| control: physics weights against shuffled ones | +0.607 | +0.514 to +0.701 | 72 | 4 | **shown** |
| against a random start with four times the steps | -0.259 | -0.276 to -0.242 | 72 | 4 | against |

## Self-improvement

| Comparison | Difference | Interval | Worlds | Laws | Outcome |
|---|---|---|---|---|---|
| improver with practice: end of its lineages against the untouched ancestor, equal compute | +0.176 | +0.119 to +0.237 | 220 | 11 | **shown** |
| blank improver | -0.011 | -0.035 to +0.007 | 220 | 11 | open |
| guessing improver | -0.017 | -0.029 to -0.007 | 220 | 11 | against |
| improver that knows a good change | +0.213 | +0.142 to +0.288 | 220 | 11 | control: difference |
| control: the ancestor trained again with another seed | -0.011 | -0.035 to +0.004 | 220 | 11 | control: none |
| improver after its practice against the same one before, one round | +0.093 | +0.087 to +0.098 | 660 | 4 | **shown** |
