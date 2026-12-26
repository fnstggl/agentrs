# Can a system learn to learn worlds from less evidence, and improve itself at it?

Report of 2026-12-26 on the research described in `RESEARCH_BRIEF.md` and `RESEARCH_DIRECTIVE.md`. Local CPU, 0 dollars, nothing pushed or published.

## Short answer

**Yes for worlds like those it practised, only in part for new ones, and no for worlds of another make.**

- In worlds with practised laws the learner needs **2 experiments** to predict new interventions as well as the best engineered learner does after 10. After ten experiments 6% of the variance is left unexplained, against 16%.
- For ten laws it never practised it predicts the *next step* better from the same experiments. **Whole courses it predicts no better** once ten experiments are done.
- In the Crucible worlds, written for another project, it is **worse** than the engineered learner. A learned doubt about its own experience repairs about 40% of that.
- Experience with simulated physics **does not help** with real network training.
- Self-improvement worked **once per lineage and in a small space**: an improver that had practised first found a better form of learner (+0.18). It chose from 24 changes I had written. Later rounds found nothing more.
- Nothing here supports gains of orders of magnitude.

![Unexplained variance after 0 to 10 experiments](LEARNING_CURVES.png)

## How it was measured

Code, checkpoints and claims were frozen at 11:38 UTC (`FREEZE.json`). Only then were the final worlds drawn. All learners get the same runs of the same worlds. Differences are in log error, positive = better: 0.1 is about 10%, 0.7 is half the squared error. Intervals are 95% over laws. The declared learner is the mean of three trainings. All results, with whatever outcome, are in `CONFIRMED.md`.

| Question | Difference | Interval |
|---|---|---|
| Declared learner against the best engineered one, practised laws | **+1.04** | 0.75 to 1.40 |
| The same, laws and combinations never practised | **+0.59** | 0.40 to 0.78 |
| The same, three other simulators | +0.31 | 0.01 to 0.49 |
| The same, Crucible worlds | **-0.56** | -0.69 to -0.42 |
| Whole investigations, practised laws (area under the error of whole courses) | **+0.14** | 0.11 to 0.17 |
| Whole investigations, laws never practised | +0.03 | -0.01 to 0.06 |
| Learned form of laws, equal training | **+0.35** | 0.28 to 0.42 |
| New member for a new law, 32 worlds of it | **+0.42** | 0.25 to 0.60 |
| The same without being told which worlds belong together | **+0.30** | 0.16 to 0.46 |
| Asking for an entity nobody measures, long predictions | **+0.36** | 0.22 to 0.62 |
| Doubt, fresh Crucible worlds (second freeze) | **+0.22** | 0.15 to 0.33 |
| Learned choice of experiments against the best fixed rule | -0.02 | -0.03 to -0.01 |
| Improver with practice, lineage against untouched ancestor | **+0.18** | 0.12 to 0.24 |

## What was built

A **learner** with two time scales. Slow: activations of pairs of entities, some with a memory of their own, and a form of laws that ties single effects together, learned over 2,200 practice worlds. Fast: a closed-form belief inside one world, updated after every experiment, with a learned rule for when old evidence no longer counts. Around it: members for new kinds of worlds, doubt, the question for an unmeasured entity, rules for choosing experiments, an **improver** that edits and retrains learners, 32 families of worlds, a laboratory of real small network trainings, and the audit. Details: `IMPLEMENTATION.md`.

Two other kinds of learner were developed beside it: a recurrent world model and learned fast weights. Both learn from evidence, and both stay behind the closed-form belief (by 0.32 and 0.49).

## The thirteen conclusions

| | Question | Verdict | Evidence |
|---|---|---|---|
| 1 | Learns unfamiliar mechanisms? | **Established for new laws in the same simulator, falsified for worlds of another make** | +0.59 for next steps, whole courses equal, Crucible -0.56. With shuffled outcomes or runs of another world the advantage is gone |
| 2 | Finds more informative experiments? | **Falsified** for the learned choice | 0.02 worse than a fixed rule. A planner that knows the truth gains 0.07 over random, so there was little to find |
| 3 | More knowledge from identical evidence? | **Established** for practised laws and for next steps of new laws | +1.04 and +0.59 on identical runs. The learned form of laws alone gives +0.35 at equal training |
| 4 | Builds reusable representations by itself? | **Established from groups of worlds, falsified from one world** | +0.42 from 32 worlds, +0.30 unlabelled, -0.04 from the runs of a single world. The ladder level stays *inconclusive*, because a member of another new law also helps a little (0.04) |
| 5 | Efficiency grows with experience? | **Established at first, then it stops** | 2,200 against 16 practice worlds: +0.56, on new laws +0.59. Beyond 64 worlds (new laws) or 256 (practised) no gain that a second training would not also show |
| 6 | Transfer between unfamiliar families? | **Suggestive** at best | +0.31 in three other simulators. In two of them the untrained architecture already beats the engineered learner, so experience is not the reason. Crucible speaks against it |
| 7 | Simulation helps real ML research? | **Falsified** for this test | physics start against random start: -0.03, -0.08, -0.07 after 24, 88, 264 lab worlds. The random start with four times the steps is 0.26 ahead |
| 8 | Useful changes to its own learning procedure? | **Established in a small space** | +0.18 at equal compute on two ancestors. Guessing (-0.02), a blank improver (-0.01) and retraining (-0.01) gain nothing |
| 9 | Improves the procedure that makes the changes? | **Suggestive** | after practice the improver makes better children than before, for four of four parents (+0.09). I arranged that practice. When it edited itself it got no better (-0.00, -0.01) |
| 10 | Continues across generations? | **Unsupported** | the first round of both lineages is accepted, rounds two and three never |
| 11 | Beats conventional training after total compute? | **Unsupported** | per world it computes 50 times longer (0.7 s against 0.014 s). Counted in experiments, its practice pays off after about 2,400 worlds with practised laws, that of a small version after about 90 |
| 12 | Gains of orders of magnitude? | **Unsupported** | largest factor: 1 instead of 10 experiments, in practised laws, against a learner without any experience |
| 13 | Evidence against the hypothesis? | **Established** | conclusions 2, 6, 7, 10, 12, and the plateau in 5 |

## What prevents it from being a much better learner

Each point was tested by replacing one part at a time (`FAILURE_LEDGER.md`).

1. **It is short of training steps, not of worlds.** 1,800 more steps on the same worlds improve new laws by 0.17. More worlds and more kinds of laws at equal steps do not (F20, F21).
2. **Functions for a new law come only from that law.** One world holds too little evidence, eight are enough to start (+0.37). A start trained for quick adaptation, my attempt to get around this, lost to ordinary practice (-0.13).
3. **It does not notice when its experience does not apply.** Doubt helps, but it only turns the wrong knowledge down and puts nothing in its place (F17).

Two of my own explanations were wrong and are recorded as such: that shared practice is wasteful because laws disturb each other (F15), and that variety of laws is what is missing (F20).

## Who found what

| Found by the learner or the improver | Designed by Claude |
|---|---|
| the activations and the form of the laws, from random weights | architecture, losses, the stages of training |
| when old evidence no longer counts, how far to trust its experience | that such a decision exists, and its options |
| which unlabelled worlds belong together, which member fits a world | the library and its rules |
| whether an entity is missing and where it is | the question itself |
| that `learned_form` is the change that pays, among 24, and that this carries over to other learners | the 24 changes, the practice of the improver, the test for acceptance |

The step from the first learner to the declared one (score -1.98 to -2.69 on development worlds) is Claude's engineering and no self-improvement. The two improver lineages are the only autonomous changes to a learning procedure.

### Improvers on the same parents, one round, same compute

| Parent | Blank | Guessing | After practice | Told the answer |
|---|---|---|---|---|
| `T.small.s0` | -0.012 | -0.033 | **+0.081** | +0.098 |
| `T.small.s1` | -0.042 | -0.038 | **+0.051** | +0.076 |
| `T.small.s4` | -0.023 | -0.016 | **+0.062** | +0.068 |
| `T.small.s5` | -0.012 | -0.011 | **+0.088** | +0.074 |

## Competence ladder

Levels 0 to 3 have worlds of their own that nothing else uses, the higher ones rest on the final worlds.

Shown: 0 (fit), 1 (constants), 3 (hidden state, delay, change), 9 (improve the own algorithm, in the sense above), 10 (improve the improver, by practice only). Inconclusive: 2 (a fixed rule does as well), 5 and 6 (large effects, but a control moved slightly too). Not shown: 4 (choice of experiments), 7 (other simulators, because of Crucible), 8 (network training).

## What to be careful about

- All worlds are small simulations with 3 to 8 entities. The new laws were written by the same author as the practised ones, in the same simulator.
- Three simulators and four Crucible families are few. Those intervals are rough.
- Self-improvement rests on two ancestors and one kind of accepted change.
- The learned form of laws was registered with unequal training (+0.61). The equal pair, promised and first forgotten, gives +0.35, and only that number is used here.
- After seeing results I made the audit stricter once and repeatable, and repaired one crash. Doubt was designed after the Crucible result and therefore tested on fresh worlds. Every change after the freeze is listed at the end of `PROTOCOL.md`.
- Some planned measurements were cut for time before anyone had seen them: rehearsal and the doses of 8 and 128 worlds cover five of ten new laws, the lab after 88 and 264 worlds has one training per arm.
- Variety of laws (F20), courses (F19) and quick adaptation (F21) are development results, one training per cell.

## Not done, and how to go on

| Open | CPU hours, about | Command after `$P experiments/swm3/discovery/run.py go` |
|---|---|---|
| How far do training steps carry, also on new laws? (recommended next) | 8 | `"V.build.judge,N.train.Z.law.*" 3` |
| Second trainings in the lab at 88 and 264 worlds | 3 | `"N.train.ml.*,ML.*.88.*,ML.*.264.*" 3` |
| Second lineage of the self-editing improver | 4 | `"X.self_improvement.small.learner.1,X.improver.small.learner.1" 1` |
| Adversarially made worlds (H12), improvers that invent changes (H15), a lineage improved inside the lab, whether each new member makes the next cheaper (H9) | | not built |

**Raw records (`runs/`) and checkpoints (`artifacts/`) are not in git**, as asked. A fresh clone holds the code, documents and tables, but its audit reports everything as missing. `discovery_records.tar.xz`, handed over with this report, holds all records, all learners and the frozen files. Unpacked in `swm/results/swm3/discovery/` it makes audit, tables and traces work again. Practice worlds are left out and can be made again from their seeds.

## Reproduce

Run from `swm/` with `PYTHONPATH=src`, one thread per process, `$P` = Python 3.13 with torch (CPU), numpy, scipy, numba, scikit-learn, matplotlib, pytest.

```bash
PYTHONPATH=src $P -m pytest -q tests/swm2/discovery
```

```bash
PYTHONPATH=src $P -m swm2.discovery.audit
```

```bash
PYTHONPATH=src $P -m swm2.discovery.tables
```

```bash
PYTHONPATH=src $P -m swm2.discovery.trace
```

The audit rebuilds every status from saved records, checks that ten deliberately broken learners are caught, and exits with 0 only if no required experiment is missing. It can serve as a Claude Code Stop hook (`python -m swm2.discovery.audit --fast --hook` blocks with exit code 2 and names what is missing). It is not installed.

## Where everything is

| Asked for | File |
|---|---|
| Results on final worlds, machine-readable tables, curves, transfer | `CONFIRMED.md`, `tables/*.csv` |
| Compute and memory | `COSTS.md`, `tables/costs.csv` |
| Hypotheses, failures, negative results | `HYPOTHESES.md`, `FAILURE_LEDGER.md`, `NEGATIVE_RESULTS.md` |
| Investigations step by step, lineages of self-improvement | `DISCOVERY_TRACES.md`, `IMPROVEMENT_TRACES.md`, `tables/lineage.json` |
| Order of events, protocol and all changes to it | `RESEARCH_LOG.md`, `PROTOCOL.md` |
| Where to go on | `RESEARCH_STATE.md` |
| Raw records and checkpoints | `runs/*.json`, `artifacts/*.pkl`, not in git, in `discovery_records.tar.xz` |
