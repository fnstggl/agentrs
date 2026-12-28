# Research state

**Current track (v3, since 2026-12-28 09:09 UTC): read `v3/CONTRACT.md`, `coordination/V3_CPU.md` (checkpoint, one page), then ledger entries V48 to V58 in `swm/results/swm3/investigation/FAILURE_LEDGER.md`.** Below the line is the finished discovery track.

| v3, last update 2026-12-28 19:45 UTC | |
|---|---|
| Question | Why does the learner gain less than conventional learners from further evidence, and which mechanism removes that? |
| Strongest learner | Competing similarities, solved exactly, revised by their own leave-one-out failures (`swm2/v3cpu/relations.py`), with a library of quantities written from the problems of an origin (`programs.py`) and operations invented in a learned space (`space.py`, `invent.py`) |
| What holds (registered development, `relate-dev`) | Lead at 32 rows over the conventional mixture .034 / .056 / .035 (tables / mechanisms / new ones); against a mixture with fitted input scales, which was missing, .027 / .045 / .018 (the last not above zero), and at 128 rows no lead is shown. On mechanisms revision by failures carries it. The trained rule of revision adds little when the state is carried |
| What does not | The lead does not grow with further rows of one problem against the strongest rival (-.112 / +.016 / -.004 from 8 to 32 rows); no reliable choice among own hypotheses from 32 rows of one problem |
| What experience adds (registered development, reproduced by an independent verifier) | `lives-dev` (V57): memory over problems of an origin +.05 to +.20 at 32 rows where there is structure to find; no advantage over a conventional learner with a memory of its own is shown; harm of .035 at a change of origin. `cultures-dev` (V56): an operation invented in earlier origins saves +.035 [.019, .050] in the next one; it is length and wave, not angle and nearer |
| Binding limitation now | Precision of what is invented (V58): with the right pairs known, the true operation would save another .137 at 32 rows. The space can express better operations than are found |
| Running | `stream-dev` (one unlabelled stream, R000041/F88), `relate-confirm` (registered confirmation of V54, amended before computing) |
| Next | Search again with the evidence of all origins of a word; notice a change of origin; confirmation on fresh salts and the six operations of `FRESH_OPERATIONS.json`; judge the GPU worker's T1, C1, C3, D1 submissions |
| Launch / read | `experiments/swm3/v3cpu/launch.py show`, `frozen.sh DIR run NAME`, `read.py NAME`, always from `swm/` with `PYTHONPATH=src OMP_NUM_THREADS=1` |

---

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Final numbers: `CONFIRMED.md` (rebuilt from raw records). Causes of failures: `FAILURE_LEDGER.md`. Order of events: `RESEARCH_LOG.md`.

_Last update: 2026-12-26 20:00 UTC, iteration 7. The audit is complete (exit 0), the report is `REPORT.md`. After the freeze of 11:38 UTC (`FREEZE.json`) and the second freeze of 15:19 UTC (`FREEZE2.json`, doubt)._

## Strongest learner

`main.calm.s0..2` (kind `whole`): activations and a form of laws, both learned across 2,200 practice worlds, a closed-form belief inside a world, and learned revision of old evidence. Three trainings. The stages of its training are Claude's engineering.

| On final worlds, mean log error over 1 to 10 runs, positive = better | Difference | 95% interval over laws |
|---|---|---|
| against the best engineered learner, practised laws | +1.04 | 0.75 to 1.40 |
| laws and combinations never practised | +0.59 | 0.40 to 0.78 |
| three other simulators (only three, so weak evidence) | +0.31 | 0.01 to 0.49 |
| Crucible worlds | **-0.56** | -0.69 to -0.42 |
| the learned form of laws, at equal training | +0.35 | 0.28 to 0.42 |
| doubt about the own experience: Crucible worlds / practised laws | +0.22 / -0.015 | 0.15 to 0.33 / -0.04 to 0.00 |

It reaches the error the engineered learner has after ten runs after two runs (practised laws) or four (new laws).

## What binds now (established by controlled replacement)

1. **Training steps.** With worlds and laws fixed, 1,800 more steps still improve worlds with laws never practised by 0.17 (F21), and the adequacy grids still improve with steps for two of three kinds of learner. More worlds (64 to 2,200) and more laws (8 to 16) at fixed steps add nothing that can be told from chance there (F20).
2. **Functions for a new law come only from that law.** Growth inside one world fails (-0.04, F10). 8 worlds of the law give +0.37, 32 give +0.42, 128 give +0.52, familiar worlds stay as they were, and it works on unlabelled worlds. So the unit of representation learning is a group of related worlds, not one world.
3. **F19 Whole courses of new laws.** The learner predicts the next step of new laws better, but whole courses no better than the engineered learner once ten runs are in. Errors adding up is ruled out; missing functions are the supported cause.
4. **F17 Experience of the wrong kind.** In Crucible worlds the learner trusts experience that does not apply and is worse than the engineered learner (-0.56). Doubt repairs about 40%.
5. **F0 Choice of experiments.** Learned choice is slightly worse than the best fixed rule (-0.02). A privileged one-step planner gains 0.07 of J over random choice, so these worlds leave little room.
6. **F18 Real network training.** Physics experience does not help. The same compute spent on lab worlds is worth +0.26.
7. **F16 Self-improvement needs prior practice of the improver.** A blank or guessing improver gains nothing (-0.01, -0.02), one that first tried every change on two other learners gains +0.18 (0.12 to 0.24) at equal compute. It chooses from 24 changes written by Claude and invents none.

Tried and refuted in the last iteration: a start trained for quick adaptation (F21, -0.13 against ordinary practice).

## Next experiment (most valuable first)

1. **How far do steps carry?** `law` from scratch at 2,500, 10,000 and 40,000 steps on the same worlds, judged on laws never practised, whole courses included. About 8 CPU hours, jobs `V.build.judge,N.train.Z.law.*`. Decides whether new mechanisms or training is the better investment.
2. **Practise in self-found groups all the time.** Merge the unlabelled stream (`library.stream`) into ordinary practice: a new member whenever a group of recent worlds is explained badly, merged back into the shared start later.
3. **Improver with an open space of changes:** programs composed of typed parts instead of a list of 24.

## Running or open

Nothing is running. `REPORT.md`, section "Not done, and how to go on", lists what was not measured, with commands. `python -m swm2.discovery.audit` lists missing requirements.

## Resume

`$P` is a Python 3.13 with numpy, scipy, scikit-learn, torch (CPU), numba, statsmodels, matplotlib and pytest. Run from `swm/` with `PYTHONPATH=src`, one thread per process.

```bash
PYTHONPATH=src $P -m pytest -q tests/swm2/discovery
```

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py list "*"
```

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py go "N.train.G.*" 3
```

```bash
PYTHONPATH=src $P -m swm2.discovery.audit --fast
```

```bash
PYTHONPATH=src $P -m swm2.discovery.tables
```

Do not edit the modules listed in `FREEZE.json` without a line in `PROTOCOL.md`. Final worlds are spent: a changed learner needs a new freeze with a new salt. Raw records (`runs/`) and checkpoints (`artifacts/`) are ignored by git and vanish with the container. **In a fresh clone first unpack `discovery_records.tar.xz` (the owner has it) in `results/swm3/discovery/`**, otherwise the audit reports everything as missing. Without it everything has to be run again from the seeds.
