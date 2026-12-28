# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration.

_Last update: 2026-12-28 08:20 UTC, iteration 13. First confirmation complete (458 of 458, `CONCLUSIONS.md`). E14 (`SECOND.json`), E18 (`ENCOUNTERS.json`), E19 (`BRIDGE.json`) and E20 (`CROWD.json`) complete. Fourth confirmation (E21, laws kept part by part) running: frozen in 767e6a46, new alphabets de32c94a, drawn._

## Where things stand

| Question | State |
|---|---|
| Confirmed (18 conclusions) | 2 supported: 4 (delayed value, puzzles), 9 (practice helps on unfamiliar kinds). 3 unsupported: 10 (physics to real training), 16 (cheaper with all costs), 17 (orders of magnitude). 13 inconclusive |
| Second confirmation (E14, 18 kinds written after the freeze) | S1 learned trust +0.10 [0.04, 0.19]; S2 trust against the median +0.04 [-0.0004, 0.08] undecided; S3 experiments where explanations disagree +0.35 [0.23, 0.47]; S4 both +0.41 [0.27, 0.55]; S5 practice +0.72 [0.47, 1.00] |
| What practice teaches (E15, E16, 39 kinds) | three quarters is knowledge about smooth systems in general (random worlds without mechanism +0.51 of +0.66); numbers of the prior alone +0.46 |
| What is missing (E17) | the learner does not keep mechanisms: 5.3 experiments for a kind it practised on 60 times, 1.4 if told the kind |
| Memory of kinds (E18, 30 kinds, confirmed) | K1 to K7 supported, K8 (half of the experiments) undecided at 2.4 [1.7, 3.3]. 5.3 to 2.2 experiments after 16 earlier worlds of a kind, 2.1 from an unnamed heap |
| Kinds never met (E20, confirmed) | more remembered unlike kinds do not make them cheaper: 69 against 10 -0.04 [-0.15, 0.07] |
| Sequences (E19, confirmed) | less error than a Transformer or GRU at 1/67 of the CPU time with 8 demonstrations; the saving comes from exact calculation, which is known, practice adds accuracy |
| **Kinds never met, made of familiar parts (E21, rehearsal)** | `parts` keeps laws channel by channel, `openness` learns from the own past how readily to believe in familiar parts. 6.6 to 2.7 experiments with 40 known arrangements; five channels instead of three 5.3 to 2.7. In the unlike kinds of E18 openness closes by itself |
| Strongest learner before that | `grown.After` with `E4.kernel.s*`, experiments chosen by `ceiling.sequence("doubt")`, trust `steady.Trust` (`T_E13.cut.s*`) |
| Strongest remaining baseline | the practised network trained further on the same kind (`encounters.tune`, 25 CPU minutes per kind); median of beliefs; for real training tuned AdamW |
| Open now | E21: `python -m swm2.discovery2.arrangements` (rules P1 to P8 frozen in `FREEZE_E21.json`, draw `DRAW_E21.json`, 103 jobs `E21.c*`, `E21.unlike.*`) |

## Resume

```
. <env>                                                                  # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list | sort | cut -c1-4 | uniq -c   # how much is open
python experiments/swm3/discovery2/run.py go "E21.*,E18.c.*,E19.*,TRACE.*,E*,G.*,A0.*" 4    # at most four processes on the machine; finished jobs are skipped, failed and interrupted ones start again
python -m swm2.discovery2.audit --full                                   # verdicts, repeated jobs, broken implementations
python -m swm2.discovery2.later                                          # jobs registered after the freeze (E11 to E21)
python -m swm2.discovery2.second                                         # verdicts S1 to S5 of the second confirmation
python -m swm2.discovery2.encounters ; python -m swm2.discovery2.bridge ; python -m swm2.discovery2.crowd ; python -m swm2.discovery2.arrangements     # verdicts of E18, E19, E20, E21
python -m swm2.discovery2.report                                         # tables, figures, traces, costs, deliverables, manifest
python experiments/swm3/discovery2/clean_checkout.py pack <archive.tar.xz> ; python ... test <archive> <empty folder>
```

After a restart of the machine nothing else is needed: a job counts as done only if its sealed record and every artifact it wrote are there, so the same `go` command picks up all open work. Frozen modules (`FREEZE.json`, key `code`) must not be edited; new work goes into new modules (`seer.py`, `later.py`) or into `report.py`.

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

Also frozen: the modules in `FREEZE_E14.json`, `FREEZE_E18.json` and `FREEZE_E21.json` (key `modules`), weights included, and `alphabet.py`.

## Not finished

E21 confirmation (103 jobs); development queue (497 jobs of the first contract, about 20 CPU hours at 08:13; largest: `E7.learner`, `E10.exam`, `E3.surprise_few`, `E9.exam`, `E8.trial`); in `REPORT.md` the E21 part of section 5, sections 1, 6 and 8, amendments to conclusions 8, 12, 16 to 18; final audit, archive, clean-checkout test.
