# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration.

_Last update: 2026-12-28 03:35 UTC, iteration 12. First confirmation complete (458 of 458, frozen 12:24, `CONCLUSIONS.md`). Second (E14) complete (`SECOND.json`). E15 to E17 complete. Third confirmation (E18, memory of mechanisms) running; E19 (sequence learning, cost) running._

## Where things stand

| Question | State |
|---|---|
| Confirmed (18 conclusions) | 2 supported: 4 (delayed value, puzzles), 9 (practice helps on unfamiliar kinds). 3 unsupported: 10 (physics to real training), 16 (cheaper with all costs), 17 (orders of magnitude). 13 inconclusive |
| Second confirmation (E14, 18 kinds written after the freeze) | S1 learned trust +0.10 [0.04, 0.19]; S2 trust against the median +0.04 [-0.0004, 0.08] undecided; S3 experiments where explanations disagree +0.35 [0.23, 0.47]; S4 both +0.41 [0.27, 0.55]; S5 practice +0.72 [0.47, 1.00] |
| What practice teaches (E15, E16, 39 kinds) | three quarters is knowledge about smooth systems in general (random worlds without mechanism +0.51 of +0.66); numbers of the prior alone +0.46 |
| What is missing (E17) | the learner does not keep mechanisms: 5.3 experiments for a kind it practised on 60 times, 1.4 if told the kind |
| New learner (E18, development) | `laws` (a space of whole laws per kind), `recall` (recognition by evidence, trust learned from own experiments), `sorting` (kinds found without names). Practice kinds 2.5 instead of 5.3 experiments; new kinds +0.38 [0.06, 0.82] after 16 worlds; without names +0.33. Weak on thresholds, delays, latches |
| Strongest learner before that | `grown.After` with `E4.kernel.s*`, experiments chosen by `ceiling.sequence("doubt")`, trust `steady.Trust` (`T_E13.cut.s*`) |
| Strongest remaining baseline | the practised network trained further on the same kind (`encounters.tune`, 25 CPU minutes per kind); median of beliefs; for real training tuned AdamW |
| Open now | E18 confirmation: `python -m swm2.discovery2.encounters` (rules K1 to K8 frozen in `FREEZE_E18.json`, draw `DRAW_E18.json`); E19: `python -m swm2.discovery2.bridge` (rules B1 to B3) |

## Resume

```
. <env>                                                                  # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list | sort | cut -c1-4 | uniq -c   # how much is open
python experiments/swm3/discovery2/run.py go "E18.c.*,E19.*,E18.*,TRACE.*,E*,G.*,A0.*" 4    # at most four processes on the machine; finished jobs are skipped, failed and interrupted ones start again
python -m swm2.discovery2.audit --full                                   # verdicts, repeated jobs, broken implementations
python -m swm2.discovery2.later                                          # jobs registered after the freeze (E11 to E19)
python -m swm2.discovery2.second                                         # verdicts S1 to S5 of the second confirmation
python -m swm2.discovery2.encounters ; python -m swm2.discovery2.bridge     # verdicts K1 to K8 (E18) and B1 to B3 (E19)
python -m swm2.discovery2.report                                         # tables, figures, traces, costs, deliverables, manifest
python experiments/swm3/discovery2/clean_checkout.py pack <archive.tar.xz> ; python ... test <archive> <empty folder>
```

After a restart of the machine nothing else is needed: a job counts as done only if its sealed record and every artifact it wrote are there, so the same `go` command picks up all open work. Frozen modules (`FREEZE.json`, key `code`) must not be edited; new work goes into new modules (`seer.py`, `later.py`) or into `report.py`.

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

Also frozen: the modules in `FREEZE_E14.json` and `FREEZE_E18.json` (key `modules`), weights included.

## Not finished

E18 confirmation (177 jobs, about 14 CPU hours) and E19 (30 jobs); development queue (587 jobs, about 32 CPU hours at 03:30, first one part of every study); in `REPORT.md` the E18 and E19 parts of section 5, development studies, sections 6 and 8, amendments to conclusions 2, 7, 9, 12, 16 to 18; final audit, archive, clean-checkout test.
