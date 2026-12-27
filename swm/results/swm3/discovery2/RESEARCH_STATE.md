# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration.

_Last update: 2026-12-27 20:35 UTC, iteration 10. First confirmation complete (458 of 458, frozen 12:24, `CONCLUSIONS.md`). Second confirmation E14 complete (54 of 54, frozen 19:01, `SECOND.json`). E15 running._

## Where things stand

| Question | State |
|---|---|
| Confirmed (18 conclusions) | 2 supported: 4 (delayed value, puzzles), 9 (practice helps on unfamiliar kinds). 3 unsupported: 10 (physics to real training), 16 (cheaper with all costs), 17 (orders of magnitude). 13 inconclusive |
| Second confirmation (E14, 18 kinds written after the freeze) | S1 learned trust +0.10 [0.04, 0.19]; S2 trust against the median +0.04 [-0.0004, 0.08] undecided; S3 experiments where explanations disagree +0.35 [0.23, 0.47]; S4 both +0.41 [0.27, 0.55]; S5 practice +0.72 [0.47, 1.00] |
| Strongest learner | `grown.After` with `E4.kernel.s*`, experiments chosen by `ceiling.sequence("doubt")`, trust `steady.Trust` (`T_E13.cut.s*`) |
| Strongest remaining baseline | median of the same beliefs; `E4.hand`; for real training tuned AdamW |
| Diagnosis | inventions fail because a fixed noise level hides the surprise (E11). A better choice of experiments saves at most a factor of 1.6 here (E12). Beliefs get worse with evidence: single experiments spoil them, and the learner cannot check itself beyond the length of its experiments (E13) |
| Open: what does practice teach? | E15 (`fields.py`): only about 50 numbers? only what all smooth systems share? Rules in `fields.RULE`. Variety is used up at about 20 kinds (E5) |
| Then | section 8 of `REPORT.md` depends on E15 |

## Resume

```
. <env>                                                                  # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list | sort | cut -c1-4 | uniq -c   # how much is open
python experiments/swm3/discovery2/run.py go "E15.*,TRACE.*,E*,G.*,A0.*" 4    # at most four processes on the machine; finished jobs are skipped, failed and interrupted ones start again
python -m swm2.discovery2.audit --full                                   # verdicts, repeated jobs, broken implementations
python -m swm2.discovery2.later                                          # jobs registered after the freeze (E11 to E15)
python -m swm2.discovery2.second                                         # verdicts S1 to S5 of the second confirmation
python -m swm2.discovery2.report                                         # tables, figures, traces, costs, deliverables, manifest
python experiments/swm3/discovery2/clean_checkout.py pack <archive.tar.xz> ; python ... test <archive> <empty folder>
```

After a restart of the machine nothing else is needed: a job counts as done only if its sealed record and every artifact it wrote are there, so the same `go` command picks up all open work. Frozen modules (`FREEZE.json`, key `code`) must not be edited; new work goes into new modules (`seer.py`, `later.py`) or into `report.py`.

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

## Not finished

E15; development queue (about 700 jobs, 40 CPU hours at 19:55, first one part of every study, repeats later); sections 5 (end), 6 and 8 of `REPORT.md`; final audit, archive, clean-checkout test.
