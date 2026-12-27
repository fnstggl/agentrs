# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration.

_Last update: 2026-12-27 16:45 UTC, iteration 8. Frozen 12:24:52, worlds drawn 12:24:53 (`FREEZE.json`, `DRAW.json`), amendment 1 at 13:54, **confirmation complete** 16:36 (458 of 458 jobs). Full audit: 8 repeated jobs, largest difference 0; 31 of 31 broken implementations caught, no false alarm._

## Where things stand

| Question | State |
|---|---|
| Confirmed (18 conclusions, `CONCLUSIONS.md`) | 2 supported: 4 (delayed value of experiments, puzzles), 9 (practice helps on unfamiliar kinds of mechanisms, +0.39 [0.22, 0.57]). 3 unsupported: 10 (transfer to real training), 16 (cheaper than conventional training with all costs), 17 (orders of magnitude). 13 inconclusive, most of them positive with an interval that touches the margin |
| Strongest learner | `grown.After` with the practised network `E4.kernel.s*` and four building blocks (`grown_base`). Practised programs harm on average (-0.13), learned trust takes back part of it (+0.08) |
| Strongest remaining baseline | `E4.hand` (hand-written pair terms, trained weighing); for real training tuned AdamW |
| Most important unresolved limitation | what the learner cannot say: a missing primitive written by a person is worth +0.68 [0.10, 1.12] in the next world, the learner's own invention +0.24 [-0.01, 0.55] |
| Evidence about its cause (E11, development worlds, after the confirmation) | not the search: four times the candidates +0.00, three inputs +0.00, learned recognition of what is missing (`seer.py`) +0.01 over its control. A person's program offered as the only candidate gives no more than the learner's own; in 31 of 60 worlds twelve random experiments hold too little evidence for it. Learners with a noise level fixed in training do not see the surprise at all |
| Running | E11.testing, E11.more: are experiments that test the learner's own suspicions, or simply more experiments, the way out? Then the open development jobs |
| Most informative next experiment | see E11 result; if tested suspicions help: confirmation on kinds of mechanisms written after its method is fixed (E12) |

## Resume

```
. <env>                                                                  # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list | sort | cut -c1-4 | uniq -c   # how much is open
python experiments/swm3/discovery2/run.py go "E11.*,TRACE.*,E*,G.*,A0.*" 4    # at most four processes on the machine; finished jobs are skipped, failed and interrupted ones start again
python -m swm2.discovery2.audit --full                                   # verdicts, repeated jobs, broken implementations
python -m swm2.discovery2.later                                          # jobs registered after the freeze
python -m swm2.discovery2.report                                         # tables, figures, traces, costs, deliverables, manifest
python experiments/swm3/discovery2/clean_checkout.py pack <archive.tar.xz> ; python ... test <archive> <empty folder>
```

After a restart of the machine nothing else is needed: a job counts as done only if its sealed record and every artifact it wrote are there, so the same `go` command picks up all open work. Frozen modules (`FREEZE.json`, key `code`) must not be edited; new work goes into new modules (`seer.py`, `later.py`) or into `report.py`.

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

## Not finished

Development queue (adequacy, diversity, ablations, longer histories, remaining improver trials; about 30 CPU hours at 16:45); E11 second step; `REPORT.md`; final audit, archive, clean-checkout test.
