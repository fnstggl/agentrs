# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration.

_Last update: 2026-12-28 13:05 UTC, iteration 14. **Everything registered is finished:** 1,762 jobs of the first contract (458 confirmation, 1,304 development) and 1,271 later jobs (E11 to E21), all with valid records. Four confirmations: `CONCLUSIONS.md`, `SECOND.json` (E14), `ENCOUNTERS.json` (E18, with `BRIDGE.json` E19 and `CROWD.json` E20), `ARRANGEMENTS.json` (E21). `audit --full` exit 0. Nothing is running._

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
| **Kinds never met, made of familiar parts (E21, 30 arrangements, three alphabets of laws, confirmed)** | P1 to P7 supported (P7 trivially: among unlike kinds the learner stops using parts), P8 (half of the experiments) undecided at 2.1 [1.6, 2.9]. 5.1 to 2.4 experiments with 40 known arrangements, 8.0 to 3.9 in larger worlds. `parts` keeps laws channel by channel, `openness` learns from the own past how readily to believe in them |
| Boundary of that | parts smaller than one law per channel: 4.7 to 3.2 (prototype `blends.py`). A life in two environments leads to blind trust and harm in unlike worlds (-0.35 [-0.54, -0.19]); deciding world by world is no better than a fixed cautious mixture (prototype `repute.py`) |
| Price of practice | charged in full, paid back after 17 to 70 worlds of a kind, after 640 to 2,900 worlds with shared parts (`REPORT.md`, section 6) |
| Strongest learner | in environments of kinds or shared parts: `arrangements` with memory of `parts`; without a memory: `grown.After` with `E4.kernel.s*`, experiments chosen by `ceiling.sequence("doubt")`, trust `steady.Trust` (`T_E13.cut.s*`) |
| Strongest remaining baseline | the practised network trained further on the same kind (`encounters.tune`, 25 CPU minutes per kind); median of beliefs; for real training tuned AdamW |
| Current bottleneck | the learner cannot choose the form of what it keeps (whole kinds, one law per channel, or something smaller); and the present worlds leave too little room (5 experiments without memory, 1.4 if told the kind) |
| Next experiment | not registered yet: `REPORT.md`, section 8. **First step: measure an environment** that costs at least 50 experiments without experience and fewer than 5 when the parts are known; build no learner before that is shown |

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

Nothing that was registered. Known gaps, all named in `REPORT.md`: 13 of 18 conclusions are inconclusive and need new confirmation worlds; no comparison with people; real training only with very small networks; recognising the environment from the evidence is not shown.

Waiting for the owner's word: pushing this branch, a pull request, the next experiment.
