# Research log, cycle 2

- 2026-12-26: directive saved word for word. Source of the first cycle read; defects listed for `PREVIOUS_EXPERIMENT_AUDIT.md`.
- 2026-12-27 00:30-01:45 UTC: 60 program families and 11 independent simulators; typed graph language with memory; program learner, network of pair functions, hybrid, invention and library; one-surprise pilot.
- 01:46: observed range of a world is handed to the learners as `size`, so all scale the same way. First E4 and pack records predate this change and were moved out of the record folder; the jobs run again with the final code.
- 01:48: `ml.py`: real training of small networks as a world; agreement with reference SGD, momentum and AdamW within 1e-6.
- 01:50: `targets.py`, `improve.py`: practice learners whose rules are programs, and the improver whose own rules are programs.
- 01:55: headroom of the practice learners measured; runaway paths found and repaired (failure ledger).
- 02:00-02:45: first cycle rebuilt from its records and its old code run on small cases (A0.*): no credit at 1, 9, 10 runs confirmed; revision harmed every held-out law on average (-0.08) and more at 16-32 runs; 14 of 60 improver edits changed nothing; text windows occurred in training and test (7 %), now removed.
- 02:45-03:05: supervisor, broken implementations, tests. Rules and margins of the 18 conclusions written. Confirmation plan: 24 kinds of mechanisms, 7 real data/architecture pairs and 3 improver targets nobody has looked at; the worlds are drawn after the freeze.
- 03:00: added baselines without learned features (`fixed.py`), update rules found by E8 in real training (`rules.py`), surprise with only 2 or 4 experiments (`E3.surprise_few`).
- 03:05-03:30: what binds the learner (failure ledger): its fixed list of functions. New: `kernel.py` (belief whose size follows the evidence), `grown.py` (the same inside the integrated learner), `attend.py` (Transformer over the evidence), `sequence.py` (small Transformer and GRU trained from scratch in each world), `limits.py`. The learner under test for conclusions 1, 2 and 9 is set before the freeze, on development worlds only.
- 03:58: the machine restarted; four running jobs were lost and started again (`kernel_plain`, `kernel_scratch`, two waiting ones). Finished records and artifacts were not touched.
- 04:05: `E4.kernel.s0` finished: better than the network of fixed size on new laws of the 40 practised kinds, +0.11 [0.04, 0.19]; on the 11 unfamiliar kinds +0.03 [-0.10, 0.18] over 1-12 runs; gain from 12 to 48 runs there +0.49 [0.20, 0.93] instead of +0.18. (Corrected at 05:25: the first version of this line and of the state file called the 40 practised kinds unseen.)
- 04:15-04:50: inside the integrated learner the growing network halved the value of inventions. Cause: capacity was sized before the explanation. New order (`grown.After`): explanation first. Restores the value.
