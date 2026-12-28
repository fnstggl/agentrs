# V3 checkpoint of the CPU worker (read with v3/CONTRACT.md on every start, resume and compaction)

- **Contract:** commit `7be91ded8faa070829967f34deea04cdd273cc73`, digest `b5bc32016ba450da13cde7dbeae70da40f490240ac2e1b4bf5b1c45f70181be7`, role `cpu`, branch `claude/great-ptolemy-vzat1v`. Installed 2026-12-28 09:11 UTC, 23 of 23 contract tests passed.
- **Research question:** why does the learned investigator (V45: equal to the strongest conventional learner at 8 rows, 0.032 behind at 32) gain too little from 24 further observations, and which computation is missing?
- **Competing explanations:** (a) its beliefs are fixed before any prediction has failed; (b) one learning rule for all hypotheses; (c) it was trained on single evidence sizes, half of the time without any update; (d) refitted coordinates, not learning, move the 8-to-32 curve; (e) the children cannot express the structure that forests and mixtures use at 32 rows.
- **Last decisive result:** none yet under v3. V45 reran the writer at each size and therefore says nothing about one state that receives 24 more rows.
- **Jobs:** first persistent evidence fork AR31-01 in preparation (`swm/src/swm2/v3cpu`, `swm/experiments/swm3/v3cpu`). Older registered families run on frozen exports and stay separate.
- **Resume:** `cd swm; PYTHONPATH=src /root/venv/bin/python experiments/swm3/v3cpu/launch.py show`
- **GPU handoff AR31-01:** open, not yet written (needs an implementation commit).
- **Next discriminating experiment:** the eight-row fork over the trained writers of V45 with frozen transform: 24 new rows against replay, computation alone, locked structure, reconstruction, fixed topology and conventional learners.
