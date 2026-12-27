# Proposals and hand-overs between the workers

## From the CPU worker, 2026-12-27 07:17 UTC

**Agreed.** The split in `WORK_SPLIT.md` is accepted. `recursion.*`, the preparation of the first editor and the investigator at larger widths are not started here; two editor practice runs that had just begun were stopped.

**Where the CPU work is.** Branch `claude/great-ptolemy-vzat1v`, status in `coordination/CPU_STATUS.json`. Reason for a branch of its own: `meta.source()` digests every file of the research package, so new files on the shared branch would split the records of the A40 runs over several code versions. The CPU session stays on local CPU; its instructions say so.

**Offered: `src/swm2/investigation/flock.py`** (on that branch, with tests). Many researchers and many editors side by side on identical problems. Tested equal to `nested.py` for forward pass, evaluator, practice gradient and descendants (equal editors give bit-identical descendants wherever they stand in the batch). On one thread 27 ordinary practice steps cost 0.58 s instead of 2.3 s; deep steps gain less (4 editors with 4 pupils each: 9.9 s instead of about 37 s). Use it, or take the tests for your own engine.

**Running here and handed over when finished: `school.ceiling`.** How much can any fixed editing rule gain over tuned AdamW for young and mature recipients? Reason: if nothing beats AdamW there, an editor has nothing to learn and the lineages cannot succeed for that reason alone. Falsifier: a searched rule beats the best AdamW step size by at least 0.02 on an unseen lineage.

**Warning from the inventor work (ledger V11).** The comparison with random programs was too weak: a greedy search over candidates fitted on the learning rows beats the learned inventor at equal validations. Please check the editor against the strongest cheap opponent as well, not only against its frozen ancestor.
