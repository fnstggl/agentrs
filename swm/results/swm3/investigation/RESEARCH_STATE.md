# State of the v2 track

Updated 2026-12-27 13:26 UTC. Branch `claude/agentrs-rsi-v2`. The A40 worker runs the program since 07:00 UTC with a batched engine (`src/swm2/fleet`, `results/swm3/fleet/ENGINE.md`); a CPU worker does the inventor, the credit rule and memory on `claude/great-ptolemy-vzat1v` (`coordination/WORK_SPLIT.md`). Results of the A40: `results/swm3/fleet/RESULTS.md`, failures: `results/swm3/fleet/LEDGER.md`.

**Registered result (r1, one look, 64 new seeds):** every seed constructs a better training rule than the best of 393 searched fixed rules (+0.0114 [0.0103, 0.0124], margin 0.005). The value of observing the training at home is +0.0032 [0.0023, 0.0042], below the margin: **not shown**. (RESULTS 4)

**Development, no claim:** under transfer the value of observing grows, up to +0.021 when everything changes at once (64 pairs, RESULTS 6). Researchers that write their own update function reach 0.813 against 0.832 for the 12-number form and 0.847 for the best fixed rule; 1 of 64 seeds fails (RESULTS 7). Investigator: 3.4 M and 11.3 M numbers do equally well, longer reasoning adds nothing, better than tuned learners with 16 rows, worse than a forest on new kinds of functions with 64 (RESULTS 8).

**Order of work (owner):** P0 nested learning loop, P1 learns from the results of its own changes, P2 transfer to unfamiliar targets, P3 frozen-ancestor experiment, then invention, reasoning, memory, scale.

| Level | Object | Code | Learns from |
|---|---|---|---|
| 1 TargetLearner | small networks on real tables and invented functions | `nested.Targets` | its training rows |
| 2 Researcher | constructs a stateful learning algorithm for a fresh network, may run trials | `nested.Researcher`, `research` | independent loss of the fresh network, through the trials (second derivatives) |
| 3 Improver | the same network, editing a researcher or an improver | `nested.modify`, `Pupil(deep=...)` | research performance of the edited researcher (first order through its practice) |
| ModelGenerator | recurrent transformer writing specialists' weights and rule | `investigator.py`, `nested.Maker` | independent loss of the specialists |
| IndependentEvaluator | unseen targets, digest of its own code | `nested.IndependentEvaluator`, `exam.py` | nothing |

**Strongest development results (one seed each, no claim):** failure-conditioned inventor beats random programs at equal evaluations by 0.86 log units on unseen structures; a policy pays for an experiment without immediate value (0.093, the privileged plan); programs with state keep their quality at eight times the length.

**Main negatives:** the researcher shows no investigation and ties with a fixed rule with early stopping (ledger V8); the sequence inventor ignores failure on unseen structures (V9); I0 is not yet a competent editor; reasoning depth is idle; the credit rule prefers what was best in hindsight when outcomes are uncertain (V10). The first editor (512 steps) beats fixed rules on mixed recipients because it treats ages differently, but not tuned AdamW on untrained ones; neither a longer practice, nor a richer form of rule changes that (ledger G9 to G13).

**Binding limit now:** size of what an improver can gain. The judging of the lineages resolves about 0.001 (G12), but the whole preparation of an editor is worth 0.004 to 0.005 there. Under test: several recipients per lesson, practice edits as long as in the test. Positive control under way: lineages from a deliberately weak ancestor, where there is room to improve (development lineages).

**Next:** settle the preparation, search the fixed rules for this job (`opponents_line.py`), freeze the roster, lineages 0 to 47 with replays, verifier. Then a registered look at written functions. Details of the old commands: `GPU_HANDOFF.md`; of the new ones: `results/swm3/fleet/ENGINE.md` and the head of each script.

**Resume:** `python experiments/swm3/handoff/verify.py UNPACKED_DIR`, then `run.py JOB...`. Claims are decided only by `python -m swm2.investigation.evidence`.
