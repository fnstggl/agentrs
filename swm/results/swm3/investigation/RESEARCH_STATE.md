# State of the v2 track

Updated 2026-12-27 16:26 UTC. Branch `claude/agentrs-rsi-v2`. The A40 worker runs the program since 07:00 UTC with a batched engine (`src/swm2/fleet`, `results/swm3/fleet/ENGINE.md`); a CPU worker does the inventor, the credit rule and memory on `claude/great-ptolemy-vzat1v` (`coordination/WORK_SPLIT.md`). Results of the A40: `results/swm3/fleet/RESULTS.md`, failures: `results/swm3/fleet/LEDGER.md`.

**Registered result (r1, one look, 64 new seeds):** every seed constructs a better training rule than the best of 393 searched fixed rules (+0.0114 [0.0103, 0.0124], margin 0.005). The value of observing the training at home is +0.0032 [0.0023, 0.0042], below the margin: **not shown**. (RESULTS 4)

**Registered result (r2, one look, 64 further pairs):** seeing the training is worth +0.0230 [0.0194, 0.0267] when depth, width, length, scaling and minibatch of the training all changed; +0.0046 [0.0027, 0.0065] in another unfamiliar combination (not shown to reach the margin 0.005); +0.0036 at home. The registered sentence: supported only where it was found. The +0.0114 over the searched fixed rule at home came out again (+0.0116). RESULTS 9; the reasons for the difference are being tested (`why.py`, ledger G18).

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

**Binding limit now:** what an improver can gain is small against what 480 problems resolve, and the lessons are noisy (8 times the problems per step: +0.0138, no cleverer combination of the same 8 lessons helps). From a weak ancestor one generation of self-editing gains +0.0095, later ones nothing at 64 steps (G16); whether that is saturation is open again (G19). As trainers of networks the descendants kept improving (G17, found after looking); the prediction for 16 steps per generation is being read.

**Next:** two outcomes per lineage (worth as improver, loss of the networks a descendant trains), each with its own searched fixed rules (`opponents_line.py`) and its own sentence; choose the recipe of the first editor (n8 or b8) and the steps per generation; roster; registered lineages 0 to 47 from able and from weak first editors, with replays. Then a registered look at written functions. Old commands: `GPU_HANDOFF.md`; engine: `../fleet/ENGINE.md`.

**Resume:** `python experiments/swm3/handoff/verify.py UNPACKED_DIR`, then `run.py JOB...`. Claims are decided only by `python -m swm2.investigation.evidence`.
