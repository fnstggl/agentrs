# State of the v2 track

Updated 2026-12-27 17:33 UTC. Branch `claude/agentrs-rsi-v2`. The A40 worker runs the program since 07:00 UTC with a batched engine (`src/swm2/fleet`, `results/swm3/fleet/ENGINE.md`); a CPU worker does the inventor, the credit rule and memory on `claude/great-ptolemy-vzat1v` (`coordination/WORK_SPLIT.md`). Results of the A40: `results/swm3/fleet/RESULTS.md`, failures: `results/swm3/fleet/LEDGER.md`.

**Registered result (r1, one look, 64 new seeds):** every seed constructs a better training rule than the best of 393 searched fixed rules (+0.0114 [0.0103, 0.0124], margin 0.005). The value of observing the training at home is +0.0032 [0.0023, 0.0042], below the margin: **not shown**. (RESULTS 4)

**Registered result (r2, one look, 64 further pairs):** seeing the training is worth +0.0230 [0.0194, 0.0267] when depth, width, length, scaling and minibatch of the training all changed; +0.0046 [0.0027, 0.0065] in another unfamiliar combination (not shown to reach the margin 0.005); +0.0036 at home. The registered sentence: supported only where it was found. The +0.0114 over the searched fixed rule at home came out again (+0.0116). **What it means is limited** (independent check and corrected development run, 17:30 UTC): most of the worth comes from trainings that end worse than they started, and one tuned constant factor on the step size of the sightless researcher does more than sight (-0.0126 [-0.0196, -0.0055]). RESULTS 9, ledger G18 and G21.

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

**Binding limit now:** what an improver can gain is small against what 480 problems resolve, and the lessons are noisy (8 times the problems per step: +0.0138, no cleverer combination of the same 8 lessons helps). Prepared editors are level with tuned AdamW at improving improvers, at 16 and at 64 steps (G20). From a weak ancestor one generation of self-editing gains, later ones nothing; the trace of compounding in G17 failed its prediction with 16 steps per generation (G20). No recursive improvement is claimed. That 64 steps saturate is not shown (G19).

**What practice on varied trainings brought (G21, development):** lower losses under unfamiliar conditions, and the researcher that sees now beats the best AdamW in hindsight there by 0.025 and 0.040; but its lead over a sightless one with one tuned factor is not shown (+0.0024 [-0.0052, +0.0100]).

**Written update functions (section 7, G22, G23, development):** best form at home (0.80 to 0.82), worst far from home (0.894 against 0.861 of 12 numbers and 0.850 of a rule searched there). The function carries the lead at home, its memory does not.

**Running:** first editors of the registered recursion (`PREREG_RECURSION.md`, amendments 13 and 14: two outcomes, own searched rules for each, all 48 lineages without a look halfway, prediction: none) and their rule searches; constant factors and a full rehearsal of the third look, then practice of its 3 x 64 researchers (`PREREG_CONFIRM3.md`, two amendments before any seed); practice against form (G22), what written functions compute (G23), longer varied practice (G21).

**Next:** roster, lineages 0 to 47 with replays; the same from weak first editors as positive control; manifest and look r3; then capacity runs that wait (d512, more steps, more rows, slots, depth). Old commands: `GPU_HANDOFF.md`; engine: `../fleet/ENGINE.md`.

**Resume:** `python experiments/swm3/handoff/verify.py UNPACKED_DIR`, then `run.py JOB...`. Claims are decided only by `python -m swm2.investigation.evidence`.
