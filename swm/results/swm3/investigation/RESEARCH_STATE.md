# State of the v2 track

Updated 2026-12-27 20:14 UTC. Branch `claude/agentrs-rsi-v2`. The A40 worker runs the program since 07:00 UTC with a batched engine (`src/swm2/fleet`, `results/swm3/fleet/ENGINE.md`); a CPU worker does the inventor, the credit rule and memory on `claude/great-ptolemy-vzat1v` (`coordination/WORK_SPLIT.md`). Results of the A40: `results/swm3/fleet/RESULTS.md`, failures: `results/swm3/fleet/LEDGER.md`.

**Registered result (r1, one look, 64 new seeds):** every seed constructs a better training rule than the best of 393 searched fixed rules *of the same form of 12 numbers* (+0.0114 [0.0103, 0.0124], margin 0.005). Against a fixed rule with two more terms no lead is shown (+0.0020 [-0.0049, 0.0089], development, G24). The value of observing the training at home is +0.0032 [0.0023, 0.0042], below the margin: **not shown**. (RESULTS 4)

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

**Written update functions (RESULTS 7, G22 to G26, development):** best form at home (0.80 to 0.82), and still +0.011 to +0.016 ahead of the best fixed rule with the terms that practice had found; worst far from home (-0.0366 [-0.0508, -0.0224] against a fixed rule tuned for the condition). Switched off, the function costs 0.029 (sees) and 0.039 (never saw any) at home; elsewhere a cost is shown only for the sightless ones in `other` (0.025 [0.011, 0.038]). Its memory is worth less than 0.005 in every condition. Two thirds of its worth survive if it is replaced by a linear mixture of gradient, momentum and weight that changes with step and tensor, without memory; one constant mixture is not shown to keep half.

**Fixed opponents were too weak, and are not any more (G24, G26):** "AdamW" had no tuned decay in any table; the 12-number form lacks gradient/sqrt(v) and weight/rms(weights). The searched rule with relative decay, step size and strength tuned together, gains 0.007 [0.002, 0.013] over the searched rule tuned without it; nothing shows that the gradient term adds to it (G27, corrects G26). At one step size decay alone gains +0.016 [0.011, 0.021] (step 1.35) or +0.005 [0.003, 0.007] (0.75), and does not need longer movement (G29). **In the two unfamiliar conditions no researcher of any kind is shown to beat a fixed rule tuned for the condition.**

**Running (20:14 UTC):** lineages 0 to 7 of the registered recursion from weak first editors (roster of 48 committed before the first; no look before all 48); preparations for the main recursion; practice of the first of three groups of 64 researchers for the third look (`PREREG_CONFIRM3.md`, amendment 3: stronger fixed opponent, every input checked before the bank is loaded); a stronger search for that opponent.

**Next:** its digest, constant factors, full rehearsal, manifest and look r3; lineages 8 to 47 with replays; main roster; written functions and given terms after varied practice (G22, G25); then capacity runs that wait (d512, more steps, more rows, slots, depth). Old commands: `GPU_HANDOFF.md`; engine: `../fleet/ENGINE.md`.

**Resume:** `python experiments/swm3/handoff/verify.py UNPACKED_DIR`, then `run.py JOB...`. Claims are decided only by `python -m swm2.investigation.evidence`.
