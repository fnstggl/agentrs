# Protocol: a learner that can improve how it learns

Dated 2026-12-25, written before any code of this experiment produced a result. Parent commit `5c06c87`. Supersedes the world-discovery
brief for new work only; E0, E2a and E4 of `results/swm3/efficiency/PREREG.md` stay registered as they are and are neither run nor changed here.

**Question.** Can a learner discover the laws of unfamiliar physical systems, learn from that how to investigate other systems more
cheaply, and then improve the procedure that produces its own successors?

## Closest existing work and what is new here

- Closest implementation: `crucible/.../learners/meta_np.py` (a learned correction on top of an exact regression, so untrained = the regression).
  Its correction gained at home (+0.048, not significant) and **hurt unfamiliar families (-0.065)**. Kept: the start-at-the-fixed-rule design and
  the trained-against-own-untrained-twin comparison. New: what is learned is not a correction to predictions but how evidence sets the strength of each
  group of terms (and how fast old evidence is dropped), plus which experiment to run; worlds are simulators with state, not response tables.
- `swm2/gml_cru`: fixed experiments and a simple regression are kept as controls (the regression beat every learned arm there).
  **Scale audit:** `experimenter.py` normalises errors by the standard deviation of `hist + probe`, i.e. partly by the learner's own history. Harmless there (all arms saw identical
  data), wrong for agents that choose their data: a dull history would shrink the scale, a wild one inflate it. Here every score is
  normalised by a number computed from evaluator-only probes and never from a learner's history.
- Phase 8 cycles 11 and 12: compounding appeared only in worlds written in the learner's own language. Here the simulators are ordinary code (retarded
  forces, latches, finite-volume fluxes, real SGD) that does not import the learner's term language, and the overlap of the two is audited.

## Objects

- `World`: a simulator with hidden law. The learner sees a `Lab`: legal actions with prices, noisy measurements, public geometry (counts, time step, noise level).
- `L`: learner program (terms, structural hypotheses, update rule, probe selection, credit rule, invention rule) plus trained weights.
- `I`: improver program (diagnosis, proposal operators, trial allocation, ranking, learning from rejected edits).
- `M`: library of terms the learner invented, and compressed records of earlier worlds.

## Primary score

J = minus the normalised area under e(b), b = intervention cost actually paid, on the grid 0, 1, 2, 3, 4, 6, 8, 10.
e(b) = error of long rollouts on evaluator-only interventions divided by the error of "nothing acts" on the same probes (so e(0) = 1 for every learner that
starts from zero coefficients), each probe clipped at 3. Higher J is better. Separate and never merged: decision regret under a surprise goal, mechanism recovery, total compute.

## Rules

1. Engineered, learned and improver-generated changes are tagged as such everywhere. An engineered change starts a new labelled lineage.
2. The clean lineage is trained and selected on physics only and hashed before any learner score on live ML training is looked at. Pilot ML scores are written to a sealed file.
3. Splits are derived from hashed names. The seed salt of the final banks is drawn at the freeze, so no final world exists before it.
4. World eligibility is defined below, before learner results; rejected worlds stay in the audit file.
5. Every registered contrast is reported. Exploratory analyses are labelled.
6. $0, local CPU only. No push, no public submission.

## Eligibility of a world (fixed before learner results)

(a) finite trajectories; (b) step halving changes the probes by less than 5% of the probe scale; (c) *passive gap*: the zero-law prediction error on the probes is at
least 5 times the measurement noise; (d) *predictable*: starting from a state measured once with the lab's noise, the true simulator predicts the probes with e < 0.35.

## Deviations and disclosures (dated, newest last)

- 2026-12-25, before any learned component existed: an engineering check of the term interpreter printed the error of a *fixed ridge* on six pilot training-run worlds
  (0.8 to 1.4). Rule 2 speaks of learner scores; this was one. No design choice of the clean lineage uses it. From here on ML scores of pilot runs go to a sealed file.

## Disclosures added after the first freeze of this file

- **2026-12-25, reserved family touched by a plumbing check.** While testing that the neural agent runs at all, one `wake` world (independent engine) of the separate `unit` split was run with an *untrained* network. Its score (J -1.11, that is no knowledge) informed no decision. `wake` worlds of the confirmation split have not been simulated for any learner. The statement "no learner has been run on reserved families" is true from here on only for trained learners.
- **2026-12-25, new brief and directive.** The hypotheses and priorities of the first brief are replaced by `RESEARCH_BRIEF.md` and `RESEARCH_DIRECTIVE.md`. Detector thresholds in `detect.py` and claim rules in `audit.py` were written before any neural learner was scored with them.
- **2026-12-26, training lab touched by a plumbing check.** Four *untrained* neural learners ran one episode each on one training-lab world of the separate `unit` split, to see that the code runs. Only the number of runs and whether the score was finite were printed; the scores were neither shown nor stored.
- **2026-12-26, adequacy grid changed.** The grid written on 2026-12-25 used the first training recipe. Before any run of it was started it was replaced by `N.train.G.*` with the present recipe (whole futures, relative errors, spread of exponents), because that recipe is what the learners now use. The audit compares budgets only within one recipe. The "still improving" threshold (0.03) is unchanged.

## Confirmation plan (written 2026-12-26, before the freeze and before any learner was run on a reserved family)

**Declared learner.** `main` = `whole`: activations and learned form of laws trained in stages (`W.solve` 2,500 steps, `J.law` 1,500, `D.fine` 1,500, `main.law` 5,000), then learned revision of old evidence (`main.whole` 600, `main.calm` 400). Three trainings with different random numbers. Its history of stages is Claude's engineering; what is learned are the activations, the form and the revision rule.

**Data.** `confirm.freeze` stores hashes of code and checkpoints and draws the salt of all final worlds. Sets: `known` 220 worlds of the 11 practised laws, `combos` 80, `laws` 160 (10 laws never practised), `simulators` 90 (separately written programs), `crucible` 80. Every set is used once. A repaired bug after the freeze is recorded here, with everything it touched.

**Score.** Matched evidence: mean over 1 to 10 runs of log(unexplained share of rate variance in future interventions + 0.01). Long: the same for the error of whole predicted futures after 1, 3, 6, 10 runs. Intervals: 95% cluster bootstrap over laws, then worlds. Trainings are averaged per world. SUPPORTED = lower end above 0.

| Claim | Contrast | Set |
|---|---|---|
| C1 learns worlds better than the strongest engineered learner | `main` against `eng:net` | known |
| C2 the learned form of laws is what helps | `law` against `solve` (the first joint stage; `law` had more steps after it, so C2 is also reported on the equal-step pair `J.law`/`J.solve`) | known, combos, laws |
| C3 learned revision helps long predictions | `main` against `law` | known |
| C4 the advantage holds for unfamiliar laws | `main` against `eng:net` | combos, laws |
| C5 it holds in other simulators | `main` against `eng:net` | simulators, crucible separately |
| C6 predictions rest on correct evidence | shuffled outcomes, shuffled experiments, runs of another world, state reset | known |
| C7 more previous worlds make the runs of a new world worth more (first guess not counted) | `base` (2,200 worlds) against 16, 64, 256 worlds, equal steps; twin with 2,200 worlds as negative control | known, laws |
| C8 an entity nobody measures is found and used | long error with the decision to posit against without | known, bodies |
| C9 learned choice of experiments beats the best fixed rule | `learned` against the best of random, fixed, disagree (picked with hindsight) | whole episodes, known |
| C10 the system improves its own learning algorithm | end of a lineage against its untouched ancestor with equal compute | known |
| C11 the improved improver makes better children than its ancestor | same parents, same compute; positive control: an improver told a good edit | fresh worlds of the bench |
| C12 physics experience helps to learn real network training | physics against scratch and against shuffled weights, after 24, 88, 264 practice worlds | training lab, data sources and architectures not practised |
| C13 activations grown inside a world help with laws never practised, and removing them undoes it | grown against frozen; negative control: grown on an unrelated world | laws |

**Changes to the audit, before the freeze.** `PRIMARY` was (`rwm`, `fast`, `refine`, `revise`) and is now (`rwm`, `fast`, `law`): three computations trained from random weights. `refine` was dropped as a line of work when `law` proved stronger, `revise` lives on inside `whole`, which is judged by the claims of its own and by the training adequacy of `law`. The requirement per primary learner (3 budgets, 4 world counts, 3 widths, 2 rates) is unchanged. The ladder shows the declared learner instead of the alphabetically last one.

- **2026-12-26, controls of the ladder, after seeing levels 1 to 3 of four earlier learners on development data.** Level 1: the positive control was the engineered learner, which reached 0.84 with a bar of 0.90, so the level could never have been shown. New positive control: a fit that knows the form of the law (it needs to predict whole courses, not single steps). The engineered learner is now a fixed baseline, and the better of the two engineered rules counts. Bars are unchanged. All levels: a learner that passes its bar while a fixed rule does as well is now INCONCLUSIVE ("a fixed rule does as well"), before it was UNSUPPORTED. This applies to level 2, where the engineered rule with its hand-written memory feature already makes every decision right.

- **2026-12-26 09:00, before the freeze: the declared learner changes.** `main` was `main.calm.s0..2` (`whole`). It becomes `LB.main.s0..2`: the same shared learner plus 12 specialists per training that start from it, practise the kinds of worlds the learner itself found (150 + 350 steps each) and are chosen in a new world by left-out error on its own runs. Reason: failure F15 and the development result -0.153 (-0.198 to -0.112). No reserved family has been touched. New registered contrast **C14: the library against the shared learner it grew from** (`main` against `calm`, sets known and laws; the compute differs, so the equal-compute pair `LB.coarse`/`LB.more` is reported with it). C2 and C3 are measured on the shared learners (`law` against `solve`, `calm` against `law`). C13 (activations grown inside one world) uses the shared learner `main.law.s0`, because a library has no single set of activations to grow on. C12 starts from the shared learner too.
- **2026-12-26 09:00, self-improvement, third design.** After two negative results (F16) an improver with practice (`apprentice`) is added. C10 is now judged for `apprentice` and `learner` separately, C11 for `apprentice` against the same improver without practice. Negative results of the earlier designs stay in the record.
- **2026-12-26 09:50, before the freeze: the previous change is withdrawn.** The equal-compute control (`LB.more`) reaches the same score as the library (difference -0.001, -0.037 to 0.036). The declared learner is again `main.calm.s0..2`, C14 is dropped (its answer is known from development: no). The runs `LB.main.s0.*` were stopped after the second sorting; nothing was read from them except the sorting. The library stays as the mechanism of a new registered contrast, **C15: a kind of world never practised**. The declared learner, as the first member of a library, gets one new member per unfamiliar law from 8, 32 or 128 practice worlds (200 steps). Contrasts on other worlds of these laws: with the member against without; the member grown from the learner against the same practice from random weights (what earlier experience is worth). On familiar worlds: the library with the member against without (nothing may be lost: lower end above -0.05), and the member alone against the learner (what is forgotten without a library).
- **2026-12-26 10:40, before the freeze: ladder levels 5, 9 and 10 get other tests.** Known when this was written: development results only (levels 5, 9 and 10 have never been measured on final worlds).
  - *Level 5* was: activations grown inside one world (F10, helps only in `gyro`). It is now: activations learned from 32 worlds of a law never practised, judged on other worlds of that law, chosen by the learner's own evidence. Positive control 128 worlds, negative control the same activations in worlds of another unfamiliar law, adversarial part no loss above 0.05 in familiar worlds. The old test is still run (`F.grow.*`), reported beside the level and as a claim of its own (`representation`). Development: -0.15 to -0.47 on four combinations of practised laws.
  - *Level 9* judges the improver with practice (`apprentice`), the blank improver is reported beside it. *Level 10* compares the improver after practice with the same improver before it, on ancestors it never practised on (`T.small.s0, s1, s4, s5`); an improver that edits itself in a lineage is reported beside it. The `told` lineage (positive control) runs once instead of twice.
- **2026-12-26 10:40, stronger baseline for C15.** `rehearse`: no new member, the shared learner itself practises on, half on the 32 new worlds and half on all stored old worlds, with twice the steps of the member. If it does as well, the library saves only memory and steps.
- **2026-12-26 10:40, the freeze may name `pending` trainings.** Adequacy and experience controls (`few16`, `few64`, `few256`, `base`, `base1`, `solve1`, `solve2`) may finish after the freeze: frozen code, fixed seeds, old practice worlds. The three declared learners must exist before it.
- **2026-12-26 11:40, before the freeze: C16, the same without labels.** 32 practice worlds of each of the ten reserved laws arrive mixed with 12 of each practised law. Nobody tells the learner which are new or which belong together. It sorts them by how it explains them (5 groups per kind of measurement), lets one member per group practise, sorts again by left-out error and practises again (`library.stream`). Contrasts as in C15 (new laws: better than before; familiar worlds: lower end above -0.05). Development, four combinations of practised laws, 3 groups per kind: +0.166 (0.117 to 0.255), familiar +0.024 (-0.026 to 0.084).
- Contrasts that ask whether nothing is lost (`no_forgetting`, `unlabelled_known`, `rehearsal_known`, `unseen_none`) are judged against a margin of 0.05, fixed before the freeze.

## After the freeze (2026-12-26, 11:39 UTC)

- **12:05, first confirmation results read** (known, combinations, laws, simulators, later Crucible). Nothing in the frozen code or in the declared learner was changed afterwards.
- **13:05, training laboratory shortened before any lab score of a trained learner was read.** One arm costs about 25 CPU minutes instead of the estimated 14. Order and number are now: 24 worlds, three arms, two seeds; 264 worlds, three arms, one seed; 88 worlds, `physics` and `scratch`, one seed; `scratch4` last. The dropped runs are 88 `shuffled`, all second seeds at 88 and 264.
- **13:05, doubt (`doubt.py`) is a new development after the freeze.** It answers failure F17, which was seen on confirmation worlds of Crucible. Results on those worlds are a diagnosis. A claim about it needs worlds drawn after a second freeze (`FREEZE2.json`).
- The jobs `X.improver.small.apprentice.*` started with the job list from before the freeze: their judging worlds are named without the salt. They were first drawn after the freeze and nobody had used them.
- **13:50, order and cuts of the remaining final jobs, written before any of them was read** (read so far: `F.known`, `F.combos`, `F.laws`, `F.simulators`, `F.crucible`, `F.new.*.32.start`). Reason: CPU time. `rehearse` and the doses 8 and 128 run on five of the ten reserved laws (`retarded`, `terrain`, `density`, `inertia`, `fuse`: every second in the list of the split). The blank improver (`learner`) keeps one lineage, with its improver comparison. Everything else stays.
- **15:19, second freeze (`FREEZE2.json`) for doubt.** Declared: `main.calm.s0`, degrees of trust 1, 1/2, 1/4, 0, less trust only if it is better by 0.1 in log error on left-out runs. Supported if the lower end of the gain is above 0 in fresh Crucible worlds and above -0.05 in fresh worlds of practised laws. `audit.py` got two more lines of text for it, so its hash differs from the first freeze; no rule for earlier claims changed.
- **15:55, a forgotten measurement added.** The equal-step pair for C2 (`J.law.s0..2` against `J.solve.s0..2`, 4,000 steps each) was promised above but missing in `ROLES`. The three checkpoints were written between 03:07 and 04:40 UTC, seven hours before the freeze, but their hashes are not in `FREEZE.json`. Measured now on the same final worlds (`F.*.jlaw*`).
- **16:45, audit made stricter, after seeing the results.** Two trainings with all 2,200 worlds and different random numbers differ by 0.060 (0.003 to 0.115) on new laws, so claims about previous experience must now also beat this second training. That takes away "more than 64 worlds helps on new laws" and "more than 256 worlds helps on practised laws", which the first rule had called SUPPORTED. Control comparisons (twin, wrong member, shuffled weights, an improver that knows the answer) are now listed as controls and no longer as claims.
- **16:47, experiment on the variety of laws, written before any of its runs (`variety.py`, development data).** Question: the gain from more practice worlds stops between 64 and 256 worlds of the same eleven laws. Is the variety of laws what is missing? Three rotations, five laws each are judged and never practised, nested sets of 2, 4, 8, 16 laws, always 240 worlds and 1,200 steps, plus 16 laws with 960 worlds. Main contrast: 16 against 4 laws, error of the runs (first guess not counted), interval over the 15 judged laws. Expected if variety is the limit: 16 laws beat 4 clearly, and 960 worlds add little to 240. Expected if it is not: no difference between 4 and 16. The ten laws of the confirmation are spent and serve as development laws here.
- **17:26, crash repaired in `mllab.transfer` (frozen module).** The engineered learners predict no whole futures, so comparing a learner with them crashed (ladder level 8). The long difference is now left out in that case. Scores and earlier records are unchanged.
- **18:47, experiment on a start that is trained to be adapted quickly (`quick.py`, development data), written before its runs.** Reason: F20. Start = the training with 16 laws and 960 worlds of the variety experiment. Arm `quick`: 60 rounds in which a copy practises 30 steps on 8 worlds of one law and the start moves towards the copy. Control `mixed`: the same 1,800 steps of ordinary practice on the same worlds. Then both practise 200 steps on the same 8 worlds of each of five laws neither has met, three rotations, 15 laws. **Main contrast: score on other worlds of that law after this practice, `quick` minus `mixed`, interval over laws. It counts as success if the lower end is above 0.** Also reported: before the practice, what the runs teach, long predictions, and both against the start without further training. One training per cell, so differences below about 0.06 can be chance.
- **20:05, audit made reproducible.** With several equally often studied starts the table of training adequacy showed one of them by the accident of Python's hashing. Ties now go by name. No verdict depended on it. A test runs it under four hash seeds.
