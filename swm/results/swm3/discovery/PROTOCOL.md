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
