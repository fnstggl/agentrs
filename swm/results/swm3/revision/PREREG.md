# Pre-registration — BMRE stage 1 diagnosis benchmark

Written 2026-12-17 **before** the main comparison and the meta-learning runs were launched (main seeds and meta seeds
below had never been run). It was written AFTER development: the engine and the generator were built and debugged on
*development seeds* 0–11 of every condition (two 12-stream development runs of all arms; results not reported as
evidence). Changes made during development because of what the development seeds showed are listed at the end, so
the reader can judge how much the design was fitted to this generator.

## Question

When a learned rule is contradicted, does a Bayesian Mechanism Revision Engine (BMRE: competing executable
explanations, description-length priors, prospective/held-out credit, an explicit reliability model, an `unknown`
alternative, EIG probes, minimum-expected-loss revision) diagnose the cause better than (a) the existing SWM
fixed-order heuristic `consolidation.model.diagnose` and (b/c) BOCPD on the raw prediction error, without paying
for it in prediction errors?

## Streams (generator `experiments/swm3/revision/diagnosis_bench.py`)

400 cases per stream; the first W = 80 form the initial window on which ONE learned rule is fitted
(`arms.fit_initial_rule`, a satisficing single-feature learner) and shared by all arms; 320 stream cases follow.
Inputs: amount U(0,1000), score U(300,850) (correlated with amount in `misspecified`), region (4), channel (3),
flag (3–8% ones), feedback source (3). Binary outcome. Intrinsic flip rate 0.02. Ground truth is only read by the
scorer and the probe oracle.

| condition | truth | family | probes | what happens |
|---|---|---|---|---|
| stable | H0 | main | yes | nothing |
| misspecified | H1 | main | yes | truth is a score rule; amount and score are tightly correlated in the initial window, loosely later |
| exception | H2 | main | yes | flag = 1 -> reject, always (3–8% of cases) |
| abrupt | H3 | main | yes | threshold moves by 150–300 at t* in [150, 260] |
| gradual | H3 | main | yes | the same move spread over 60–120 cases |
| recurring | H3 | main | yes | A -> B at t1, B -> A 90–120 cases later |
| noise | H4 | main | yes | from t0, every source reports a coin flip with prob 0.25–0.5 |
| source_noise | H4 | main | yes | from t0, one source reports a coin flip with prob 0.6–0.9 |
| input_shift | H6 | main | yes | from t0, inputs crowd a soft boundary (width 30–60); mechanism unchanged |
| hidden | H5 | main | yes | a latent Markov state (spells of 10–20 cases, 40% of time) lowers the threshold by 250–350 |
| exception_noise | H2+H4 | main | yes | exception + all-source corruption from t0 |
| unidentifiable | uncertain | main | **no** | region w appears only from t0 and has the new threshold: a context exception and a regime change give identical data |
| hard_conj_exception | H2 | hard | yes | exception keyed on region = w AND channel = phone (not in BMRE's single-predicate grammar) |
| hard_context_noise | H4 | hard | yes | corruption keyed on channel = phone, not on a source (not in BMRE's reliability grammar) |
| hard_slow_drift | H3 | hard | yes | threshold drifts by only 50–90 over the rest of the stream |
| cat_stable / cat_exception / cat_change / cat_noise | H0 / H2 / H3 / H4 | categorical | yes | base rule "approve iff region in S" |

The hard family is designed to be hard for BMRE specifically. The generator and BMRE were written by the same
author: the generator's causes coincide with BMRE's hypothesis families by construction, which favours BMRE on the
main family. The hard family and `unidentifiable` are the counterweight.

Probes: 80 permitted probe points per stream (random from a grid), true outcome at the current time through a
reliable audit channel, cost 1 observation-equivalent, at most 20 per stream.

## Arms (all on the same streams, same initial rule)

| arm | description |
|---|---|
| swm_diagnose | the REAL `swm2.consolidation.model.diagnose`, through `swm2.revision.legacy` (one episode per case; a threshold rule held as two univalent branch claims with `where side = below/above`), checked every 20 cases; committing decisions acted on |
| bocpd_raw | BOCPD on raw prediction error (Beta(1,15) segments, hazard 1/250, alarm: >0.7 posterior on a new run AND MAP run new), refit after a change |
| bocpd_robust | the same with an outlier mixture (d = 0.1) |
| bmre_full | BMRE with probes, priors meta-learned on a K = 80 training curriculum (replicate 0 of the meta run) |
| bmre_noprobe | as bmre_full without probes |
| bmre_noprior | BMRE with probes and the default hand-set priors (no accumulated experience) |
| (g) LLM-only | **not run** (optional in the brief; skipped to keep the comparison CPU-only and $0) |

## Seeds and sizes

* Main comparison: 100 streams per condition, seeds 100000–100099, 19 conditions = 1,900 streams x 6 arms.
* Meta-learning: 3 replicate curricula (seeds 500000+1000r+k, conditions drawn uniformly from the training family
  stable, misspecified, exception, abrupt, gradual, noise, source_noise, input_shift, hidden, exception_noise),
  snapshots after K = 0, 5, 20, 80 streams. Test (i): 12 streams x 10 training-family conditions (seeds 600000+);
  test (ii), held-out family: recurring + cat_stable/cat_exception/cat_change/cat_noise, 16 streams each
  (seeds 700000+). Same test streams for every K and replicate. Priors are updated by unsupervised empirical Bayes
  from the engine's own conclusions (no ground truth).

## Metrics (per arm x condition; 95% bootstrap CIs over streams, 1,000 resamples; paired by stream for differences)

* **Diagnosis accuracy**: cause of the FIRST committed revision, else the final label. Benefit of the doubt for the
  coarser baselines: an uncommitted SWM `unreliable_observation` counts as correct for both H0 and H4 truths;
  `exception_noise` is correct if H2 is among the committed causes; `unidentifiable` only if `uncertain`.
  Also reported: action-level accuracy (keep / add_exception / replace / new_version / mark_latent / abstain) and the
  final (last-commit) diagnosis.
* **False noise attribution** (exception, exception_noise, cat_exception, hard_conj_exception): diagnosis is H0 or H4.
* **False change rate**: a committed regime change on a condition whose conditional mechanism did not change.
* **Detection delay** (abrupt, gradual, recurring, cat_change, hard_slow_drift): first change commit at or after
  onset − 5, minus onset; detection rate.
* **Correct-component update**: the right predicate / scope / source / new threshold (within 75; 40 for slow drift)
  / reactivation of the original version for recurring; for stable-mechanism conditions: no structural revision.
* **Knowledge retention**: exception conditions — accuracy of the final model outside the exception; change
  conditions — accuracy of the model the arm would use for an old-regime time point (registry version for BMRE; the
  baselines only have their current rule).
* **Adaptation cost**: cases + probes from onset (end of drift for gradual) until the arm's current model reaches 95%
  test accuracy (90% inside the exception region), censored at the end.
* **Cumulative regret**: prediction errors against the TRUE outcome minus those of the true mechanism's mode.
* **Calibration**: ECE (10 bins) of the stated probability of the diagnosed cause (BMRE arms; the baselines state
  none).

## Decision criteria ("BMRE is better"), fixed now

BMRE (bmre_full) is declared better than a baseline if ALL hold, pooled over the 19 conditions:

1. diagnosis accuracy higher, paired bootstrap 95% CI of the difference excluding 0;
2. false-noise attribution (pooled over the 4 exception conditions) lower than the SWM arm, CI excluding 0
   (vs BOCPD arms this compares against "no change" answers);
3. regret not worse: upper CI bound of (BMRE − baseline) regret <= +1 prediction error per stream.

Per-condition results are reported whatever their sign. Meta-learning is declared useful if the K = 80 − K = 0
paired difference in diagnosis accuracy on test (i) has a CI excluding 0 (positive); test (ii) is reported as
transfer (positive, null or negative).

## Expectations written down before running (from the development seeds)

* BMRE ahead on misspecified, noise, source_noise, input_shift, cat_noise (the baselines have no such labels or
  call them changes); roughly level with SWM on exception and cat_exception (SWM finds flag conditions once >= 2
  flagged violations exist); roughly level with BOCPD on abrupt/gradual/recurring/cat_change detection.
* BMRE weak on hidden (it commits to a regime change before the latent switching shows), unidentifiable (MDL
  priors make it confident instead of `uncertain`) and hard_conj_exception (it calls it H0); SWM's `latent_condition`
  is its default answer for interleaved violations, so it will score high on hidden for that reason.
* BMRE overconfident (development ECE ~0.14).
* Retention favours BMRE by construction (versions are kept), which is a property of the registry, not of
  diagnosis.

## Development changes made after looking at development seeds (0–11)

Online offset/width posterior for the incumbent threshold (so threshold mis-estimation from 80 cases is parameter
learning, not a revision); max-margin threshold fitting; integrated (not plug-in) thresholds for proposed changes
and exception sub-rules; a 0.75 posterior floor before committing; no change points inside the initial window;
grid posterior for eta (online EM was biased); BOCPD alarm requires the MAP run to be new (for all BOCPD users,
baselines included); hidden variable made more persistent (spells 10–20, was 6–12) and the latent proposer rewritten;
gradual adaptation measured from the end of the drift; probe gate = EIG plus expected value of perfect information
(myopic VOI is 0 for most first probes).
