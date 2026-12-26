# GML-CRU pre-registration (swm3 GML experiment 2/3)

Written 2026-12-17 before any paid model call of this experiment. Code: `swm/src/swm2/gml_cru/`, driver
`swm/experiments/swm3/gml_cru/run.py`, tests `swm/tests/swm2/gml_cru/`. Amendments are appended at the end, dated, and
never edit the text above them.

## Question

Does an LLM agent that has accumulated **verified, abstract mechanism schemas** from earlier worlds learn an unfamiliar
Crucible hidden-mechanism world faster (lower adaptation cost) than the identical agent with no prior experience,
holding the model (claude-haiku-5-5), the ticks / interventions and the model-call budget constant?

## What the agent may see

Public only: lever names / ranges / defaults / integer flags, gauge names, the brief, and per tick the settings in force,
the readings, revenue and cost. Never `truth()`, `StepResult.info`, the evaluator, generator code, family names, or the
experimenter's probe trajectory (enforced in code and by `test_agent_code_never_reads_private_state` /
`test_training_step_and_eval_with_scripted_llm`).

## Worlds

* **Experience: split `train` only** (seeds 0..999,999). 12 training worlds, families in a seeded order
  (`numpy.random.default_rng(20261217)`, two permutations of the six one-seat training families):
  `abm_wom, abm_utility, abm_congestion, scm_additive, scm_gate, scm_delay, scm_additive, scm_gate, scm_delay,
  abm_congestion, abm_utility, abm_wom`, world i has seed 100+i; its admission sibling (same family, never shown to the
  agent) seed 500+i. Control top-up worlds (only if needed, see below): i = 13..24, same order repeated, seeds 100+i /
  500+i. The 2-seat training family `abm_duopoly` is not used (single-seat design).
* **Evaluation: split `val` only**, the four one-seat val families, each with its declared transfer relation:
  `scm_delay_gate` (compositional), `scm_invu` (structural), `abm_trust_gate` (structural), `tech_pipeline`
  (cross_impl). Seeds 1,007,000 + j, j = 0..n-1 (validated crucible tasks: private reference nets for the control
  score). Never used before by this method.
* **Test split: never used** (`worlds.check_family` refuses every test family for every purpose; tested).
* Plumbing / sanity seeds (not evaluation): 1,009,001 and 1,009,002 of val families were run with scripted (non-LLM)
  programs only, to check the code; train seeds 900..905 for the pilot; 11, 21, 22, 1001, 1002, 5001 in tests and
  scratch checks.

## Episode (identical for every arm)

* T = 36 ticks in one world, kernel-free simulator (`MechSim`, single seat, no money limits).
* **Fixed exploration design** (`worlds.design`): ticks 0-1 at defaults, then blocks of 1-4 ticks (uniform), each
  block re-drawing every lever with probability 0.5 uniformly over its public range (at least one lever changes). It
  depends only on the public spec and a seed derived from the world id, so every arm of a world sees **bit-identical
  data**; the arms differ only in the predictive model they build.
* The agent keeps a **predictive model**, a Python program `fit(history) -> params`,
  `predict(history, settings, params) -> {target: value}` (targets: every gauge, revenue, cost). Before every tick it
  is re-fitted on all earlier ticks and predicts the tick (prequential). Before the first accepted model: persistence.
* **Model calls:** exactly 4 per episode, after ticks 6, 12, 20, 28 (no retries). Each call shows the public spec,
  all data so far, the current model with its prospective per-target errors on the latest block vs persistence, and
  the reason a previous proposal was rejected. A proposal is accepted if it loads and predicts at least one of the
  last ticks of the agent's own data; otherwise the previous model is kept. max_tokens 8000, Haiku defaults
  (adaptive thinking; no sampling parameters exist).
* Programs run only in the namespace sandbox (no network, read-only root, seccomp, memory/CPU limits), with
  `import math` as the only import, a 2 s timer per `fit` and 0.25 s per `predict`. A failed prediction counts as
  persistence.

## Mechanism schemas

* Format: NAME, ROLES (prose in roles), and a program with the same `fit` / `predict` interface whose `fit` binds roles
  (which lever / gauge plays which role) and fits parameters (lags, thresholds, gains) from the data; no lever/gauge
  names may be hard-coded (checked).
* **Consolidation** after each training world, only if the final model beats persistence on its own prospective block
  (ticks 28-35, agent-side scales): one call (one retry with the failure reason if not admitted; at most 2 calls)
  abstracting ONE new schema from the final model, the data and the library so far.
* **Admission** (no model call): fitted on the first 60% of the ticks and predicting the rest one step ahead, error
  ratio vs persistence <= 0.95 on the origin world AND on its unseen sibling world (leave-one-world-out), with <= 50%
  failed predictions. Evidence (both ratios) and a transfer record (grounding ratio on every later training world) are
  kept per schema.
* **Incremental and authentic:** the agent on training world k already uses the library of worlds 1..k-1; the
  K-checkpoint is the library after the first K worlds (with only the evidence gathered by then).
* **Grounding on a new world** before every model call (data so far only): every schema is fitted on the first 2/3 of
  the ticks and predicts the last 1/3; ranked by error ratio vs persistence; the top 3 are shown (roles, evidence,
  grounding ratio, code) and every library schema is callable as `<ID>_fit` / `<ID>_predict` inside the model.
  Libraries are frozen during evaluation.

## Arms (same val worlds, paired)

| arm | library |
|---|---|
| `fresh` | none (K = 0) |
| `exp2`, `exp6`, `exp12` | experienced library after the first 2 / 6 / 12 training worlds |
| `ctrl12` | **irrelevant-source control**, length-matched to `exp12`: produced by the identical pipeline (episodes, consolidation, admission) on the same training worlds with the lever→gauge link destroyed (readings shown with the settings of an independent design; admission on equally decoupled origin and sibling data). It has the same framing ("from your earlier experience"), format, verification status and number of schemas as `exp12`, and can encode gauge dynamics and gauge/money relations, but no effect of any lever. If after 12 worlds it has fewer schemas than `exp12`, the control pipeline continues on worlds 13..24 until it matches (or 24 worlds); if it has more, its first N are used. |

## Metrics (experimenter side)

Normalised error of a prediction: |pred - actual| / scale_k per target, clipped at 5, averaged over targets with
non-zero scale; experimenter scale_k = std of target k over the main episode plus the probe trajectory of that world
(identical for all arms).

* **Primary — adaptation cost AC** = prequential error ratio: the model's mean normalised error over ticks 6..35 of
  its own stream (each tick predicted before it is observed) divided by persistence's mean error on the same ticks.
  Lower = cheaper adaptation (it is the cumulative prediction loss paid while learning, relative to not modelling).
* **S1 — ticks to threshold (TTT):** for each checkpoint c in {6, 12, 20, 28, 36}, the model in force after c, fitted
  on the agent's first c ticks, predicts a held-out **probe trajectory** of the same world (24 ticks, independent
  noise and design; ticks 4..23 scored) one step ahead; TTT = first c whose probe ratio (vs persistence) <= theta;
  48 if never. **theta = min(1.00, median probe ratio at c = 36 over the pilot episodes)**, rounded to 2 decimals and
  recorded below before any evaluation episode runs.
* S2 — probe-ratio learning curve (5 checkpoints) and its mean; S3 — prequential absolute normalised error;
* S4 — control score: the settings maximising the final model's predicted net (6-tick model rollouts over a fixed
  candidate set: defaults, every design setting, 40 seeded random settings) held for the task horizon, scored by
  crucible's private evaluator on world seeds 424201-424203; 0 = defaults, 1 = the task's reference policy. Reference
  shown for every world: the best observed design setting.
* S5 — calls, prompt/completion tokens, USD per episode; library prompt length; share of accepted models that call a
  schema.

## Analysis and decision criteria

Paired by world: mean difference, percentile bootstrap 95% CI (10,000 resamples over worlds), exact two-sided sign test.

* **C1 (primary):** AC(fresh) - AC(exp12), pooled over all evaluation worlds. **H1 "experience helps"** iff the mean
  is > 0 and its 95% CI excludes 0. If the CI is entirely below 0: experience hurts.
* **C2:** AC(ctrl12) - AC(exp12). **H2 "relevant mechanisms, not more context"** iff > 0 with CI excluding 0.
* Verdict: H1 and H2 → positive result; H1 without H2 → a benefit not attributable to the mechanism content;
  neither → null result (reported as such).
* C3: K-curve: AC at K = 0, 2, 6, 12 (paired differences vs K = 0), per transfer relation (compositional /
  structural / cross_impl) — descriptive, with CIs; the per-relation subsets (8 or 16 worlds) are not powered.
* The same comparisons for S1-S4 are secondary and descriptive (no multiplicity correction).
* No exclusions: an episode whose model calls failed counts with the model it ended up with. Pairs incomplete because
  of a budget stop are dropped from paired tests and reported.

## Stages, budget and stopping

1. Plumbing ($0, done before this file was finalised): scripted model through every stage.
2. **Pilot (paid):** fresh agent on 6 training-family worlds (one per training family, seeds 900..905): cost per call
   and episode, theta. Bugs found in the pilot may be fixed (disclosed) and the pilot re-run on new training seeds; no
   evaluation world is touched before the evaluation stage.
3. Training (paid): `exp` 12 worlds; `ctrl` 12 worlds (+ top-up). 
4. Evaluation (paid): 5 arms × 4 families × n seeds, all arms of a world before the next world (round-robin over
   families), so a budget stop leaves complete pairs. **n = 8** if (pilot cost per call × 1.25 × calls still needed)
   fits in the $5.00 group cap minus what is spent, with $0.40 reserve; otherwise the largest n in {7, 6, 5} that fits.
5. All model calls: claude-haiku-5-5 via the session's `GuardedChat`, run ids `p3x_gml_cru_*`, group cap $5.00 (hard).
   `BudgetExceeded` stops the experiment.

If the method is changed after any evaluation result has been seen, the changed version is run on NEW evaluation
seeds (1,008,000 + j) and reported as such; the original results stay reported.

## Known limitations declared in advance

* Haiku has no temperature control: one stochastic run per arm and world; model-sampling noise is within-pair noise.
* The exploration design is fixed, so the experiment measures learning a predictive model from equal data, not
  whether schemas would also help choose experiments.
* The same team wrote the training and validation families (`scm_delay_gate` composes exactly the `scm` generator's
  delay and gate blocks): schemas may transfer because they encode the generator's motif vocabulary. Only the
  cross-engine family (`tech_pipeline`, an independently written engine) partially addresses this; ruling it out needs
  worlds written by other people or real systems.

## Amendments

**Amendment 1 (2026-12-17, after the pilot, before any training or evaluation episode).** Pilot: 6 fresh-agent episodes
on training-family worlds (seeds 900..905), 24 calls, $0.0430 in total ($0.00179 per call), all 24 proposals accepted.
Probe ratios at c = 36: 0.712, 0.954, 0.987, 0.993, 0.994, 1.000; median 0.990, so **theta = 0.99** (set in
`experimenter.THRESHOLD`). Prequential ratios (AC) of the fresh agent on training worlds: 0.91-1.11. No code change
was needed. The evaluation size n will be fixed by the stated rule after the training stage (from its measured cost),
before any evaluation episode; see Amendment 2.

**Amendment 2 (2026-12-17, during the training stage, before any evaluation episode; no evaluation-world data seen).**
The first training run (`aborted_v1/`, kept: exp 5 worlds, ctrl 7 worlds, $0.12) admitted **no schema**: the model
versions rarely beat persistence on the final 8-tick block (5 of 12 runs reached consolidation), and every one of the 8
proposed schemas failed the admission test (fitted once on 60%, frozen; ratios 0.98-5.71 against the 0.95 bar). With
empty libraries the question cannot be tested, so the consolidation stage was changed and training restarted from
scratch on the same pre-registered training worlds:
1. Admission scores a schema the way it is used inside a model: prospectively with refitting (before each of the last
   40% of the ticks it is fitted on all earlier ticks and predicts that tick), and requires the literal "better than
   persistence" (ratio < 1.0, instead of the extra margin <= 0.95), on the origin AND the unseen sibling world, as
   before. Grounding uses the same prospective scoring on the last third of the data so far.
2. Consolidation starts from the latest model version that beat persistence on a block it predicted prospectively
   (instead of only the final version on ticks 28-35).
3. Up to 3 consolidation calls per world (was 2), each retry told the verification numbers.
4. The consolidation prompt states the admission test and adds one generic sentence ("effects that the data do not
   support make predictions worse than persistence: bind roles and fit parameters only where the data show them, and
   fall back to persistence otherwise"). It is identical for the experienced and the control pipeline.
A $0 check: a generic hand-written delta-regression program passes the revised admission on 8 of the 12 training
worlds. Everything else (worlds, arms, metrics, theta = 0.99, decision criteria) is unchanged.

**Amendment 3 (2026-12-17, after the 12-world training stage of both pipelines, before the control top-up and before
any evaluation episode).** Training (revised pipeline): the experienced library holds **5 schemas** (admitted after
worlds 2, 3, 4, 7, 9: K=2 → 1, K=6 → 3, K=12 → 5); the decoupled-data control pipeline admitted **1** in 12 worlds.
15 of 70 consolidation replies (both pipelines) contained no program because the reply hit the 8,000-token output limit;
the setting is left unchanged for both pipelines. Group spend so far $0.56 (pilot $0.04, aborted v1 $0.12, training
$0.40).
1. **Control fill rule.** The control top-up runs as pre-registered (worlds 13..24, stopping when the control library
   has 5 schemas). If it still has fewer than 5 after world 24, it is filled up to 5 with the control pipeline's best
   NON-admitted proposals: complete programs, ranked by the larger of their origin and sibling prospective ratios
   (decoupled data), lowest first. Their evidence is shown exactly as measured, in the same text format. The control
   then means "the same amount and form of schema context, produced by the same pipeline from experience that
   contained no lever→gauge relation" (not "verified").
2. **Evaluation size.** The measured cost per modelling call is $0.0018 (about 5× below what the n = 8 rule was
   written for), so the evaluation uses **n = 12 seeds per family** (48 worlds, 240 episodes; projected $2.6 with a
   25% margin, leaving > $1 of the $5.00 cap in reserve). Decided before any evaluation episode, for power only.
