# P2: Predictive world model (`swm2.wm`)

Team: predictive world model (Phase II, wave 1). Code: `swm/src/swm2/wm/` (stdlib only, about 3.1k lines plus
about 0.75k lines of tests). Evaluation output: `swm/results/p2_wm/`. No paid LLM calls were made. Spend: $0.

Evidence labels: **V** = Verified (I ran it), **S** = Source (I read the code), **C** = Claimed (paper or README),
**I** = Inferred.

## 0. Summary

* **Built (V).** A predictive, evidence-backed, revisable model of a tool/API environment:
  - an observable-state tracker;
  - hypotheses in two forms: typed rules, and sandboxed Python programs `applies/predict`;
  - total mechanical scoring of every hypothesis against every recorded transition, as bitsets;
  - `predict(state, action, args)` returning a distribution, confidence, abstention, hypothesis ids and evidence ids;
  - surprise events on every observation;
  - counterexample-guided revision that leaves unaffected hypotheses untouched;
  - dated rules for drift;
  - experiment selection by expected information gain (BALD);
  - a pluggable `propose_hypotheses(evidence, model)` for LLMs;
  - persistence that re-scores on load;
  - a `swm2.runtime` plugin.

  **37 tests pass in 11 s** (§7). All of them use deterministic fakes or recorded data.
* **Prequential measurement on ServeLearnBench dev data (V).** Development data only: banking_l1, banking_l2 and
  retail_l1 serving episodes, agent-visible fields only. Every outcome field is predicted before it is observed.
  - The world model clearly beats the frequency baselines where outcomes depend on state. On retail_l1:
    - feedback accuracy 0.895 vs 0.836 (best baseline), log-loss 0.285 vs 0.493;
    - write-effect accuracy 0.80 vs 0.73;
    - failure recall 0.80 at precision 0.89.
  - On banking it roughly matches a strong signature baseline. Tool status and return shape are 94–99.9%
    predictable from the action and the id type. Its shape predictions are slightly worse than that baseline's
    (0.974 vs 0.982 and 0.941 vs 0.947).
  - On banking feedback, accuracy is at baseline: it does **not** find crisp rules for the failures. Log-loss is
    lower with per-episode feedback (0.330 vs 0.366; 0.429 vs 0.473) but **higher** with the protocol's
    block-delayed feedback (0.547 vs 0.481; 0.562 vs 0.524).
  - It is ahead of every baseline over the first 25 transitions of each stream (accuracy 0.62–0.69 vs 0.52–0.56), helped by cross-action defaults (I).
  - Replication over all 33 non-oracle dev runs with serving data (§5.4): feedback log-loss is lower than every
    baseline's in 13/15 banking_l1, 12/14 banking_l2 and 4/4 retail_l1 runs. Shape accuracy is slightly below the
    signature baseline in every banking run.
* **Sample efficiency (V, synthetic).** On a toy shop with a hidden refund threshold, BALD-selected probes identify
  the rule (every grid point predicted confidently and correctly) in **5–13 probes**. Random probing has a median
  of 30.5–40, and 4–8 of 10 random runs were unsolved at the cap of 40 (§5.5). One counterexample suffices to carve
  out an exception (tested).
* **Not done.**
  - No LLM proposer was run against real data (no spend allowed).
  - No counterfactual prediction was checked against a live environment.
  - The executor-LLM-without-WM baseline of acceptance test B was not run.

  §8 gives what each needs and what it costs.

## 1. Research at source level

All clones are `--depth 1` under `/home/user/swm_ext/` and were used read-only. Python that read them ran with `-I`.

| Repo (URL @ commit, date) | Licence | Representation | Proposal and scoring | Counterexamples drive... | Sample efficiency and cost | Reusable here |
|---|---|---|---|---|---|---|
| WorldCoder: github.com/haotang1995/WorldCoder @ 9d9fc8d55b75 (2025-04-21) | MIT | one Python `transition` program plus per-mission `reward_func` | **S:** `worldcoder/agent/synthesizer/evaluator.py:68-180` scores by exact match over **all** stored experiences; REx Thompson bandit over refinements, Beta(1+C·r, 1+C·(1−r)), C=5 (`synthesizer.py:44-71, 273-283`) | the refine prompt gets up to N correct and 1 wrong experience (`refine_transit.py`); any inconsistency in the replayed buffer triggers an update (`agent.py:136-163`) | **C:** Sokoban model within 50 actions, ≈400k tokens ≈ $15; MiniGrid ≤100 actions; deep RL needs >1M | total scoring over the buffer; a refine prompt carrying counterexamples; a single program is brittle (one model, no competing hypotheses) |
| PoE-World: github.com/topwasu/poe-world @ b499fb16a607 (2026-02-05) | MIT | many small programs ("experts") per object type → distributions; log-linear product of experts (`classes/helper.py:1248`) | **S:** weights by LBFGS max-likelihood + L1 (`learners/models.py:201-237, 577-675`); prune weights ≤1e-2 and crashing rules (`:447-484, 777-810`) | synthesise only for transitions explained badly, NLL > 0.2 (`learners/obj_model_learner.py:302-324, 447-497`) | **C:** <1000-frame demo, gpt-4o, ≈$20 per run; Montezuma 100 vs WorldCoder 0 | surprise-gated synthesis; modular laws. Weight fitting is too slow for prequential updates in stdlib, so I used closed-form Bayes factors instead (§3.4) |
| OneLife: github.com/codezakh/onelife @ 0c84b75732be (2026-06-06) | **no LICENSE file** | laws with `precondition(state, action)` / `effect(state, action)` (`src/onelife/our_method/core.py`) | **S:** mixture over *active* laws only, weighted log-score per observable (`our_method/world_modeling.py:34-96, 203-300`); LBFGS weights (`optimization.py:183-265`) | per (transition, aspect) synthesis through change detectors (`runbook/02_synthesize_laws.py`) | **V:** 30 tests pass (`tests/our_method/...`, venv `wm_codewm`); **C:** Rank@1 18.7% vs PoE-World 10.8% | "only laws whose precondition holds vote" is my sleeping-experts mixture; atomic laws per aspect map to my per-target hypotheses |
| GIF-MCTS / Code World Models: github.com/nicoladainese96/code-world-models @ e17e787b4113 (2025-02-21) | Apache-2.0 | one Python env class | **S:** MCTS over generate/improve/fix with UCB (`src/mcts/gif_mcts/gif_mcts.py:35-275`); value = per-component transition accuracy (`simulators/simulator_cwm.py:23-140`) | the "fix" action on runtime bugs, ≤3 in a chain | **C:** 10 trajectories, 50 Llama-3-70B or 10 GPT-4T calls; CWMB accuracy 0.84–0.91 | per-component accuracy (status / shape / effect / reward targets); a budgeted search over refinements |
| TheoryCoder(-2): github.com/ZerghamAhmed/TheoryCoder @ 3a955a4a315d (2026-07-04) | **no LICENSE file** | PDDL abstractions + Python transition functions | **S:** `_revise_world_model` (`theorycoder2.py:2414+`) prompts with error transitions (≤50 transitions / 30k tokens; prompt `world_modeling_prompts/PDDL_revise_world_model.txt`) | error transitions only | not measured | an error-transition revision prompt; no competing hypotheses |
| Theory-based RL (EMPA): github.com/tsividis/Theory-based-RL @ d0ec4929a91c (2026-04-12) | MIT (Py 2.7) | VGDL theories | **S:** negative-binomial size prior (`gvgai/vgdl/vgdl/theory_template.py:314-328`); 0/1 likelihood: all events explained (`:456-469, 534-569`); posterior over a consistent space (`:1483-1492`) | inconsistent theories drop out | **C:** human-like sample efficiency on Atari-like games | description-length prior + consistency filter = my admission gate + DL prior |
| AutumnSynth: github.com/riadas/AutumnSynth.jl @ e62edb9368c9 (2023-03-15) | none | — | the repo holds only a README; **the synthesis code is not public** | — | — | nothing (could not be run or read) |
| WebDreamer (OSU-NLP): per Team D, `archaeology/D_world_models.md` (@ e589411, no licence) | none | stateless LLM prompt that imagines an outcome | not re-audited here | none (no learning) | **C** per Team D | the WM as an imagination tool before acting → my `wm_predict` tool |

**What transfers (I).** The successful code-world-model systems do the following:

* score **mechanically over the whole transition buffer** (all of them);
* synthesise **only where the model is surprised** (PoE-World, OneLife);
* let **only applicable laws vote** (OneLife);
* keep **several competing laws with learned weights** (PoE-World, OneLife; WorldCoder keeps one program, and
  OneLife's paper shows it loses to mixtures);
* use a **simplicity prior** (EMPA).

None of them handles policy drift or time-dated validity. None selects experiments by information gain over its
hypotheses: WorldCoder uses an optimism objective, EMPA uses exploration heuristics. None targets tool/API
environments with scalar episode feedback. Those three are the additions here.

## 2. Representation

* **State**: what the observable-state tracker (`features.py: EpisodeState`) built from this episode's tool
  returns. That is the latest attributes of each observed entity (`case.amount`, `order.status`), entity counts,
  scalar returns, and *dereferenced argument features*. A dereferenced argument feature works like this: when an
  argument names an observed sub-object, its attributes become `arg.<name>.<attr>`, with one hop along `*_id`
  (`arg.leg.payee.jurisdiction`). Arguments are flattened to `args.*`; typed ids add a categorical tag
  (`args.case_id#prefix = "LIM"`). Time `t` is a feature. No simulator state is ever read.
* **Targets** (one hypothesis predicts one target):
  - `status`: ok / masked error template;
  - `shape`: return shape;
  - `effect:<entity>.<attr>`: a value, or `+k` for list growth;
  - `reward`: episode feedback, on the decision transition.

  Any other key works the same way.
* **Hypotheses** (`hypothesis.py`), each with a content-hash id:
  - **rules**: a conjunction of typed literals (`eq ne le gt has hasnt eqp nep lep gtp`; the `*p` forms relate
    two features, e.g. `args.amount > order.total`) predicting a constant or a copied feature;
  - **programs**: `applies(state, action, args)`, `predict(state, action, args)`, checked by an AST whitelist
    (no imports, dunders, loops, `**`, or calls outside a safe-builtins list; `range` ≤ 10k) and run on a
    read-only state.

  A literal on `t` is a **dated validity** (`t > 120`).
* **Evidence**: per hypothesis, bitsets `A` (applied) and `C` (applied and correct) over the transition store.
  Also kept: n, c, the streak of recent errors, and the sum of the baseline's log-probabilities on the cases it
  covers. Counterexample ids = `A & ~C`. Status: candidate → live → supported / refuted / retired. Refuted and
  retired hypotheses are kept for history. Refuted ones are still scored and can recover.
* **Action schemas** are a *view* (`WorldModel.schema(action)`) assembled from evidence and live hypotheses:
  argument kinds, data dependencies (which observed field each argument equals), error preconditions, return
  shapes, effects, feedback rules.

## 3. Algorithm

1. **observe(transition)**:
   1. predict first (or take the caller's pre-action prediction);
   2. record the frequency baseline's prequential log-prob for each target;
   3. add the transition to the store;
   4. update every hypothesis **in scope** (same target, same action or cross-action). Hypotheses out of scope
      are not touched. A test checks their stats, status and ids are unchanged.
2. **Surprise events** (`SurpriseEvent`, with `contract_kind` mapping to the architecture's {error, effect,
   return, missing-effect, feedback}):
   - `mispredicted`, with `score = −log2 p(observed)`;
   - `novel` (no prediction possible);
   - `hypothesis_refuted`;
   - `drift_suspected`: a rule with ≥4 supporting cases at ≥85% accuracy that is wrong twice in a row.

   Listeners subscribe with `wm.subscribe(fn)`.
3. **Proposals** run in these cases:
   - on surprise, or when the model abstained;
   - when a *credible* rule (≥2 cases, acc ≥ 0.75) was contradicted even though the overall prediction was right;
   - when a rule is refuted. Its latest support case is re-explained, which refines the *other side* of a boundary.

   The **admission gate** is mechanical. A proposal must be right on the triggering transition and have raw
   accuracy ≥ 0.75 on all recorded cases in its scope. At most 12 proposals are admitted per event, and there is a
   pool cap of 400 per (target, action). An LLM therefore cannot inject an unsupported claim.
4. **Prediction** (`model.py: _predict_target`):
   1. Take the applicable live hypotheses.
   2. Apply **head-to-head override**: h1 is dropped if some h2 predicting another value is (nearly) consistent
      (acc ≥ 0.9) and was right more often than h1 *on the cases both applied to*. This gives one-shot exceptions;
      open-future time rules need 3 cases.
   3. Pick the most reliable survivor per value.
   4. Form a **sleeping-experts mixture** of those survivors and the always-awake frequency baseline. Each
      hypothesis's log-weight is a Bayes factor against the baseline on its own cases: Beta(1,1) marginal
      likelihood of its right/wrong sequence, minus the baseline's prequential log-prob of the same outcomes, minus
      λ·DL. A rule earns weight only by predicting *better than the baseline did*. Each hypothesis is a noisy expert:
      its value with probability acc (Laplace; evidence older than 300 steps counts half; cross-action rules use
      their record on the queried action, shrunk towards the global one), otherwise another known value.
   5. Set confidence = P(top value). The model abstains below 0.5 and still returns the tentative value.
5. **Drift**. On `drift_suspected`, the enumerative proposer emits the dated pair "old prediction while
   t ≤ c" and "new value when t > c", where c is the simplest number between the last right and the first wrong
   time. Both are ordinary, scored hypotheses.
6. **Experiments** (`experiment_scores`): BALD,
   `EIG(q) = H(Σ_e π_e P_e) − Σ_e π_e H(P_e)`, over applicable experts. Unreliable experts contribute little, and
   re-asking a settled question scores low. The enumerative proposer keeps **rival thresholds** alive in every
   numeric gap: the simplest number, the simplest in each half, and the tight cut. This is what lets EIG bisect.
   `propose_probes(query)` makes counterfactual variants by flipping learned literals.
   `candidate_actions(query)` enumerates alternative action signatures.
7. **Calibration**: running log-loss, Brier and ECE per (target, action), from the pre-observation predictions
   (`wm.calib.summary()`).

The LLM-free proposer (`EnumerativeProposer`) emits:

* defaults at three levels: action, action + categorical args, and global (the global default transfers to unseen
  tools);
* single literals that separate the trigger from its contrasts. These are categorical, threshold (documented
  constants harvested from `read_docs` first, then the simplest number), presence, numeric relations, and id
  equality;
* greedy FOIL-style conjunctions of up to 3 literals;
* copy rules for id-like and numeric values.

## 4. Integration contract

The public API is `swm2.wm.__init__`:

```python
wm = WorldModel(proposers=[EnumerativeProposer(), LLMProposer(complete)], config=WMConfig())
q  = EpisodeState(t).query(action, args)          # or Query(pre, action, args, t) for any hypothetical state
p  = wm.predict(q, targets=None)                   # Prediction; p["status"].dist / .confidence / .abstained /
                                                   #   .hypothesis_ids / .evidence_ids / .alternatives
p.to_contract()                                    # ARCHITECTURE_V2 §3.1 Prediction: outcome_dist, effects,
                                                   #   return_shape, feedback, rule_ids, confidence, source
rep = wm.observe(Transition(...), prediction=p)    # ObservationReport: events, new_hypotheses, status_changes
wm.amend(transition_id, {"reward": r})             # late feedback or deferred effects
wm.subscribe(fn)                                   # fn(SurpriseEvent) on every event
wm.add_hypotheses(hyps, proposer="learner")        # external proposals (learner L2/L3) pass the same gate
wm.test_hypothesis(h)                              # score without adding: n, wrong, coverage, counterexample ids
wm.experiment_scores(queries, target) | wm.propose_probes(q, target, controllable=[...]) | wm.candidate_actions(q, t)
wm.retrieve(q) | wm.retrieve(keys=["action:refund", "path:order.status"], target=...) | wm.render(hyps) | wm.schema(a)
wm.save(dir) ; WorldModel.load(dir)
```

* **Proposer interface**: `propose_hypotheses(evidence: Evidence, current_model: WorldModel) -> list[Hypothesis]`.
  `Evidence` carries the target, the triggering transition, the event, `contrasts()` and `supports()`.
  `LLMProposer(complete)` builds an evidence-bound prompt: the trigger, the last 6 contrasting cases, 4 supports,
  and the live rules with their counts. It parses `when/then` rules or `program` hypotheses. Parse failures and
  invalid programs are counted and dropped. `complete` is injected, e.g. a closure over `swm.llm.LLMClient` with
  `run_id="p2dev_…"` and a `run_cap_usd`.
* **Surprise records**: `SurpriseEvent(id, kind, transition_id, target, action, t, observed, predicted,
  p_observed, score, hypothesis_ids, new_hypothesis_ids, details, contract_kind)`. The learner can cluster them
  into docket items by (target, action, hypothesis_ids).
* **Runtime plugin** (`plugin.py: WMPlugin`), duck-typed to `swm2.runtime.loop.Plugin`:
  - `before_action` records the prediction (L0);
  - `after_action` observes and returns an in-task note when a surprise is ≥ 2 bits or a first-seen error
    (L1/criterion E);
  - `tools()` provides `wm_predict(action, args)`;
  - `feedback(task_id, reward)` amends the decision transition.

  Tested end to end on a step-level toy env (`tests/test_plugin.py`).
* **Serialisation** (`save`): `transitions.jsonl`, `hypotheses.json` (with stats and evidence ids),
  `events.jsonl`, `base_logp.json`, `meta.json` (config, constants, summary, calibration). `.gz` files are read
  transparently. `load` re-scores every hypothesis and **raises if the stored stats disagree** (tamper test).
  Predictions after reload are identical:
  - **V**: 242/242, 374/374 and 222/222 sampled queries on the three saved SLB models;
  - plus a unit test with drift and late feedback.

  This is acceptance test I.
* **Retrieval keys** (`Hypothesis.keys()`): `target:…`, `action:…`, `path:…`, `entity:…`, `value:…`,
  `temporal`. With a query, retrieval returns the applicable live hypotheses ranked by weight.
* **Adapter assumptions** (generic, documented):
  - `get_/find_/list_/…` prefixes mark reads;
  - entity type from the action name, or from `<type>_id`;
  - `*_id` keys link entities;
  - error = text starting with "Error", or a small `{error: …}` object.

## 5. Measurements

### 5.1 Data and visibility (V)

`extract_slb.py` reads `results/slb/slb_b1*/slb_b2*/rows.jsonl` (oracle runs excluded: their executor saw the
hidden policy) and `results/slb_chain/*/p2_retail_l1.jsonl`.

* Each row is projected **immediately** onto `instruction, timestamp, record, reward, phase`. task_id, family,
  slice, category, tier, answer_detail and trace are never read.
* Only `phase == "serving"` episodes are used. These are the ones whose score the learner receives.
* Records are parsed with v1's `parse_record` (imported with throw-away `servelearnbench` stubs).
* Any row of a scenario other than banking_l1/l2 or retail_l1 raises.

Tests poison every hidden field with marker strings and check that the transitions are byte-identical, and
that no hidden value of a real dev run appears in the extracted features.

Feedback is attached to the decision transition: the last state-changing call, or `finish` for a refusal. A
re-read that reveals a change is attributed to the last write as an effect. Banking writes return text, and
agents rarely re-read, so banking has no effect targets.

### 5.2 Protocol

`prequential.py`: every outcome field of every transition is predicted from earlier transitions only, then
observed. Feedback is predicted at the decision step and revealed either:

* at episode end (`episode`), or
* at the end of each block of 12 episodes (`block`). This is the SLB serving protocol, where feedback reaches the
  learner only through `Method.update`.

Baselines are updated at the same moments, with KT smoothing and an unseen-value mass:

* `freq_global`;
* `freq_action`: what a Phase I tool map knows;
* `freq_sig`: action + categorical args + id-type tags, backing off to the action. This is a strong baseline: it
  is handed the id-prefix feature the WM itself had to discover.

Metrics:

* accuracy, where "no prediction" counts as wrong;
* log-loss (nats, floor 1e-3);
* Brier and ECE;
* WM coverage (not abstained) and accuracy on covered;
* failure precision and recall (predicting reward < 1);
* learning curves by the number of earlier observations of the same (target, action), and by stream position.

**How much of this is development fit (honest account).**

* I developed the algorithm on the three primary streams and the toy env. Changes along the way:
  - the Bayes-factor mixture replaced an accuracy-times-prior vote that was badly calibrated;
  - cross-action defaults;
  - id-type tags;
  - local accuracy for cross-action rules;
  - the near-consistency requirement for overrides;
  - BALD;
  - rival thresholds;
  - re-explanation on contradiction;
  - a fix to entity identification.
* Most of these were motivated by calibration or the toy env, and none by banking feedback rules.
* The replication runs' headline lines were seen once, with an earlier version, and never used for tuning.
* No parameter sweep was run. Thresholds were set by argument. For example, `override_acc = 0.9` was set after a
  banking_l2 *shape* case: limit cases started returning `legs` after t ≈ 50 in 4 of 11 cases, and a 3/4 rule had
  overridden a 13/17 one.

### 5.3 Primary streams (V; `results/p2_wm/primary/*.json`, `results/p2_wm/primary_block/*.json`)

One run per scenario, chosen before measuring: the equal-budget SWM run for banking, and the DeepSeek SWM chain run
for retail. `episode` = feedback revealed at episode end; `block` = revealed after each block of 12 episodes.

| Stream (run) | Target | n | WM acc | WM cover / acc@cover | sig acc | action acc | global acc | WM log-loss | sig | action | WM ECE | sig ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| banking_l1 (slb_b1eq_swm_s0, episode) | status | 1356 | 0.999 | 1.00 / 1.000 | 0.994 | 0.994 | 0.999 | 0.008 | 0.071 | 0.055 | 0.003 | 0.029 |
| banking_l1 (slb_b1eq_swm_s0, episode) | shape | 1356 | 0.974 | 0.98 / 0.987 | 0.982 | 0.741 | 0.183 | 0.133 | 0.103 | 0.658 | 0.035 | 0.029 |
| banking_l1 (slb_b1eq_swm_s0, episode) | reward | 336 | 0.878 | 0.99 / 0.880 | 0.878 | 0.860 | 0.878 | 0.330 | 0.366 | 0.385 | 0.032 | 0.035 |
| banking_l2 (slb_b2eq_swm_s0, episode) | status | 2116 | 1.000 | 1.00 / 1.000 | 0.995 | 0.995 | 1.000 | 0.005 | 0.058 | 0.044 | 0.002 | 0.024 |
| banking_l2 (slb_b2eq_swm_s0, episode) | shape | 2116 | 0.941 | 0.98 / 0.955 | 0.947 | 0.692 | 0.162 | 0.284 | 0.189 | 0.855 | 0.023 | 0.023 |
| banking_l2 (slb_b2eq_swm_s0, episode) | reward | 500 | 0.836 | 0.99 / 0.842 | 0.836 | 0.844 | 0.846 | 0.429 | 0.473 | 0.493 | 0.024 | 0.064 |
| retail_l1 (slb_chain_b1r1_swm_ds_s0, episode) | status | 1331 | 0.999 | 1.00 / 1.000 | 0.993 | 0.993 | 0.999 | 0.009 | 0.078 | 0.062 | 0.003 | 0.029 |
| retail_l1 (slb_chain_b1r1_swm_ds_s0, episode) | shape | 1331 | 0.905 | 0.99 / 0.914 | 0.912 | 0.719 | 0.158 | 0.198 | 0.204 | 0.628 | 0.033 | 0.032 |
| retail_l1 (slb_chain_b1r1_swm_ds_s0, episode) | effect | 524 | 0.801 | 0.83 / 0.959 | 0.735 | 0.735 | 0.632 | 0.907 | 1.128 | 1.128 | 0.080 | 0.043 |
| retail_l1 (slb_chain_b1r1_swm_ds_s0, episode) | reward | 219 | 0.895 | 0.97 / 0.920 | 0.836 | 0.813 | 0.699 | 0.285 | 0.493 | 0.514 | 0.065 | 0.035 |
| banking_l1 (slb_b1eq_swm_s0, block) | reward | 336 | 0.848 | 0.96 / 0.880 | 0.854 | 0.842 | 0.851 | 0.547 | 0.481 | 0.493 | 0.033 | 0.042 |
| banking_l2 (slb_b2eq_swm_s0, block) | reward | 500 | 0.814 | 0.97 / 0.834 | 0.822 | 0.832 | 0.838 | 0.562 | 0.524 | 0.541 | 0.025 | 0.067 |
| retail_l1 (slb_chain_b1r1_swm_ds_s0, block) | reward | 219 | 0.877 | 0.95 / 0.927 | 0.822 | 0.808 | 0.671 | 0.594 | 0.622 | 0.646 | 0.056 | 0.048 |

Failure prediction (reward < 1 predicted at the decision step; WM counts only non-abstained):

| Stream | mode | failures | WM precision / recall | sig precision / recall | action precision / recall |
|---|---|---|---|---|---|
| banking_l1 | episode | 40 | 0.50 / 0.55 | 0.53 / 0.42 | 0.43 / 0.30 |
| banking_l2 | episode | 71 | 0.42 / 0.34 | 0.43 / 0.32 | 0.43 / 0.18 |
| retail_l1 | episode | 64 | 0.89 / 0.80 | 0.74 / 0.75 | 0.69 / 0.73 |
| banking_l1 | block | 40 | 0.49 / 0.42 | 0.52 / 0.28 | 0.43 / 0.23 |
| banking_l2 | block | 71 | 0.35 / 0.25 | 0.36 / 0.23 | 0.36 / 0.13 |
| retail_l1 | block | 64 | 0.94 / 0.75 | 0.77 / 0.73 | 0.73 / 0.73 |

Model size and events at the end of each stream (per-episode mode):

| Stream | transitions | episodes | hypotheses (supported / live / refuted / retired) | surprise events | proposals accepted / proposed | seconds |
|---|---|---|---|---|---|---|
| banking_l1 | 1692 | 336 | 1289 (500 / 473 / 316 / 0) | novel 8, mispredicted 69, hypothesis_refuted 443, drift_suspected 130 | 1289 / 8037 | 3.2 |
| banking_l2 | 2616 | 500 | 3617 (1277 / 638 / 177 / 1525) | novel 13, mispredicted 196, hypothesis_refuted 1590, drift_suspected 661 | 3617 / 26057 | 19.5 |
| retail_l1 | 1550 | 219 | 3044 (387 / 1400 / 349 / 908) | novel 16, mispredicted 239, hypothesis_refuted 2515, drift_suspected 101 | 3044 / 15115 | 9.7 |

### 5.4 Replication over all dev runs (V; `results/p2_wm/all_runs/AGGREGATE.json`)

Mean [min, max] over runs; "WM best" counts runs where the WM's log-loss is lower than every baseline's, and runs where its accuracy is at least every baseline's.

| Scenario | Target | runs | slots | WM acc | freq_sig acc | freq_action acc | WM log-loss | freq_sig log-loss | WM ECE | WM best log-loss | WM best/tied acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| banking_l1 | overall | 15 | 45938 | 0.975 [0.968, 0.979] | 0.976 [0.966, 0.980] | 0.866 [0.820, 0.905] | 0.100 [0.088, 0.117] | 0.119 [0.107, 0.145] | 0.020 | 15/15 | 4/15 |
| banking_l1 | status | 15 | 20449 | 0.999 [0.998, 0.999] | 0.994 [0.992, 0.995] | 0.994 [0.992, 0.995] | 0.010 [0.007, 0.017] | 0.072 [0.059, 0.093] | 0.003 | 0/15 | 15/15 |
| banking_l1 | shape | 15 | 20449 | 0.975 [0.966, 0.983] | 0.982 [0.975, 0.987] | 0.739 [0.654, 0.821] | 0.131 [0.101, 0.159] | 0.100 [0.076, 0.132] | 0.035 | 0/15 | 0/15 |
| banking_l1 | reward | 15 | 5040 | 0.872 [0.812, 0.929] | 0.875 [0.795, 0.934] | 0.863 [0.768, 0.941] | 0.337 [0.223, 0.473] | 0.386 [0.269, 0.531] | 0.041 | 13/15 | 5/15 |
| banking_l2 | overall | 14 | 75799 | 0.956 [0.936, 0.966] | 0.956 [0.931, 0.968] | 0.824 [0.766, 0.880] | 0.164 [0.124, 0.238] | 0.155 [0.118, 0.236] | 0.012 | 1/14 | 7/14 |
| banking_l2 | status | 14 | 34576 | 0.998 [0.991, 1.000] | 0.994 [0.984, 0.997] | 0.994 [0.984, 0.997] | 0.014 [0.004, 0.069] | 0.060 [0.038, 0.130] | 0.004 | 3/14 | 13/14 |
| banking_l2 | shape | 14 | 34576 | 0.948 [0.929, 0.964] | 0.954 [0.935, 0.968] | 0.667 [0.546, 0.815] | 0.247 [0.176, 0.327] | 0.170 [0.117, 0.254] | 0.021 | 0/14 | 0/14 |
| banking_l2 | reward | 14 | 6647 | 0.781 [0.704, 0.872] | 0.766 [0.658, 0.872] | 0.762 [0.630, 0.866] | 0.509 [0.387, 0.626] | 0.567 [0.426, 0.688] | 0.042 | 12/14 | 7/14 |
| retail_l1 | overall | 4 | 9714 | 0.913 [0.900, 0.925] | 0.899 [0.878, 0.917] | 0.835 [0.819, 0.851] | 0.289 [0.234, 0.364] | 0.374 [0.301, 0.474] | 0.031 | 4/4 | 4/4 |
| retail_l1 | status | 4 | 3787 | 0.998 [0.995, 0.999] | 0.987 [0.980, 0.993] | 0.987 [0.980, 0.993] | 0.019 [0.008, 0.035] | 0.123 [0.078, 0.183] | 0.005 | 0/4 | 3/4 |
| retail_l1 | shape | 4 | 3787 | 0.888 [0.869, 0.905] | 0.895 [0.874, 0.915] | 0.740 [0.683, 0.800] | 0.266 [0.198, 0.351] | 0.269 [0.204, 0.357] | 0.041 | 3/4 | 1/4 |
| retail_l1 | effect | 4 | 1496 | 0.787 [0.762, 0.801] | 0.724 [0.700, 0.736] | 0.724 [0.700, 0.736] | 0.947 [0.907, 1.038] | 1.148 [1.116, 1.216] | 0.090 | 4/4 | 4/4 |
| retail_l1 | reward | 4 | 644 | 0.870 [0.844, 0.895] | 0.830 [0.800, 0.849] | 0.780 [0.713, 0.835] | 0.385 [0.285, 0.450] | 0.575 [0.471, 0.673] | 0.070 | 4/4 | 4/4 |

Runs (per-episode feedback timing):

* banking_l1: slb_b1_g_notesc_glm_s0, slb_b1_g_rag_s0, slb_b1_g_swm_glm_s0, slb_b1_g_swm_glm_s1, slb_b1_notesc_s0, slb_b1_notesc_s1, slb_b1_swm_pro_s0, slb_b1_swm_s0, slb_b1_swm_s1, slb_b1eq_notesc_s0, slb_b1eq_notesc_s1, slb_b1eq_notesc_s2, slb_b1eq_swm_s0, slb_b1eq_swm_s1, slb_b1eq_swm_s2
* banking_l2: slb_b2_g_notesc_glm_s0, slb_b2_g_swm_glm_s0, slb_b2_notesc_s0, slb_b2_notesc_s1, slb_b2_swm_s0, slb_b2_swm_s1, slb_b2_swmv2_s0, slb_b2_swmv2_s1, slb_b2eq_notesc_s0, slb_b2eq_notesc_s1, slb_b2eq_notesc_s2, slb_b2eq_swm_s0, slb_b2eq_swm_s1, slb_b2eq_swm_s2
* retail_l1: slb_chain_b1r1_notes_consolidated_scoped_glm_s0, slb_chain_b1r1_notesc_ds_s0, slb_chain_b1r1_swm_ds_s0, slb_chain_b1r1_swm_glm_s0

That is 15 banking_l1, 14 banking_l2 and 4 retail_l1 runs: every non-oracle dev run that has serving data. The
blind and transfer runs have test episodes only.

* **Feedback (`reward`).** The WM's log-loss is lower than every baseline's in 13/15, 12/14 and 4/4 runs.
  Accuracy: retail 0.870 vs 0.830; banking_l2 0.781 vs 0.766; banking_l1 0.872 vs 0.875.
* **Shape.** The WM is below `freq_sig` in every banking run, by 0.6–0.7 points of mean accuracy. `freq_sig` is handed
  the id-type tag that determines the return shape. The WM must first be surprised before it proposes the rule,
  and after drift it keeps some mass on competing rules (I).
* **Status.** The status target is nearly constant. Its global frequency has the lowest log-loss (e.g. 0.0077 vs the WM's 0.0084 on the banking_l1
  primary stream).

### 5.5 Learning curves and sample efficiency

**Accuracy vs number of transitions observed so far** (all targets pooled; WM / freq_sig / freq_action; per-episode feedback):

| observed before | 0-24 | 25-49 | 50-99 | 100-199 | 200-399 | 400-799 | 800-1599 | 1600-3199 |
|---|---|---|---|---|---|---|---|---|
| banking_l1 | 0.69 / 0.53 / 0.45 (n=49) | 0.82 / 0.82 / 0.64 (n=45) | 0.96 / 0.97 / 0.76 (n=94) | 0.96 / 0.98 / 0.79 (n=185) | 0.97 / 0.97 / 0.87 (n=364) | 0.98 / 0.99 / 0.90 (n=720) | 0.99 / 0.99 / 0.89 (n=1430) | 0.97 / 0.98 / 0.84 (n=161) |
| banking_l2 | 0.62 / 0.52 / 0.42 (n=48) | 0.85 / 0.81 / 0.60 (n=48) | 0.93 / 0.95 / 0.71 (n=95) | 0.94 / 0.94 / 0.75 (n=189) | 0.96 / 0.95 / 0.84 (n=368) | 0.95 / 0.95 / 0.84 (n=727) | 0.97 / 0.97 / 0.88 (n=1435) | 0.96 / 0.97 / 0.86 (n=1822) |
| retail_l1 | 0.67 / 0.56 / 0.52 (n=48) | 0.78 / 0.71 / 0.65 (n=55) | 0.86 / 0.83 / 0.72 (n=106) | 0.94 / 0.93 / 0.83 (n=214) | 0.93 / 0.93 / 0.87 (n=449) | 0.93 / 0.92 / 0.85 (n=882) | 0.93 / 0.92 / 0.84 (n=1651) | – |

**Accuracy and log-loss vs earlier observations of the same (target, action)** (WM / freq_sig; log-loss WM / freq_sig):

* retail_l1 `reward`: k=0-0 (n=5): 0.20/0.00, ll 1.84/6.91; k=1-1 (n=5): 1.00/1.00, ll 0.31/0.29; k=2-2 (n=5): 0.60/0.60, ll 0.81/0.83; k=3-5 (n=15): 0.87/0.87, ll 0.35/0.34; k=6-10 (n=25): 0.76/0.80, ll 0.52/0.52; k=11-20 (n=50): 0.90/0.78, ll 0.29/0.38; k=21-50 (n=95): 0.96/0.88, ll 0.16/0.32; k=51-100 (n=19): 1.00/1.00, ll 0.01/0.04
* retail_l1 `effect`: k=0-0 (n=12): 0.25/0.00, ll 4.29/6.91; k=1-1 (n=12): 0.75/0.75, ll 0.60/0.56; k=2-2 (n=12): 0.75/0.75, ll 0.65/0.62; k=3-5 (n=36): 0.83/0.75, ll 0.69/0.72; k=6-10 (n=60): 0.83/0.75, ll 0.72/0.85; k=11-20 (n=120): 0.83/0.75, ll 0.80/0.98; k=21-50 (n=202): 0.81/0.75, ll 0.88/1.09; k=51-100 (n=70): 0.80/0.76, ll 0.98/1.13
* banking_l1 `reward`: k=0-0 (n=3): 0.67/0.00, ll 2.95/6.91; k=1-1 (n=3): 0.33/0.33, ll 1.19/1.02; k=2-2 (n=3): 0.33/0.33, ll 0.73/1.02; k=3-5 (n=9): 0.67/0.67, ll 0.75/0.73; k=6-10 (n=15): 0.73/0.73, ll 0.56/0.54; k=11-20 (n=30): 0.77/0.83, ll 0.51/0.43; k=21-50 (n=88): 0.94/0.88, ll 0.23/0.29; k=51-100 (n=92): 0.91/0.92, ll 0.28/0.27; k=101+ (n=93): 0.90/0.96, ll 0.21/0.19
* banking_l2 `reward`: k=0-0 (n=5): 0.20/0.00, ll 3.37/6.91; k=1-1 (n=5): 0.60/0.60, ll 0.71/0.73; k=2-2 (n=5): 1.00/0.80, ll 0.37/0.49; k=3-5 (n=15): 0.80/0.87, ll 0.58/0.48; k=6-10 (n=25): 0.72/0.72, ll 0.51/0.53; k=11-20 (n=49): 0.84/0.73, ll 0.38/0.43; k=21-50 (n=100): 0.79/0.78, ll 0.50/0.48; k=51-100 (n=100): 0.92/0.91, ll 0.28/0.36; k=101+ (n=196): 0.85/0.89, ll 0.38/0.36
* banking_l2 `shape`: k=0-0 (n=10): 0.00/0.00, ll 6.91/6.91; k=1-1 (n=10): 0.60/0.60, ll 0.72/0.73; k=2-2 (n=10): 0.70/0.70, ll 1.03/0.73; k=3-5 (n=30): 0.77/0.83, ll 0.90/0.49; k=6-10 (n=50): 0.88/0.94, ll 0.48/0.30; k=11-20 (n=99): 0.94/0.97, ll 0.28/0.14; k=21-50 (n=250): 0.96/0.96, ll 0.24/0.16; k=51-100 (n=350): 0.97/0.98, ll 0.14/0.09; k=101+ (n=1307): 0.95/0.95, ll 0.25/0.15

**Active identification of a hidden rule (V, synthetic; `results/p2_wm/toy_active_learning.json`, `python -m swm2.wm.tests.toyenv`).**
Toy shop (`tests/toyenv.py`): refunds above a hidden threshold get reward 0. Start from 2 observations (amount 50, 900);
each step queries one amount on a grid 10..1000 (step 10) and observes the outcome. The task is solved when all 100 grid points are
predicted correctly *and* confidently (not abstained). Cap 40 probes.

| hidden threshold | BALD probes | random probes, median of 10 | random runs unsolved at 40 |
|---|---|---|---|
| 230 | **10** | 35.0 | 4/10 |
| 170 | **10** | 30.5 | 4/10 |
| 640 | **8** | 40.0 | 7/10 |
| 75 | **5** | 35.5 | 5/10 |
| 455 | **13** | 40.0 | 8/10 |
| 333 | **11** | 34.0 | 5/10 |
| 812 | **7** | 40.0 | 7/10 |
| 95 | **6** | 40.0 | 6/10 |

Binary search is not perfect. Thresholds snap to simple numbers, so the last steps scan the gap in steps of the
grid (e.g. 420, 430, 440, 450, 460 for a threshold of 455). One counterexample is enough for a confident exception
(`test_one_shot_exception_and_unaffected_hypotheses_untouched`, `test_plugin.py`: a refund error is learned from one failure).

## 6. What this does and does not show

* **Shows.** Mechanically scored, revisable hypotheses predict tool outcomes as well as the best frequency table
  without being handed its features. Where outcomes depend on state and arguments (retail feedback and effects),
  they predict much better and with better calibration. Learned rules are readable and carry their evidence
  (e.g. `IF modify_pending_order_items AND order.payment_history#len > 1 THEN reward = 0 [41/41]`).
* **Does not show.**
  - That an agent gets better with it in the loop. That needs the executor and paid calls.
  - That an LLM proposer finds the banking policy mechanisms. The enumerative proposer does not: its banking
    feedback rules are near-defaults ("approve → 1"), so failures stay ~50% recall at 50% precision (banking_l1).
* **Caveats.**
  - The "reward" being predicted is the score of the *agent's own* decision. It mixes the hidden policy with
    the agent's competence, so it is not a policy oracle.
  - Many redundant rule variants survive (e.g. `> 1` and `> 1.5` on an integer count). Consolidation (L3) is
    not implemented here.
  - Drift detection fires often on noisy feedback rules (661 `drift_suspected` events on banking_l2). The dated
    rules it creates are scored like any other, but they inflate the pool.
  - Absence of an effect field means "not observed", not "no effect". An adapter that can observe absence
    should emit an explicit value.
  - The program sandbox is a validity filter, not a security boundary. Learned code should run under the
    project's OS-level sandbox.

## 7. Tests (V)

`PYTHONPYCACHEPREFIX=… /home/user/swm_ext/venvs/swm/bin/python -m pytest -q -p no:cacheprovider
src/swm2/wm/tests` → **37 passed in 11.3 s**.

| File | Covers |
|---|---|
| `test_hypothesis.py` | literals, threshold snapping, the sandbox (7 rejection cases), ids, dated validity |
| `test_model.py` | total scoring and counterexamples; the admission gate; abstention and learning a relational precondition; surprise events and listeners; a one-shot exception with unaffected hypotheses untouched; drift → dated rules, past and present predicted; EIG beats random; counterfactual probes; scripted proposer + late feedback + contract shape; retrieval and schema; save/load identity and tamper detection; calibration; transfer to an unseen tool |
| `test_extract.py` | record parsing, effect attribution, hidden-field poisoning, serving-only, disallowed scenarios refused, the arg-dereferencing tracker, real-dev-run smoke |
| `test_proposers_and_eval.py` | counterexample-guided enumeration; a fake LLM proposer, where the unsafe program is dropped, the over-general rule is rejected by the gate, and the program is admitted only because it fits all data; the prequential harness; determinism |
| `test_plugin.py` | the runtime plugin: an in-task note after a surprise, the `wm_predict` tool, one-shot learning from one failure |

## 8. What needs paid calls to validate, and estimated cost

| Experiment | Why | Calls | Est. cost |
|---|---|---|---|
| LLMProposer on surprises, replaying the three dev streams | does an LLM find the mechanisms the enumerator misses (banking feedback) and pass the gate? | about 1 call per mispredicted/refuted event, gated to score ≥ 3 bits and capped at 300 per stream; prompt ~2.5k tokens, output ~400 | DeepSeek-class ≈ $0.0005–0.001 per call → **≈ $0.5–1 for all three streams**; GPT-4o-class ≈ $0.01 per call → ≈ $10 |
| Acceptance B baseline: executor LLM asked to predict the outcome without the WM | the required comparison | one call per decision transition (1055 over the three streams) at ~3k tokens | DeepSeek-class ≈ $1–3; frontier ≈ $30 |
| Counterfactual check against a live env | acceptance B requires one | needs the SLB environment, not an LLM, for status/shape; for feedback it needs the env's own scoring of a probe episode | $0 LLM if probes are scripted; must run inside the ServeLearnBench venv with development scenarios only |
| In-loop A/B (executor with `WMPlugin` notes and `wm_predict`) | does prediction help the agent? | the same as one SLB dev run per arm | ≈ $2–5 per arm on DeepSeek, from v1 ledger magnitudes (I) |

## 9. Reproduction, environments, third-party records

```bash
cd swm && export PYTHONPYCACHEPREFIX=/tmp/pyc PY=/home/user/swm_ext/venvs/swm/bin/python
$PY -m swm2.wm.prequential --scenario retail_l1 --runs slb_chain_b1r1_swm_ds_s0 --out results/p2_wm/primary --save-model
$PY -m swm2.wm.prequential --scenario banking_l1 --out results/p2_wm/all_runs --no-slots    # all runs
$PY -m swm2.wm.prequential aggregate results/p2_wm/all_runs
$PY -m swm2.wm.tests.toyenv                                                                # §5.5 toy
```

* The runs take 1–20 s per stream, single CPU.
* New venv: `/home/user/swm_ext/venvs/wm_codewm` (Python 3.12.3, torch 2.x CPU and OneLife's test
  dependencies), used only to run OneLife's tests.
* Clones to record in `third_party.lock` (the lead owns it):
  - WorldCoder 9d9fc8d55b7537e2cc1e667a13185a0f2c9d9404 (MIT);
  - poe-world b499fb16a60793840a8ad97b3739518c7505ca3a (MIT);
  - onelife 0c84b75732beec9130df93d77e53db4b19a5d91c (no licence);
  - code-world-models e17e787b41137793bcef9f860bdfe9e6fc07b768 (Apache-2.0);
  - TheoryCoder 3a955a4a315d6732ec7daaa24848a8317c0e295f (no licence);
  - Theory-based-RL d0ec4929a91c5b644f9f1010d57d0662a808d1b5 (MIT);
  - AutumnSynth.jl e62edb9368c95c2271008ecb4e547afa4d2e393b (README only).

  No code was copied from any of them; the designs are reimplemented.
