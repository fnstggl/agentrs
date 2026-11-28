# CT — a history-dependent self-supervised predictive target (critical path items 2-3; PS-3)

Operator redirection 2026-11-28b §1 / §6 / §7 / §8. Code: `src/cam_live/predict/cpc.py` (new),
`predict/content.py` (`ensure_content_head` records the model configuration and creates the CT head when enabled),
`predict/providers.py` (registration, 4 lines). Tests: `tests/predict/test_ct_history_cpc.py`. Evidence:
`docs/evidence/CT/` (script `scripts/ct_replay.py`, results `*.json`). Change requests: `docs/change_requests/CT.md`.

## 1. The problem as measured before CT

* G3-act (real model, ST's long run): removing one decision's items moves the later beliefs by a median 3.3e-4
  relative (0.19 between consecutive decisions); cutting the window to the newest 3 items changes the world model's
  NLL by 7e-5 nats.
* PS §7: the architecture *can* carry an older item into the belief when a target needs it (full size, lag 8 / 96);
  CAM's real targets (`action.succeeded`, executor bookkeeping, a constant membership reading) do not need it —
  cutting the window to the goal + newest 3 changes the prequential NLL by <= 0.026 nats on three real stores.
  IMP's content target (the embedding of what an action returns, regressed from the decision latent) is a function
  of the action and the world, not of what the agent already knew.

So nothing CAM was trained to predict rewarded keeping its history; ignoring it was loss-optimal.

## 2. Design: `predict.cpc` (history-contrastive predictive coding)

All three terms read the belief `b` (or the decision latent `z = trunk(b, e_a, e_g)` of the executed candidate) —
the representation every prediction, the policy and the generator's bridge read — so whatever they teach has to be
carried by `b`. Targets are fixed functions of item texts under the **frozen base backbone** (LoRA switched off,
IMP's `ContentTarget.base_embeddings`, cached): no gradient reaches them and adapter training cannot move them.
Nothing names a task, a tool, a metric or a strategy.

1. **Novelty — "what is new".** For an executed decision, `nu = mean_r (1 - max_c cos(u_r, u_c))` over the items r
   its result added (result line, observations, documents, failures; outcome readings excluded as in IMP) and the
   items c of its decision context. 0: everything returned was already in the window (a repeated read, a setting
   that was already set, a refused request refused again); ~1: unlike anything the agent had. Predicted from `z` as
   a Gaussian (mean, log-variance; NLL in nats). The same action with the same result has a different target
   depending on the window — **the optimum needs the history by construction** — and the prediction is the
   candidate's expected new content: a learned, generic signal against redundant actions (§5 of the redirection)
   and the content part of an information value.
2. **Result — "what will I find".** InfoNCE from `z` over keys = the returned items of every record of the batch +
   the record's own context items. Positives: the returned item and every key with the same content (cos >=
   `dup_cos` = 0.95, so an identical earlier result in the window is the answer); the record's other returned items
   are masked. A contrastive lower bound on I(returned content; belief, action): IMP's content target without the
   16-dimensional regression.
3. **Recall — "what I know".** InfoNCE from `b` to items of its own window older than the newest 3, against items of
   the other windows that are not in its own. It keeps the content distinctions of what was read in the belief (PS
   measured them collapsing 12-51x in real checkpoints). **It makes `b` depend on older items by construction**, so
   when it is on, belief sensitivity alone is not evidence of *consequential* use (the arms below separate it).
4. **Counterfactual-history twins** (`counterfactual_twins`, `counterfactual` = 1.0). The first full-size run
   (§4.3, h1) showed the problem with (1)-(3) alone on a small replay store: the executed action's identity predicts
   its novelty once the action has been repeated a few times (33 identical `modify_guild` in `104208Z`), so the
   model memorised "this action returns nothing new" instead of reading the window (cut to newest 3: novelty NLL
   only 0.11 nats worse). Twins remove that shortcut generically: for a row whose returned content is already in its
   window, a copy of the record without those items (the first item stays) is encoded and trained with its own,
   recomputed targets. The targets are functions of (context, result), so a twin's are the true targets of "had it
   not seen this"; the same action and result now have two answers and only the window distinguishes them.
   This is context dropout aimed at the evidence the target depends on, not a hint about what to do.

Choices and why. (a) Plain CPC of the result against in-batch negatives was not chosen as the main term: in the
real stores the action alone identifies most results, so it does not need history. (b) No new recurrence, window or
core change (redirection §1: "do not assume that ... another prediction head resolves the problem"); the heads are
small readouts (`HistoryCPCHead`, ~0.7 M parameters at full size) and the question is whether the *belief* changes.
(c) The term weights are not tuned to make a measurement move; all defaults are as listed in `HistoryCPCConfig`.

Configuration: section `history_cpc` (`enabled` false by default; `weight` 0.25 as IMP's content loss; term weights
1.0; `dup_cos` 0.95; `recall_min_lag` 4; `counterfactual` 1.0; `action_readout` false — a diagnostic, §4.3 h5).
Unknown keys raise.

## 3. Integration (where it sits in the runtime)

* **Learner.** `predict.providers.default_providers` appends `HistoryCPCLoss` (frequent timescale, weight 0.25)
  when the model's configuration enables section `history_cpc`; the agent registers whatever `default_providers`
  returns, so the agent's `ContinualLearner` trains it with the other providers (shared replay batch, per-provider
  gradient, the learner's `max_share` balancing and per-group clipping) — **no agent change**. The configuration
  reaches the providers through the content head (`ensure_content_head` records `model.cfg` on it, a plain
  attribute, not state); without IMP's content head (`predict.content: false`) CT is unavailable.
* **Head and checkpoints.** `ensure_content_head` creates the CT head with the other heads when the section is on,
  so a restore finds it (a head created lazily at the first loss would find its saved weights unexpected). A
  checkpoint written before CT restores with the head's weights reported missing and its seeded initialisation
  (tested); the live run's checkpoints are unaffected while the section is off (nothing is created).
* **Decision time.** `candidate_novelty_for(model, items, goal, actions)` computes each candidate's predicted novelty
  through the same tokenizer / core / trunk path as the learner. Recording it per candidate is change request CT-1
  (agent.py is CB's); no selection rule reads it.
* **Measurement.** `evaluate_records` (per record: novelty target / prediction / NLL, result and recall NLL with a
  fixed key set, so values are comparable across window conditions) and `record_history_nll` (same signature as
  IMP's `record_content_nll`: keys and targets from the *stored* record, input from the given one, so a record with
  an earlier decision's items removed gives a realised information value).

## 4. Evidence (four levels)

### 4.1 (a) Implementation correctness — `tests/predict/test_ct_history_cpc.py` (CPU, debug scale)

* the novelty target is 0 for a result already in the window and `1 - max cos` otherwise (hand computation), 1 for
  an empty window; the same action and result have different targets under different histories;
* `_info_nce` equals the hand-computed multi-positive InfoNCE; in `result_terms` an identical earlier result in the
  window is a positive and the record's other returned item is masked (both checked against a hand computation);
* the gradients of all three terms w.r.t. `z` and `b` pass `torch.autograd.gradcheck` (float64);
* **separating test** (the PS discipline on the real debug-scale path): every record executes the same action; half
  of the windows already hold, 8 items back, the item the action returns. Trained 150 steps with the full window vs
  with the goal + newest 3 (same objective, seeds, steps): held-out novelty NLL **-0.97 (full) vs 0.29 (cut)**,
  and removing the older item moves the belief by 1.76 relative (`docs/evidence/CT/measured_tests.json`; asserted:
  a margin of 0.3 nats and > 1e-2) — the objective's optimum needs the older item and the core learns to carry it;
* counterfactual twins drop exactly the repeated items (never the first item), keep the decision, and their target
  says "new"; `p = 0` gives none;
* registration only when enabled, unknown keys raise, gradients reach the head and `exp.core`, a pre-CT checkpoint
  restores with the head reported missing, the target embeddings carry no gradient.

### 4.2 (b) Integration into the actual runtime

* `test_the_agents_continual_learner_trains_it_on_the_runtime_path`: a debug-scale `CamLiveAgent` with section
  `history_cpc` on, LabWorld lifetime of 6 decisions through `eval.runner.run_lifetime`: the provider is in
  `agent.learner.providers`, the learner's update records carry a finite `history_cpc` loss, the checkpoint
  restores the trained head bit-exactly into a rebuilt agent (and it differs from the seeded initialisation).
* CT-1 (decision-time recording, agent.py hook, change request): `test_hook_records_the_learned_novelty_of_every_
  candidate_at_decision_time` passes on a patched copy (every candidate of every decision carries a finite
  `hcpc_novelty` and a positive sd; off: no head, nothing recorded) and is skipped on HEAD with the CR's name.
* **Full size, the real runtime path** (h4; `docs/evidence/CT/staging/`): `eval.competence run --arm Bp --plan
  PLAN:staging --plan-decisions 20 --set history_cpc.enabled=true` on a copy of 94a4493 + CT-1 (code snapshot
  `runs/cam_live/ct/code_94a4493_ct1`), Qwen3-4B + 50m core, the operator's planning objective against the staging
  Discord. 20 decisions in one hold (16.5 s per decision, 24 s of training): the agent's continual learner ran 2
  frequent updates with `history_cpc` among its providers (`learner_updates.jsonl`), the checkpoint carries the head,
  and **every candidate of all 20 decisions carries a recorded learned novelty** (`ct_staging_records.json`). After
  2 updates the predictions are still near the initialisation (chosen action 0.50, first vs second half 0.509 /
  0.496) — 20 decisions are far too little to learn it online; within a decision their rank agrees weakly with CB's
  count-based novelty (Spearman 0.28). This run shows integration, not an effect: no rule reads the value, and there
  is no paired arm with the section off (its competence numbers — executable 0.45, 3 identical repeats — are not
  comparable with CB's Bp run, which had other objectives before it and other code).

### 4.3 (c) Causal influence on CAM's real experience — full size (Qwen3-4B + 50m core, GPU)

Protocol (`docs/evidence/CT/scripts/ct_replay.py`): paired prequential replay of read-only copies of CAM's own live
planning stores, records in time order; each record is scored *before* any training on it, then 2 AdamW steps on a
replay batch of 8 (the record + uniform earlier ones) with the learner's combination (per-provider gradients,
`max_share` 0.9 on the experiential group, per-group clipping 1.0, configured learning rates: experiential 1e-4,
heads 3e-4; F1 on). Arms differ only in the loss set: `base` = world-model loss + IMP's content loss (the agent's
frequent prediction providers); `ct` = base + CT; `ct_cut3` = ct with every context the model reads (training and
measurement) cut to the goal + newest 3 items — the separating control: the same objective met without history.
Window measurements keep targets and keys from the stored, full context and cut only the model's input.
"Held out": the second store measured with weights trained on the first store only (never trained on it).

Data (exact text, `ct_summarize.older_only`): in `104208Z` 52 of 120 records and in `144554Z` 58 of 120 return an
item that only the window *older* than the newest 3 already holds (5 and 0 have it in the newest 3) — the real
experience does contain history the novelty target depends on.

**h1 (first design, no twins), `104208Z` alone, in-sample final measurement** (`full_size/h1_104208Z.json`):

| | base | ct (no twins) |
|---|---:|---:|
| prequential world NLL | 0.345 | 0.430 |
| novelty NLL full / goal + newest 3 | 0.733 / 0.733 | -2.094 / -1.981 |
| result NLL full / cut | 3.125 / 3.125 | 0.355 / 0.357 |
| world NLL full / cut | -0.036 / -0.037 | 0.035 / 0.035 |
| belief sensitivity (G3-act: rel. change of the 2 later beliefs when one decision's items are removed), untrained -> trained | 0.0061 -> **0.00087** | 0.0061 -> 0.0016 |
| single-item beliefs: pairwise relative distance, untrained -> trained | 0.63 -> 0.14 | 0.63 -> 0.19 |
| decision beliefs: pairwise relative distance (trained) | 0.051 | 0.149 |

`base` reproduces G3-act / PS on this store: after training, the belief is ~7x less sensitive to an older decision
than at initialisation, nothing measured depends on the window beyond the newest 3, and single-item beliefs collapse
4x. `ct` without twins learns its targets (novelty NLL -2.09 vs 0.73) but almost without the window (0.11 nats):
the 33 identical `modify_guild` executions let the action's identity stand in for the history. This diagnosis led to
the counterfactual twins (§2 item 4).

**h2 (design as committed, with twins), chain `104208Z` -> `144554Z`** (`full_size/h2_chain_ct.json`; hold 15.5 min,
1.5 min over the 14-min rule — the second store's final measurements took longer than estimated):

| `ct` | held out (`144554Z`, weights from `104208Z`) | final (`144554Z`, after training on it) |
|---|---:|---:|
| novelty NLL full / goal + newest 3 | **-1.476 / -0.359** (cut worse on 110 of 120 records) | -1.291 / 0.626 (113 of 120) |
| ... on the 58 records whose repeated content only the older window holds | -1.539 / -0.060 (gap 1.48) | -1.372 / 1.061 (gap 2.43) |
| ... on the other 62 | gap 0.78 | gap 1.43 |
| world-model NLL full / cut | **-0.027 / 0.117** | -0.186 / -0.074 |
| IMP content NLL (16 dims) full / cut | 12.79 / 13.41 | 7.34 / 8.34 |
| recall NLL full / cut | 0.686 / 1.405 | 0.251 / 1.181 |
| result NLL full / cut | 1.061 / 1.064 | 0.335 / 0.361 |
| belief sensitivity (median rel.) / consecutive-decision scale | **0.028** / 0.053 | 0.020 / 0.054 |

Experiential gradient share over the run: world model 0.69, CT 0.28, IMP content 0.03.

**h3, the separating control: `ct_cut3` (the same objective trained and measured with the goal + newest 3 only),
same chain, held out on `144554Z`** (`full_size/h3_chain_ct_cut3.json`):

| held out on `144554Z` | `ct` (full window) | `ct_cut3` (no history beyond the newest 3) | difference (paired over the 120 records) |
|---|---:|---:|---:|
| novelty NLL | -1.476 | -1.353 | **0.12 nats** for the history, bootstrap 95 % CI [-0.03, 0.27]; `ct` better on 52 % of records |
| ... the 58 records whose repeated content only the older window holds | -1.539 | | 0.09 [-0.02, 0.20] |
| repeat detection: AUROC of low predicted novelty for results already in the window (target < 0.02, 81 of 120) | **0.58** | 0.51 | |
| Spearman(predicted, realised novelty) | 0.22 | -0.01 | |
| world-model NLL | -0.027 | **-0.053** | history-free better by 0.026 |
| IMP content NLL / result NLL / recall NLL | 12.79 / 1.061 / 0.686 | 12.79 / 1.100 / 0.687 | |
| prequential on `104208Z` (novelty / world) | -1.072 / 0.444 | -1.008 / 0.421 | |

**Reading.** The large full-vs-cut gaps of the `ct` model in h2 (novelty 1.12 nats, world 0.14 nats held out) are
mostly what cutting the window does to a model trained on full windows (a distribution shift), not information the
history adds: a model that never had the older items does almost as well on the novelty target (0.12 nats, CI
includes 0) and better on the world model's targets. What the history demonstrably adds held out is a weak ranking
signal (repeat AUROC 0.58 vs 0.51, Spearman 0.22 vs 0). At the same time the belief is no longer insensitive to its
history in absolute terms: G3-act's measure is 0.020-0.028 against 0.00087 for `base` after the same training and
3.3e-4 in G3-act's checkpoint. Relative to how much the belief moves between consecutive decisions the change is
smaller: 0.37-0.53 for `ct` against 0.17 for `base` (0.0009 / 0.0052) — `base` training makes the belief nearly
static overall, `ct` keeps it moving (consecutive scale 0.054 vs 0.0052) and older items take a larger share of
that movement. The belief *carries* older items; on this experience that barely helps any prediction measured out
of sample.

**h5 (one hold, 12.5 min): (i) diagnostic arm `ct_xattn`** — the novelty head additionally reads the window's token
latents with the candidate's action embedding as the attention query (`ActionReadout`, output projection zero at
initialisation; config `action_readout`), i.e. an action-conditioned read of the history that bypasses the
candidate-independent belief `b`; same chain, held out on `144554Z` (`full_size/h5_chain_ct_xattn.json`):

| held out on `144554Z` | `ct` | `ct_xattn` | `ct_cut3` (history-free) |
|---|---:|---:|---:|
| novelty NLL | **-1.476** | -1.012 | -1.353 |
| repeat AUROC / Spearman(pred, realised) | 0.58 / 0.22 | **0.71 / 0.43** | 0.51 / -0.01 |
| world-model NLL | -0.027 | 0.049 | -0.053 |
| prequential novelty / world NLL on `104208Z` | -1.072 / 0.444 | -1.074 / 0.439 | -1.008 / 0.421 |

The action-conditioned read ranks held-out repeats clearly better (AUROC 0.71) but is worse calibrated (NLL -1.01)
and costs the world model 0.08 nats held out. One seed; it is a diagnostic, not proposed.

**(ii) The trained weights on stores they never saw** (`full_size/h5_eval.json`; `ct` weights from h2 = trained on
both live stores; `ct_cut3` weights from h3 = trained history-free on `104208Z` only, so the two are not equally
trained): novelty NLL with the full window, repeat AUROC, and the executed action's predicted novelty by the number
of identical earlier executions whose results are in its window.

| unseen store | records (repeats) | `ct` NLL / AUROC | `ct_cut3` NLL / AUROC | `ct`: chosen action's predicted novelty, 0 / 1 / 2-4 / >= 5 earlier identical executions (Spearman) |
|---|---:|---:|---:|---|
| live planning `083454Z` (same task, first attempt) | 36 (19) | -0.84 / **0.80** | -0.98 / 0.41 | 0.132 / 0.106 / 0.077 / 0.069 (-0.61) |
| ST long staging run | 52 (33) | 0.40 / 0.47 | **-1.22 / 0.69** | 0.159 / 0.175 / 0.166 / 0.143 (+0.20) |
| `x0_E_s0` (software task family) | 41 (16) | 1.78 / 0.16 | 3.12 / 0.28 | 0.151 / 0.166 / 0.171 / 0.159 (+0.28) |
| CT's staging run (h4) | 20 (10) | 0.62 / 0.58 | -1.16 / 0.41 | 0.158 / 0.121 / 0.121 / - (-0.70) |

Belief sensitivity with the `ct` weights on these stores: 0.013 / 0.015 / 0.0046 / 0.027 (consecutive scale 0.14 /
0.076 / 0.005 / 0.17). On the first live attempt and on CT's staging run of the same planning objective the learned
signal recognises repeated actions (AUROC 0.80 / 0.58; the predicted novelty of the executed action falls with each
identical earlier execution). On a staging run with different operations and on another task family it does not
(0.47, 0.16), and a history-free model is better calibrated on 3 of 4 stores. Generalisation beyond the experience
it was trained on is not established.

### 4.4 (d) Decisions and improvement

* **Decisions: no change, by construction.** No selection rule, VOI or information value reads CT's outputs; CT-1
  records the learned novelty only. In CB's decision loop (`backbone_prior`) a learned score enters with the LCB of
  its verified-progress coefficient (0 without verified evidence), so even a used learned signal would have had no
  weight in the staging run.
* **Would it change them if used?** Offline, on the recorded candidate sets of `144554Z` with the trained weights
  (in-sample): the executed action's predicted novelty falls 0.096 -> 0.079 -> 0.054 -> 0.055 with 0 / 1 / 2-4 / >= 5
  identical earlier executions in the window (Spearman -0.50). Another candidate was predicted to return more that
  is new in 86-95 % of decisions with an executed repeat — but also in 88 % of first executions, so "a more novel
  alternative exists" is not by itself discriminative. Held out on the first live attempt: the same falling pattern
  (Spearman -0.61); on the ST staging run and the software task: not.
* **Realised information value** (ST's protocol: NLL of the next 2 decisions' targets without minus with one
  decision's returned items): the CT result term gives mean -1e-4 nats (55 % positive) on `144554Z` and at most
  1.1e-3 in magnitude on the unseen stores — noise, so it is **not** proposed as the content part of ST's information value. The world
  model's IV is small and mostly positive (0.0012 nats, 78 % positive on `144554Z`; 0.0016 / 0.0012 / -0.0002 /
  0.0029 on the unseen stores) — no base comparison was run for it.
* **Improvement: none measured.** Prequential world-model NLL on `104208Z` 0.345 (base) -> 0.444 (ct): CT costs the
  world model 0.10 nats there (it takes 28 % of the experiential gradient). No competence comparison was run.

## 5. Diagnosis (the operator's checklist, as far as CT's measurements reach)

* **Predictive targets solvable without previous information — yes, and this is the main finding.** Every target
  CAM was trained on needed no history (PS). CT's novelty target is defined by the history, and 52-58 of 120 records
  of each live store return content only the older window holds; yet held out, a model that never sees the older
  items predicts it about as well (0.12 nats, CI includes 0), because in this experience the action, the goal and
  the newest items predict redundancy nearly as well (the behaviour was highly repetitive: one action executed 33
  times). The full-vs-cut gaps measured on a model trained on full windows (1.1-1.9 nats here; PS's and G3-act's
  method) mix distribution shift with information use — the history-free control separates them and should be part
  of every such claim.
* **Objectives that encourage ignoring content — confirmed on a real store:** world + content training alone drives
  the belief's sensitivity to an older decision from 0.0061 to 0.00087 and single-item beliefs 4x closer (F1 on, lr
  1e-4). CT counteracts the first (0.020-0.028, the belief keeps moving: consecutive scale 0.054 vs 0.0052), **not**
  the second (single-item beliefs 0.63 -> 0.17-0.19 vs 0.14).
* **Memorisation by action identity** (new): on a small replay store the executed action identifies its novelty
  after a few repetitions; without counterfactual twins CT learned its target almost without the window (0.11
  nats). Twins are a generic remedy, not a hint.
* **Action-conditioned representation:** the belief is computed independently of the candidate, so "would this
  action return something I already have" is a membership query through a pooled vector. An action-conditioned
  read of the window (diagnostic `ct_xattn`) ranks held-out repeats better (AUROC 0.71 vs 0.58) but is worse
  calibrated and costs the world model — suggestive, one seed, not established.
* **Gradient propagation / architecture:** not limiting for this target: the debug-scale separating test learns the
  older item (NLL -0.97 vs 0.29) and the full-size core became history-sensitive within 240 steps.
* **Insufficient informative experience:** yes for the novelty target's generalisation: two stores of one task; the
  learned signal transfers to the same task's first attempt and CT's own staging run, not to other operations or
  task families.

## 6. What is not done / not established

* No decision uses CT; no paired staging comparison CT on / off; no competence or learning improvement measured.
* Held out, history is not shown to improve any prediction significantly (novelty 0.12 nats, CI [-0.03, 0.27];
  world model worse than the history-free control). The repeat-ranking signal is weak (AUROC 0.58) on the matched
  held-out store and fails to transfer to other task families.
* One seed per arm; 2 steps per record; 240 records of training at most; `ct_cut3` weights for the unseen-store
  table were trained on one store only.
* The novelty target's scale is compressed (median 0.003, 90th percentile 0.09 on `144554Z`): cosines of mean-pooled
  frozen-backbone states are high for most texts of a window, so "new" is a small number; a better-spread content
  geometry (e.g. a whitened or contrastively calibrated embedding) was not tried.
* `history_cpc.enabled` stays false; CT-1 (recording) is proposed; no change request for selection / VOI / ST's
  information value, because the evidence does not support it yet.
* Process: hold h2 took 15.5 min (1.5 over the 14-min rule); five holds in total (h1-h5). Two short CPU tests ran
  while a hold of mine was active (a 45-s pytest at the start of h4, a 15-s single-thread smoke during h4).
* Pre-existing failure seen in the regression run: `tests/predict/test_int3a_eligibility.py::test_a_record_checked_
  before_its_verdict_becomes_eligible_for_the_evaluator` fails when its file runs (passes alone); it fails
  identically on a clean snapshot of `bd26a0e` (before CT's commits) and passes on `d6f8534` — not caused by CT.
## 7. Reproduce

```
# (a), (b): CPU, debug scale (the hook test needs CT-1 applied, else it is skipped with the CR's name)
.venv/bin/python -m pytest cam_live/tests/predict/test_ct_history_cpc.py -q --rootdir=cam_live
# (c): full size, each run takes the shared GPU lock itself; stores are read-only copies
S=<copies of runs/cam_live/live/discord-100-planning-20261128T{104208Z,144554Z}/learner/experience.sqlite>
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --source $S104 --arms base,ct --out h1.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --chain --source $S104,$S144 --arms ct --save-weights W --out h2.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --chain --stop-after-heldout --source $S104,$S144 --arms ct_cut3 --out h3.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --load-weights W/ct.pt --source <unseen stores> --out eval.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_summarize.py h1.json h2.json ...     # tables + older-only split
# staging run (CT on, CT-1 applied in a copy of the tree)
PYTHONPATH=<copy>/cam_live/src .venv/bin/python -m cam_live.eval.competence run --arm Bp --plan PLAN:staging \
    --plan-decisions 20 --root R --out R/Bp_ct.json --set history_cpc.enabled=true
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_staging.py R/.../learner/experience.sqlite --out stg.json
```

