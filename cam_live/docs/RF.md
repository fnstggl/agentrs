# RF — generalized environmental feedback and continually learned reward (operator directive 2026-12-03)

Branch `feat/cam-reward` (from `feat/cam-live` 9e1ca0780). Code: `src/cam_live/feedback/` (new), `eval/feedbacklab.py`
(new), small guarded changes in `agent.py`, `runtime/loop.py`, `runtime/budget.py`, `predict/heads.py`,
`predict/trust.py`, `reward/metalearner.py`, `harness/publishing.py`, `harness/skills.py`. Tests: `tests/feedback/`,
`tests/runtime/test_rf_progress_review.py`, `tests/integration/test_rf_feedback_agent.py`. Evidence:
`docs/evidence/RF/`. Everything new is **off by default**; nothing here changes the live run until the live session
integrates it at a run transition.

<!-- RESULTS-SUMMARY -->

## 1. Audit (directive section 2): what CAM's environment currently teaches it

### 1.1 The live numbers (runs 2-11, read-only from `runs/cam_live/live/*/`)

| quantity | value |
|---|---|
| executed actions | 822: `internal.inspect` 342, `internal.request_operator` 76, `discord.get_member_events` 59, `wait` 55, `discord.get_guild_stats` 42, `web.search` 41, ... — no `discord.send_message`, no invite, no publication |
| verified readings of the objective metric | 802 `membership.confirmed`, every one 0 |
| meta-updates of R_psi | 819 attempted, **0 applied**: 447 zero advantage, 328 too few independent outcomes, 44 other |
| delayed consequence questions the environment asked | 0 (only `discord.send_message` / `discord.create_invite` declare one; neither ran) |
| learner questions measured by the runtime | ~4,800 answered "unobservable" (`action.succeeded`, `result.new`, `action.refused`, `observed.*` — questions the agent answers itself; see 1.4 D5) |
| budget reviews counted as progress with 0 effects and 0 verifier gain | run 8: 22 of 23, run 10: 5 of 6, ... (`docs/evidence/RF/budget_review_replay.json`) |

### 1.2 Which consequences become what (code reading, file:line on `feat/cam-live` 9e1ca0780)

**(A) training targets of neural weights.** `WorldModelLoss` trains on every matured (query, outcome) of a record —
the agent's own questions, the environment's declared ones, `expected_outcomes` (`learning_api.py:98-125`,
`predict/providers.py:41-47`); verified status is not required. In live that was: the goal-metric readings (all 0),
`action.succeeded`, the consequence head's `result.new` / `action.refused`, `observed.*` next readings. The world
model is already **metric-conditioned** (query embedding of "metric: description" + hashed metric + kind + horizon +
exposure, `nn/model.py:272-305`, `predict/world.py:368-398`), so no new prediction architecture is needed: what it lacks
is data. The evaluator trains on signed `VerifiedOutcome`s only. LCL trains on `verifiable` intermediate outcomes
(Discord responses / joins) — none occurred live.

**(B) reward / meta-learner utility.** Only signed, goal-relevant verifier readings (`reward/metalearner.py:214-216`,
`admit_measurements` 710-729) and signed objective outcomes. In live: `membership.confirmed`, constant 0. The bootstrap
reward adds learning progress, delta V, epistemic change, realised information value. No environmental quantity
(views, replies, joins, exit codes, HTTP status, site analytics) enters any reward or utility.

**(C) stored only.** Site analytics (`publish.get_analytics`: requests, page views, visitors), Discord counts
(members, messages, invite uses), HTTP / JSON numbers, sandbox and job metrics — as context tokens and log lines;
`VerifiedOutcome.secondary` (retention, participation, consented feedback, operating cost) is never read by the
learner; event-link "simple" credit is computed but not used in live (no `attributing` objective).

**(D) dropped.** The Discord consequence question behind `publish.submit` (the publication's result was rebuilt
without the sub-action's `expected_outcomes`) and inside `skill.run` steps; learner answers the store rejects
(`rec.queries` is not indexed); observations of kind `metric` in the proposer digest.

**(E) influence on decisions.** The proposer prompt (recent observations with up to 8 quantities), the signed verified
progress line, LCL's U(a), LA's calibrated residual, the world model's `q_goal`, consequence-head p_ok / p_new, the
runtime budget review.

### 1.3 Why the learned intrinsic reward never gained authority

R_psi's outer objective and its validity evidence (RW) are defined on signed verified utility only. In live that
utility is identically 0, so (i) every meta-gradient is 0 (`zero_advantage` 447 of 819) or refused for lack of
independent outcome groups, (ii) the validity e-processes never see an informative pair, and the bootstrap mix stays
1. This is not a defect of the meta-gradient (RW verified it against finite differences) but of the *signal*: a
sparse objective that has not moved gives any learned reward nothing to agree with. Richer feedback can only help
if (a) CAM's actions produce consequences (live: it does not act outward), (b) those consequences are measured and
reach learning (live: no path), and (c) their *value* for the objective is learned from verified outcomes that vary —
which, for the live objective, has not yet happened. (a) is a behaviour question (multiscale gen 2, the progress review
below), (b) is built here, (c) is built here and validated where verified outcomes vary (FeedbackLab, section 4).

### 1.4 Defects found (and fixed here unless stated)

* **D1 stale question templates (latent misattribution).** `agent._learn_templates` turned the environment's question
  `discord.human_responses.<channel>.<message>` into a template keyed by operation, and `canonical_query` stripped only
  the action id: every later `discord.send_message` candidate asked about the *first* message, the runtime queued that
  question (not covered by the new message's own question) and the verifier measured the first message's responses
  as the new action's outcome (scored predictions, fast-layer update). `trust.is_level` also read such a family as an
  unattributed level. Latent: no send executed live. Fix: `canonical_query` replaces artifact-id segments by
  `{artifact}`; `is_level` treats `{artifact}` families as attributed; the runtime never queues a placeholder metric
  (`predict/heads.py`, `predict/trust.py`, `runtime/loop.py._add_learner_queries`). The world model now shares what it
  learns about "responses to a message CAM posted" across messages.
* **D2 publication and skill results dropped consequence questions** (`harness/publishing.py._submit`,
  `harness/skills.py._run_skill`): now carried onto the returned result.
* **D3 progress review counted read-only novelty as progress** (directive section 13; `runtime/budget.py:180`):
  new rule, section 3.8.
* **D4 `VerifiedOutcome.secondary` unused** (retention, participation, feedback, operating cost): with the hub on they
  become verified objective-scope readings in the ledger (`FeedbackHub.on_verified`, only when the signature checked;
  no decision is credited with them).
* **D5 self-answered learner questions logged as unobservable**: the runtime queues `action.succeeded`, `result.new`,
  `action.refused`, `observed.*` (not covered by an environment question) and `env.measure` answers "unobservable";
  the agent answers them itself, but `predictions.jsonl` therefore holds no resolution of any execution prediction,
  so calibration of consequence predictions cannot be measured from the exported logs. Not changed (follow-up: the
  runtime answers `action.succeeded` / `action.refused` from the result it holds, or skips self-answered questions).
* **D6 event links are flagged goal-relevant regardless of content** (`credit/links.py:275-322`): a `job_finished`
  event yields provisional "simple" credit worth `wall_s`. Harmless in live (simple credit unused there); not changed.

## 2. What was built (directive sections 3-17), and what it reuses

Five representations are kept apart (section 5): **A** observed consequences (`feedback.ledger`), **B** predicted
consequences (the existing world model, now also trained on re-measured consequences), **C** estimated objective
value (`feedback.value`, always labelled `estimate`), **D** information / learning value (the existing bootstrap
terms), **E** verified achievement (the verifier and `reward.integrity.OutcomeLedger`, untouched).

### 2.1 Measurement representation and discovery (section 3) — `feedback/metrics.py`

`MetricDescriptor`: key, meaning (the text the shared network encodes), unit, outcome kind, semantics (`level` /
`cumulative` / `increment` / `event`), scope (action / artifact / account / objective / environment), source,
provenance (verifier / platform_api / environment_result / observation / self), reliability, verified flag. It
carries **no value or sign**. `MetricRegistry` discovers metrics only in data an authorized interface already returned:
outcome questions the environment declared, `Quantity` items, numeric leaves of structured payloads (identifiers, time
stamps and list items skipped; non-word key segments become `*`, so no name or id becomes a metric key), and tool
schemas (`arg_schema["x-metrics"]`, the extension point for harness adapters). Unavailable is never 0; conflicting or
falling cumulative readings lower reliability. `split_metric` separates the shared metric key from the artifact
instance.

### 2.2 Asynchronous feedback (section 4) — `feedback/ledger.py`, `feedback/obligations.py`

`ConsequenceLedger`: append-only, hash-chained (verified on replay), one event per reading; readings become changes —
anchor (delta from a creator-declared baseline, else unknown), change (negative kept), late (0: interval already
credited), correction, increment, removed (once per artifact), unavailable (never 0). Invariant (tested): the
credited deltas of an artifact sum to latest reading minus first known level regardless of order, repetition or
correction. Each event keeps its origin (decision, experience, action, objective, operation, time, strategy /
procedure ids, policy versions), horizon since origin, provenance, reliability.

`ObligationBook`: pending outcome obligations re-issue *only questions the environment declared* for an artifact
CAM created, at adaptive intervals (grow x2 while unchanged, shrink x0.5 while changing, within [5 min, 2 days]),
end after the horizon (14 days), after settling unchanged, on removal or repeated unavailability; one outstanding
question each; persisted and carried across run transitions (outstanding questions re-issued). The runtime schedules
them in its existing pending queue (origin `obligation`) and measures them through the existing paths — verifier for
`verifiable` questions, the environment adapter otherwise. No new permission, path or data source.

### 2.3 World model on all consequences (section 6)

Reused unchanged: each answered re-measurement is appended to its record as a question asked at the action's end with
the horizon at which it was answered, plus its answer (the store's permitted change), so `WorldModelLoss` trains the
metric-conditioned heads on every consequence at every horizon it was measured — without making the record pending
again for LCL or the verified-progress bookkeeping.

### 2.4 Goal-conditioned learned value of consequences (sections 7, 8, 10, 14) — `feedback/value.py`

    V(t | g) = sum_e w_theta(g, m_e, h_e, rho_e) * delta_e / s_m

over the consequence events e of decision t observed so far. `w_theta` is a small network of the goal embedding, the
metric descriptor's embedding (the shared network's semantic encoder in the agent; a hashed word / trigram embedding
in diagnostics) and the event's horizon, reliability, provenance and semantics. Linear in the observed changes, so the
same model fits per-decision verified progress and unattributed verified level changes over intervals (return
decomposition), and correlated metrics reporting one consequence share its weight in a joint fit instead of each being
credited with it (section 10: no double counting). Zero-initialised output: an untrained value is 0 for every
consequence. Bootstrapped ensemble (5 members) for epistemic uncertainty; the provisional value is shrunk by it.
Targets: verified outcomes only, both at the moment the decision was noted and when final (hindsight with horizon
conditioning). Directly attributable consequences only (artifact origin) enter a decision's value: an action that
merely preceded a change gets nothing from it. **Level-only objectives** (the live membership objective: the verifier
measures a count, not who caused it) use `HubConfig.targets="interval"`, chosen by the agent from whether the
environment attributes outcomes: each interval between two signed level readings is one sample (every attributable
consequence observed in it -> the level change), so no decision is credited with the growth that merely followed it
(section 10); per-decision notes and authority are off in that mode (`consequence_interval` journal rows record each
interval's estimate and error).

### 2.5 Authority (sections 8, 11, 12) — `feedback/authority.py`

The learned value can replace only the *provisional* goal value CAM already uses for decisions whose verified outcome
is pending (`reward.inner` goal term; the calibrated decision-time prediction, else nothing). It gets weight only by
RW's prospective validity test (`reward.validity.ProspectiveValidity`, reused unchanged): units noted at
`note_after_s` after the action (before their verified outcome is final), only decisions with observed consequences
(the population the value is used on), disjoint pairs, sign agreement with later verified progress, anytime-valid
betting e-processes, fixed-sequence walk of the baseline weight; lowering requires beating the mixture in force *and*
8 never-trained value networks, the fixed "more of every engagement number" proxy and all their negations. Revocation:
a restartable e-process on the value's disagreement with verified outcomes since its promotion returns authority to 0
and restarts the evidence. A new objective resets authority (the learned value is kept). `credit_fn` enters it into the
goal term only while authority > 0; `MetaLearner.provisional_utility` (off) lets R_psi's pooled meta-gradient use it
for matured, unverified decisions (section 7's extension of the meta-learned reward: dense, but grounded).

Integrity (section 12): the value never reaches the verifier, the ledger, or the objective; observed readings are
`observed`, estimates `estimate`, verified outcomes stay the only supervision; nothing fabricated or self-reported is
a target; an engagement number has no built-in sign (the experiments' misleading channels test exactly this).

### 2.6 Progress review (section 13) — `runtime/budget.py`, `RuntimeConfig.progress_rule`

`"novelty"` (default, unchanged) or `"consequence"`: verified gain, confirmed effects and observed consequences of
CAM's own actions are progress; novel read-only content counts for at most `progress_information_reviews` (1) reviews
in a row; open consequence questions of earlier actions defer a stall at most `progress_awaiting_reviews` (2) times
(`budget_review_awaiting`). Each review reports `progress_kind`.

### 2.7 Multiscale (section 9)

Coordinated by design with `feat/cam-ms2`, not duplicated: ledger origins carry `strategy` / `procedure` ids;
`ObligationBook.pending_for(strategy=, procedure=)` answers "are this strategy's consequences still arriving" (gen 2's
`suspend` decision); the learned value is the neural, goal-conditioned counterpart of gen 2's tabular
`MilestoneModel` Bayes factors (which value an intermediate outcome only after it was seen in achieving pursuits). The
hand-off is listed in section 6.

### 2.8 Observability (section 17)

The runtime logs the hub's records as their own events in `events.jsonl` (exported every 30 min by
`tools/export_live_logs.py` with its existing scrubbing; no new file): `consequence_reading` (label `observed`: metric,
change, horizon, provenance, reliability), `consequence_value` (label `estimate`: value, spread, baseline, model
version, authority), `consequence_outcome` (verified progress and the estimate's error), `consequence_authority`
(evidence decisions), `consequence_value_update` (applied refits), `feedback_step`, `feedback_scheduled`. No new
model inference for reporting.

### 2.9 Browser-based environmental feedback (operator amendment §19) — `feedback/page_metrics.py`, runtime

The generalized feedback does not depend on platform APIs: CAM can follow any page it may read through the browser.

* **Discovery and extraction from ordinary pages** (`page_metrics.extract`): from a structured browser observation
  (visible-text digest, control names, tables, headings, and what perception already parsed) every count the page
  shows, in the general forms pages use — labelled (`Visitors: 1,234`, `Stars 45`, `Comments (4)`), number before a
  noun (`1,234 views`, `57 points by ... | 12 comments`), dashboard cards (a label line and a number line) and table
  cells — with the words shown, the section (nearest heading, numbers removed so it stays stable), occurrence and a
  confidence. Time expressions, scale maxima (`out of 5 stars`), numbers glued to names and per-person list items are
  not counts; nothing is invented. No code knows any site.
* **Tracking** (`page_metrics.match`): a locator (key, section, occurrence) finds the same measurement on a later
  observation, also after the page was re-arranged; a measurement no longer shown is missing (never 0); new ones are
  added; HTTP 404 / 410 is removal.
* **Persistent references** (`FeedbackHub.watch_page`): a page CAM published (`publish.submit` names its address) or a
  page CAM chose to follow with the new tool `internal.watch(url, kind, reason)` (artifact or account page; off unless
  `InternalExecutor(watch_tool=True)` or `CAM_FEEDBACK_WATCH=1` in the environment service: it changes the live tool
  set). For an artifact, what the page showed when the reference was made is the baseline, so later changes are its
  consequences; account / dashboard changes are recorded without crediting any decision. Metric keys
  `web.<site>.<key>` carry their meaning, section, source and the extraction confidence as reliability.
* **Scheduled observation without deliberation** (`LiveRuntime._watch_measure`): the hub's obligation for a page
  becomes a due question of category `browser_watch`; the runtime itself performs `browser.open_tab` →
  `browser.navigate` → `browser.close_tab` in the isolated read-only session `research:watch` (never the identity
  session or the learner's tabs), each primitive authorized by the policy like any action (destination rules, rate
  limits, audit), at most 4 per cycle, intervals adapting to whether the page changed (5 min - 2 days per page).
  One observation costs up to three read primitives against the task's hourly read budget
  (`limits.adaptive.read_actions_per_hour`, 240 in the live task), so a handful of followed pages use a small share of
  it; the authorization service, not this code, enforces the limit. The page goes to the hub
  (readings, value learning, world-model targets of the originating decision) and one factual line ("scheduled
  observation of <url>: view 1,290 (+56), like 26 (+2)") to the learner's context; no decision is taken.
* **Not done**: authenticated dashboards need the identity session (persistent cookies) and therefore a background-tab
  protocol in the browser service owned by the procedural session (feat/cam-ms2) — agreed, not built; visual
  extraction (screenshots / grounding models) is not used: the live task offers no `visual.*` tools.
* **Validation** (`tests/harness/env/test_rf_page_metrics.py`, `test_rf_watch_runtime.py`, real Chromium,
  `-m browser`): seven unfamiliar layouts (`harness/staging/feedback_sites.py`: forum thread, blog post, code
  repository, analytics dashboard, store listing, video page, Q&A) — every ground-truth count discovered (recall 1.0),
  at most one stray metric, every tracked measurement re-identified with its new value after the counts changed,
  removal detected; through the real runtime, a page followed once is observed on schedule, its changes reach the
  ledger as changes of the originating artifact, the obligation outcomes are unverified, the learner's context gets the
  factual line, and no action other than the single `internal.watch` and waits is ever decided.

<!-- EXPERIMENTS -->

## 5. Integration proposal (directive section 18; for the live session, at a run transition)

Integration preserves the lifetime: nothing here changes weights, optimizer states, the experience store, the reward
mixer or the verifier; the hub state rides in the agent checkpoint (`aux_state.agent.feedback`) and through lifetime
warm starts (obligations re-issued in the new run, authority re-earned for the run's objective); a checkpoint without
it starts the hub empty (`restore_report.feedback_restored = False`).

| change | switch | evidence | recommendation |
|---|---|---|---|
| D1 artifact-id canonical questions + runtime skips placeholder metrics | none (code) | `test_canonical_query_strips_artifact_ids...`; 0 of the 11 metrics CAM ever predicted live are affected (neutral today) | integrate: fixes the misattribution CAM's first outward messages would trigger |
| D2 publication / skill results keep consequence questions | none (code) | harness skill and publishing tests (227 passed) | integrate |
| D4 verifier secondary measures into the ledger | with `feedback.enabled` | `test_verified_secondary_measures...` | with the hub |
| §19 page references, scheduled read-only browser observation, generic page metrics | `feedback.enabled` + `CAM_FEEDBACK_WATCH=1` (tool) | 2 real-browser tests (seven unfamiliar layouts; runtime schedule) | integrate with the hub; the tool changes the live tool set (live session's decision) |
| consequence ledger, obligations, re-measurements through verifier / environment, world-model targets at every measured horizon, value learning, journal records | `feedback.enabled: true`, `use_value: false` | 16 unit tests; `test_rf_feedback_agent` (agent + real runtime: obligations scheduled with origin `obligation`, measured by the environment and never verified, re-measurements attached at their horizon, labelled records logged, checkpoint round trip) | integrate as a permanent default (observation and learning only; no decision influence). Live today it has nothing to follow until CAM posts or creates an invite |
| progress review under `consequence` | `runtime.progress_rule: consequence` (+ `progress_information_reviews`, `progress_awaiting_reviews`) | 2 tests + the 12 existing AR tests; replay of runs 2-11 | the live session's decision: under the replay every run 2-11 would have stopped at review 3 (~36 decisions) instead of being extended on read-only novelty. Its effect on what CAM then does (the stall observation reaches the learner sooner) is not measured |
| learned value in the goal term of pending decisions | `feedback.use_value: true` | section 4 | see section 4's conclusion |
| learned value in R_psi's pooled meta-gradient | `feedback.meta_provisional: true` | section 4 (`learned_meta`) | experimental |

## 6. Limitations and next steps

* **The live objective cannot ground a learned value yet.** The value learns what consequences are worth from
  verified outcomes that vary; `membership.confirmed` has not varied. Until it does, the value's authority for the live
  objective stays 0 (correctly), whatever is measured. What can change that is behaviour (outward actions whose
  consequences are measured), which is the multiscale / progress-review side, and transfer from objectives whose
  verified outcomes do vary (section 4.4).
* **Interval (level-only) evidence for authority** is not defined: in a level-only objective the value learns from
  intervals and records its prediction errors, but cannot gain decision authority (that needs a prospective interval
  test - next step).
* **Debug scale only.** FeedbackLab runs the debug backbone and core on CPU; no GPU or real-model run was made.
* **D5** (runtime logs self-answered learner questions as unobservable) and **D6** (event links always goal-relevant)
  are reported, not fixed.
* **Multiscale hand-off.** `Origin.strategy` / `procedure` are not filled by the agent yet (gen 2's controller is on
  `feat/cam-ms2`); `ObligationBook.pending_for` is ready for its `suspend` decision.
* **World-model gain from re-measurements** (better consequence predictions at longer horizons) is wired and tested
  for plumbing, not measured.

