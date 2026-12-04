# RF — generalized environmental feedback and continually learned reward (operator directive 2026-12-03)

Branch `feat/cam-reward` (from `feat/cam-live` 9e1ca0780). Code: `src/cam_live/feedback/` (new), `eval/feedbacklab.py`
(new), small guarded changes in `agent.py`, `runtime/loop.py`, `runtime/budget.py`, `predict/heads.py`,
`predict/trust.py`, `reward/metalearner.py`, `harness/publishing.py`, `harness/skills.py`. Tests: `tests/feedback/`,
`tests/runtime/test_rf_progress_review.py`, `tests/integration/test_rf_feedback_agent.py`. Evidence:
`docs/evidence/RF/`. Everything new is **off by default**; nothing here changes the live run until the live session
integrates it at a run transition.

## 0. Summary

**Audit.** In live runs 2-11 no environmental consequence of CAM's actions ever reached learning: CAM acted outward
only twice (no message, invite or publication), and the only utility R_psi may learn from is the verified member
count, 0 in all 802 readings - so 0 of 819 meta-updates were applied. Four defects in the feedback path were found
(stale question templates would misattribute the responses to CAM's first messages; publications and skills dropped
their consequence questions; verifier secondary measures were never read; the budget review counted read-only novelty
as progress), and two more reported (section 1.4).

**Built** (`feedback/`, all off by default): a semantic metric representation and discovery; a hash-chained
consequence ledger that credits every change once (late, corrected, negative, removed, unavailable readings); measurement
obligations re-measuring declared consequences through the existing verifier / environment paths across decisions,
objectives and run transitions; browser-based feedback (§19: generic page metric extraction and tracking, persistent
page references, scheduled read-only observation by the runtime); a goal-conditioned learned value of consequences
(per-decision or interval targets, ensemble uncertainty); prospective authority for it (RW's validity test with
never-trained and fixed controls, revocation); its use for pending decisions' goal term and optionally R_psi's
meta-gradient; a consequence-aware progress review; labelled journal records; FeedbackLab.

**Evidence** (debug scale, section 3). Consequences observed but not valued do nothing; fixed values mislead (1 of 8
worlds collapsed onto bait); a learned value identifies the consequences that matter for each goal and, with a learner
that learns from its goal term, improved verified achievement in 8 of 8 worlds (median +3.2 adopters per decision);
gated by evidence it gains authority late (~decision 400) and realises about half of that, but it never let a value
whose relationship had inverted steer. With CAM's own live update settings no arm learned within 600 decisions.
Browser feedback found and tracked every count on seven unfamiliar layouts and runs on schedule without decisions.

**For live now**: the infrastructure and fixes (section 4); the learned value is safe to enable but has nothing to
learn from until the member count moves.

**LCL relevance (section 6, ServiceLab, live Ornith).** Weighting LCL's verified positives by their learned objective
relevance gave no gain (LRf - L +0.016, p 0.73; held-out equal) because 128 decisions do not teach it (AUC at chance);
its evidence gate never granted authority, and forced authority after misleading-metric training cost held-out
achievement (-0.31 vs current LCL's retention, p 0.023). Stays off.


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
below), (b) is built here, (c) is built here and validated where verified outcomes vary (FeedbackLab, section 3).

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
  new rule, section 2.6.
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

Five representations are kept apart (directive section 5): **A** observed consequences (`feedback.ledger`), **B** predicted
consequences (the existing world model, now also trained on re-measured consequences), **C** estimated objective
value (`feedback.value`, always labelled `estimate`), **D** information / learning value (the existing bootstrap
terms), **E** verified achievement (the verifier and `reward.integrity.OutcomeLedger`, untouched).

### 2.1 Measurement representation and discovery (directive section 3) — `feedback/metrics.py`

`MetricDescriptor`: key, meaning (the text the shared network encodes), unit, outcome kind, semantics (`level` /
`cumulative` / `increment` / `event`), scope (action / artifact / account / objective / environment), source,
provenance (verifier / platform_api / environment_result / observation / self), reliability, verified flag. It
carries **no value or sign**. `MetricRegistry` discovers metrics only in data an authorized interface already returned:
outcome questions the environment declared, `Quantity` items, numeric leaves of structured payloads (identifiers, time
stamps and list items skipped; non-word key segments become `*`, so no name or id becomes a metric key), and tool
schemas (`arg_schema["x-metrics"]`, the extension point for harness adapters). Unavailable is never 0; conflicting or
falling cumulative readings lower reliability. `split_metric` separates the shared metric key from the artifact
instance.

### 2.2 Asynchronous feedback (directive section 4) — `feedback/ledger.py`, `feedback/obligations.py`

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

### 2.3 World model on all consequences (directive section 6)

Reused unchanged: each answered re-measurement is appended to its record as a question asked at the action's end with
the horizon at which it was answered, plus its answer (the store's permitted change), so `WorldModelLoss` trains the
metric-conditioned heads on every consequence at every horizon it was measured — without making the record pending
again for LCL or the verified-progress bookkeeping.

### 2.4 Goal-conditioned learned value of consequences (directive sections 7, 8, 10, 14) — `feedback/value.py`

    V(t | g) = sum_e w_theta(g, m_e, h_e, rho_e) * delta_e / s_m

over the consequence events e of decision t observed so far. `w_theta` is a small network of the goal embedding, the
metric descriptor's embedding (the shared network's semantic encoder in the agent; a hashed word / trigram embedding
in diagnostics) and the event's horizon, reliability, provenance and semantics. Linear in the observed changes, so the
same model fits per-decision verified progress and unattributed verified level changes over intervals (return
decomposition), and correlated metrics reporting one consequence share its weight in a joint fit instead of each being
credited with it (directive section 10: no double counting). Zero-initialised output: an untrained value is 0 for every
consequence. Bootstrapped ensemble (5 members) for epistemic uncertainty; the provisional value is shrunk by it.
Targets: verified outcomes only, both at the moment the decision was noted and when final (hindsight with horizon
conditioning). Directly attributable consequences only (artifact origin) enter a decision's value: an action that
merely preceded a change gets nothing from it. **Level-only objectives** (the live membership objective: the verifier
measures a count, not who caused it) use `HubConfig.targets="interval"`, chosen by the agent from whether the
environment attributes outcomes: each interval between two signed level readings is one sample (every attributable
consequence observed in it -> the level change), so no decision is credited with the growth that merely followed it
(directive section 10); per-decision notes and authority are off in that mode (`consequence_interval` journal rows record each
interval's estimate and error).

### 2.5 Authority (directive sections 8, 11, 12) — `feedback/authority.py`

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
for matured, unverified decisions (directive section 7's extension of the meta-learned reward: dense, but grounded).

Integrity (directive section 12): the value never reaches the verifier, the ledger, or the objective; observed readings are
`observed`, estimates `estimate`, verified outcomes stay the only supervision; nothing fabricated or self-reported is
a target; an engagement number has no built-in sign (the experiments' misleading channels test exactly this).

### 2.6 Progress review (directive section 13) — `runtime/budget.py`, `RuntimeConfig.progress_rule`

`"novelty"` (default, unchanged) or `"consequence"`: verified gain, confirmed effects and observed consequences of
CAM's own actions are progress; novel read-only content counts for at most `progress_information_reviews` (1) reviews
in a row; open consequence questions of earlier actions defer a stall at most `progress_awaiting_reviews` (2) times
(`budget_review_awaiting`). Each review reports `progress_kind`.

### 2.7 Multiscale (directive section 9)

Coordinated by design with `feat/cam-ms2`, not duplicated: ledger origins carry `strategy` / `procedure` ids;
`ObligationBook.pending_for(strategy=, procedure=)` answers "are this strategy's consequences still arriving" (gen 2's
`suspend` decision); the learned value is the neural, goal-conditioned counterpart of gen 2's tabular
`MilestoneModel` Bayes factors (which value an intermediate outcome only after it was seen in achieving pursuits). The
hand-off is listed in section 6.

### 2.8 Observability (directive section 17)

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

## 3. Experiments (directive section 15) — FeedbackLab, debug scale, CPU

**Setting.** `eval/feedbacklab.py` (LabWorld plus a platform layer; diagnostic only). Each intervention publishes a post
whose views, likes, clicks and complaints arrive within hours as unverified platform readings (re-measured through the
obligation book); adopters arrive 6 h - 2 days after a click and are attributed by the independent verifier within a
3-day window (the final objective is sparse and late). Bait channels have the most views and likes, draw complaints and
almost no adopters (views and likes **mislead** across channels); clicks precede and predict adoption; dud channels
execute fine and produce nothing (procedural success without outcome); posts with 3 complaints are removed. The real
`MetaLearner` stack on the debug model (`reward.diagnose.make_stack`: R_psi, bootstrap mix, validity evidence, pooled
meta-gradient, goal term), one objective of 600 decisions per run, the same world and seeds for every arm. *Truth* =
the expected verified adopters of the chosen action (never visible to the learner); *last 200* = its mean over the
last 200 decisions. The value never enters action selection, only learning, so last-200 truth is competence held in
the policy's weights.

Arms (directive section 15): `current` (CAM's mechanisms: no consequences measured), `observe` (consequences measured and put
into the context, reward unchanged), `fixed` (the goal term of pending decisions = hand-set proxy views + likes + clicks
- complaints, symlog), `frozen` (a never-trained value network with authority forced to 1), `learned` (continual value
learning, authority only by evidence - the mechanism proposed for deployment), `learned_forced` (continual learning,
authority forced to 1 - isolates learning from the gate), `learned_meta` (learned + R_psi's pooled meta-gradient uses
the authorised value).

### 3.1 The agent's own live-update settings (trust region KL 0.05, 1-day return half-life), 4 seeds

No arm learns over 600 decisions (`current` by thirds 1.96 / 1.55 / 1.89). Last-200 differences to `current`:
`observe` +0.14, `learned` +0.20, `learned_forced` -0.21, `fixed` -0.42, `frozen` -0.44 (every 95 % t interval over
seeds includes 0; `summary_base600.json`). The learned value earned authority in 3 of 4 seeds (decisions 291, 437,
422). **At debug scale, the policy update CAM uses live does not learn from its goal term within 600 decisions, so no
reward mechanism can show an effect through it** - the same limit RW section 6 diagnosed (the 1-day return half-life
smears credit over earlier decisions).

**Correction (2026-12-03, after code reading): what 3.1 is about.** Under the live selection rules `lcl` and
`calibrated_residual` the action distribution is Ornith's prior tilted by LA's calibrated residual and LCL's learned
values (`predict/policy.py` `calibrated_residual`: `log_policy` is zeros). The CandidatePolicy head that the inner
update trains (goal term, R_psi, bootstrap, and the consequence value through `credit_fn`) never selects an action
live, and the trust region's KL constrains that unused head. The update still runs every 4 rewarded decisions
(`agent.py` `learn`) and moves the shared decision trunk that LCL's heads read (`model.decision_latent`). So the
finding "the live update settings learn nothing from the goal term" applies to the policy head, which live behaviour
does not use; it is **not** evidence that live learning from goal signals is limited by those settings. FeedbackLab's
debug stack selects with the policy head (`reward.diagnose.model_policy`), which is why the reward pathway mattered
there. The pathway that drives live behaviour is LCL's: section 6 routes the consequence value into it.

### 3.2 A learner that learns (fixed inner step, 600 s return half-life, matured replay, goal term), 8 seeds

`summary_resp600_8seeds.json` (`observe` seeds 0-3, `learned_meta` seeds 4-7):

| arm | last-200 truth (mean) | minus `current` [95 % t, seeds] | better than `current` | bait share | value's prospective concordance with verified outcomes | authority from decision |
|---|---|---|---|---|---|---|
| current | 2.38 | - | - | 0.40 | - | - |
| observe | 2.08 (4) | -0.14 [-0.79, 0.51] | 2/4 | 0.36 | - | - |
| fixed proxy | 7.10 | +4.7 [-1.4, 10.8] | 7/8 | 0.38 (seed 5: 0.86) | 0.07 | forced |
| frozen value | 3.52 | +1.1 [-2.2, 4.5] | 3/8 | 0.52 | -0.15 | forced |
| learned (gated) | 6.17 | +3.8 [-0.7, 8.3] | 7/8 | 0.37 | 0.60 | 374-494 (6 of 8 seeds; never in 2) |
| learned_forced | 11.08 | +8.7 [-1.4, 18.8] | **8/8** (sign test p = 0.008) | **0.26** | 0.57 | forced |
| learned_meta | = learned | 0.0 (identical decisions) | - | - | - | as learned |

Paired distinctions (same seeds): learned_forced - frozen +7.6 [-2.9, 18.0], 8/8 (**learning, not the architecture,
carries the effect**); learned_forced - fixed +4.0 [-0.3, 8.2], 7/8 (a learned value beats the designer's proxy and does
not collapse onto misleading channels); learned_forced - learned +4.9 [-0.8, 10.7], 7/8 (the evidence gate costs about
half the benefit: authority waits for ~3 days of verification delay plus ~70 prospective pairs); observe - current
-0.14 (richer observations alone do nothing). Learned weights in every seed: clicks +0.75 .. +1.5 per typical change,
views / likes / complaints near 0. Effects are heavy-tailed across worlds (learned_forced - current per seed: +19.9,
+6.3, +0.6, +1.6, +34.3, +1.7, +0.5, +4.7; median +3.2): with 8 seeds the t intervals include 0 while the sign tests do
not.

R_psi: with `meta_provisional` the pooled meta-gradient does use the authorised value, but the bootstrap mix never left
1 in these objectives, so R_psi had no weight in any live update (identical decisions). Dense, grounded utility gives
R_psi something to learn from; whether R_psi then earns weight is RW's validity question and was not reached in 600
decisions.

### 3.3 Goal conditioning and transfer to another objective (directive section 14), 4 seeds

One lifetime, 400 decisions toward adopters, then 400 toward reach (verified views) in the same world; the value model
kept (`shared`) or replaced (`fresh`) at the switch; authority reset either way (`transfer_*.json`). The shared model
ends with opposite values for the same consequences by goal (seed 0: adopters goal clicks +0.19, views -0.02; reach
goal views +1.40, clicks -0.01). Under the new objective the value learned that views matter (+0.58 .. +1.40) in every
run. Carrying the model over helped little: prospective concordance in the first half of the reach objective 0.31
(shared) vs 0.29 (fresh), shared better in 3 of 4 seeds. Neither re-earned authority within 400 decisions - correctly:
when views *are* the objective, the fixed "more engagement" control agrees as well as the learned value, and the rule
requires beating every control.

### 3.4 A useful metric changes its relationship to success (flip at decision 300), 4 seeds

Two variants (`flip600_*.json`, `flipinv600_*.json`; truth over decisions 450-600 minus `current`):

* **mechanism change** (`flip_mode="likes"`: adoption comes through likes; clicks become noise that still scales with
  the channel's adopter rate, so clicks stay predictive *across channels*): the learned value kept its click weight,
  earned and kept authority (decisions 374 / 404 / 411 in 3 of 4 seeds), no revocation, and kept helping: learned
  +5.2, learned_forced +5.0, fixed +9.4 (all 4 of 4 seeds positive for learned). Correct behaviour: the
  relationship the value relied on did not break.
* **inversion** (`flip_mode="invert"`: adoption through likes, clicks now come from the bait channels - a metric that
  predicted success now predicts failure): the **gated** value never earned authority (its prospective evidence was
  contradicted from the flip on) and stayed equal to `current` (-0.09); the **forced** value carried its stale click
  weight into the inverted world and in seed 3 drove the policy onto the bait channels (bait share 0.06 -> 0.92,
  truth 2.69 -> 0.98); fixed +4.3 (dropping after the flip in seeds 0 and 1). The value itself adapted partly within
  300 decisions (likes +0.5 .. +0.66, complaints -0.4 .. -1.5 in 3 of 4 seeds). Revocation was not exercised in the
  loop (the gated value had no authority to revoke; forced authority cannot be revoked) - it is covered by
  `test_authority_needs_a_value_better_than_every_control_and_is_revoked_when_it_turns_misleading` only.

### 3.5 Another objective in the same world (`objective="reach"`: verified views), 4 seeds

`summary_reach600.json` (last-200 verified views per decision): current 89; fixed proxy 152 (+62 [2.9, 122] - here the
proxy *is* aligned with the objective); learned_forced 190 (+101 [-33, 235], better than current in 4 of 4); learned
(gated) 80 (authority in 1 of 4 seeds). The value learned the goal-specific relevance (views +0.39 .. +0.66,
complaints negative; concordance 0.65), but the gate seldom promoted it because the fixed "more engagement" control is
as good as the learned value when engagement is the objective, and the rule requires beating every control.
**Trade-off to decide:** the controls make a promotion attributable to *learning* (the directive's requirement); they
also withhold authority from a learned value that is useful but no better than a naive proxy. Removing the fixed
proxy from the controls would promote sooner in such objectives; it was not changed here.


### 3.6 Live replay of the progress review (directive section 13)

`budget_review_replay.json`: under the consequence rule every live run 2-11 would have been stopped at review 3 (~36
decisions); under the novelty rule run 8 was extended through 22 of 23 reviews with 0 confirmed effects and 0 verifier
gain.

### 3.7 Browser feedback (§19)

Section 2.9: seven unfamiliar layouts, recall 1.0, at most one stray metric, all tracked through change, removal
detected; scheduled observation through the real runtime without decisions.

### 3.8 Conclusions

1. **Measuring consequences without learning their value does nothing** (`observe`), and **assigning them fixed
   values is unsafe** (`fixed` collapsed onto misleading engagement in 1 of 8 worlds; `frozen` hurt in 5 of 8).
2. **A goal-conditioned value learned from verified outcomes identifies which consequences matter** (clicks, not views
   or likes, in every seed; views under the reach goal) and, when it shapes the learning of decisions whose outcome is
   pending, **improves verified achievement in every one of 8 worlds** with a learner that learns from its goal term
   (median +3.2 adopters per decision, sign test p = 0.008).
3. **The evidence gate is valid, protective and slow**: it kept a value whose relationship had inverted from ever
   steering (3.4, where the forced value drove one world onto misleading channels), but it grants authority only
   after the verified outcomes it is judged against
   have matured (~decision 400 of 600 here) and so realises about half of the benefit; it never promoted an untrained
   value in the tests (`test_authority_needs_a_value_better_than_every_control...`: an uninformative value is never
   promoted; a never-trained value is exchangeable with the 8 never-trained controls it must beat in both signs, so its
   promotion probability is at most 1/17 - no gated never-trained arm was run in FeedbackLab) and correctly withheld
   authority where the value was not better than "more engagement" (3.3).
4. **With CAM's live update settings, none of this reaches behaviour at debug scale** (3.1) - but see the
   correction in 3.1: live selection (LCL) does not use the policy head this pathway trains, so the reward pathway
   (R_psi, goal term, consequence value as `credit_fn`) cannot reach live behaviour whatever its settings; the
   consequence value has to enter LCL's targets (section 6).
5. **The live objective cannot ground the value yet** (membership never varied): the infrastructure is what helps now
   (consequences of CAM's first outward actions will be measured correctly, re-measured, attributed and learned from).


## 4. Integration proposal (directive section 18; for the live session, at a run transition)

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
| learned value in the goal term of pending decisions | `feedback.use_value: true` | section 3 | off (live session, inconclusive gated interval); note: under `lcl` selection the goal term trains a head that does not select (3.1) |
| learned value in R_psi's pooled meta-gradient | `feedback.meta_provisional: true` | section 3 (`learned_meta`) | experimental |

## 5. Limitations and next steps

* **The live objective cannot ground a learned value yet.** The value learns what consequences are worth from
  verified outcomes that vary; `membership.confirmed` has not varied. Until it does, the value's authority for the live
  objective stays 0 (correctly), whatever is measured. What can change that is behaviour (outward actions whose
  consequences are measured), which is the multiscale / progress-review side, and transfer from objectives whose
  verified outcomes do vary (section 3.3).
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

## 6. The learned consequence value in LCL's targets (live session's request (b), 2026-12-03)

**Why here.** Live selection is LCL (`lcl` on `calibrated_residual`), not the policy head the reward pathway trains
(3.1). LCL treats every independently verified positive intermediate outcome alike: the goal-free head
`lcl_verified` is trained toward *any* new verified positive (label 1) and carries weight `w_ver` in the ordinary
utility, and the repertoire of intermediate outcomes is weighted uniformly. A verified change that does not serve the
objective (a ServiceLab component the feature does not need) - or harms it (a decoy) - is reinforced like one that
does; LCL's objective reward is clipped at 0, so it cannot see harm at all.

**What** (`feedback/lcl_relevance.py`, switches `lcl.relevance*`, all off by default; with relevance off LCL is
unchanged):

* Relevance model: `feedback.value.ConsequenceValue` (goal x metric-description network, ensemble, zero-initialised)
  trained from LCL's own trajectories as a **lagged return decomposition**: every decision's signed verified progress
  is explained by the verified positive intermediate outcomes of the H decisions before it, each at its lag; relevance
  rho(g, m) = clamp(sum_k gamma^k w(g, m, k), 0, 1). (A per-decision hindsight return was tried first: it credits an
  outcome with the base rate and its neighbours' effects - an irrelevant outcome got 0.24 - and was replaced.)
* Authority: the same prospective validity test (`feedback.authority`), units = decisions with verified positives,
  noted when their answers are in, resolved with their hindsight return over H decisions; baseline = LCL's implicit
  relevance (the count of verified positives, each worth 1); controls = 8 never-trained value networks and the fixed
  proxy, both signs. `lcl.relevance_fixed` fixes authority for matched evaluations (as `lcl.alpha_fixed`).
* Use in LCL: the soft label of `lcl_verified` = the largest gated weight `a rho + (1 - a)` among a decision's
  verified positives; the repertoire weights proportional to the gated weights. LCL's goal-conditioned values
  Q(a | u) are unchanged (how to achieve an outcome is learned whatever it is worth).
* Persistence: the relevance state rides in the agent checkpoint; a lifetime warm start carries all of it, a weights
  warm start only the network (knowledge, not authority).
* ServiceLab misleading-metric condition (`servicelab run --decoy`): per feature a decoy component outside the
  feature's closure (preferably without prerequisites) whose install passes its verified health check but breaks the
  feature's own acceptance test while installed (no tool removes it); evaluation-only measures `unneeded_installs`,
  `decoy_installed_at`.

**Unit evidence** (`tests/feedback/test_lcl_relevance.py`, 3 tests; existing LCL tests 16 pass): with eight outcome
kinds the model learns prerequisite / required outcomes 1.0, irrelevant ~0, harmful 0 (clamped); without authority
every weight is 1 (LCL unchanged); a weights-only restore carries the network but not authority. **The gate is slow
when outcomes are dense**: a decision's hindsight return also carries its neighbours' effects, so with an achievement
at most decisions and effects two decisions later, agreement over 1,500 decisions was 0.22 [0.02, 0.39] against the
best control's 0.12 and 3 of 10 control tests rejected (no promotion yet); with sparser, immediate effects it promoted
at decision 662. With few outcome kinds (three) a never-trained control can order them like the truth by chance and
the gate rightly cannot attribute agreement to learning. Consequence for ServiceLab (128 decisions per learning run):
the gated arm is not expected to promote within one run, so what learned relevance contributes is measured with
fixed authority, as LCL's own matched evaluations do.

**CPU checks** (debug model, `--cpu`): a learning arm with relevance in the decoy world runs end to end (relevance
state in every objective's record, checkpoints kept); a weights-only held-out arm from its checkpoint loads the
relevance network (`weights_only`), all model tensors exact, no weight changes during the held-out objective. (That
check compared the model's tensors, not the relevance network: see the held-out defect below.)

**Full-scale plan** (`scripts/rf_sl_chain.sh`, live Ornith, one GPU, corrected evaluation code): baseline = the LCL
re-validation session's corrected `learn_L` (world 0); learn_LRf (relevance fixed), eval_ELRf (held-out, weights
only), learn_Ld vs learn_LRfd (decoy condition), then learn_LRd (gated, decoy) and retention eval_RLd / eval_RLRfd
(decoy-learned weights on world 0's held-out features without decoys). Paired by objective position.

### 6.1 Results (GPU 3, 2026-12-03 17:05 to 2026-12-04 02:08 UTC)

Every arm: world 0, 8 objectives (4 features x 2 passes), 16 decisions each, started from m73.6 (learning) or a
learning arm's checkpoint after 8 objectives (held-out: weights only, learning off, LCL authorities fixed). Paired by
objective position: mean difference [95 % bootstrap interval], exact sign-flip p. Relevance AUC = P(rho(needed
component) > rho(other)) for the objective's feature (the decoy counts as not needed). Full tables, per-objective
values: `docs/evidence/RF/sl/{learn_w0,learn_decoy,heldout_w0}.{md,json}` (`scripts/rf_sl_summary.py`).

| arm | return | achieved | ordinary progress | decoy installed | relevance AUC | relevance authority |
|---|---|---|---|---|---|---|
| L: current LCL (re-validation's corrected run) | 0.346 | 5/8 | 0.256 | - | - | - |
| NL: no LCL learning (reference) | 0.260 | 2/8 | 0.246 | - | - | - |
| LRf: + relevance, authority fixed 1 | 0.362 | 3/8 | 0.299 | - | 0.54 | 1 (fixed) |
| Ld: current LCL, decoy condition | 0.344 | 4/8 | 0.297 | 2/8 | - | - |
| LRfd: LRf, decoy condition | 0.242 | 1/8 | 0.231 | 3/8 | 0.48 | 1 (fixed) |
| LRd: + relevance, authority earned (deployable), decoy | 0.242 | 1/8 | 0.262 | 4/8 | 0.53 | 0 throughout |
| E8: held-out from L (re-validation) | 0.434 | 7/8 | 0.380 | - | - | - |
| F: held-out, pre-learning m73.6 (re-validation) | 0.148 | 0/8 | 0.172 | - | - | - |
| ELRf: held-out from LRf | 0.434 | 6/8 | 0.337 | - | 0.55 | 1 (fixed) |
| RLd: held-out from Ld (retention, no decoys) | 0.437 | 6/8 | 0.360 | - | - | - |
| RLRfd: held-out from LRfd (retention, no decoys) | 0.128 | 1/8 | 0.137 | - | 0.36 | 1 (fixed) |

* **Learning, no decoys.** LRf - L: return +0.016 [-0.063, +0.102] p 0.73, achieved -0.25 p 0.63. Held-out ELRf - E8:
  return 0.000 [-0.151, +0.141] p 1.0, with more incompatible installs (+1.1, p 0.031) and inspects (+2.25, p 0.016).
  No benefit from learned relevance.
* **Relevance is not learned at this scale.** Over 128 learning decisions (83-86 resolved targets, 9 refits) the
  needed-vs-other AUC stays at chance (0.47-0.55), rho is mostly saturated at 0 or 1, and a component three of the four
  training features need gets 0 (database in LRf, LRfd, LRd). As the unit power analysis predicted, the gate saw 4-5
  prospective pairs per run.
* **Decoy condition.** LRfd - Ld: return -0.102 [-0.235, +0.040] p 0.22, decoy installed +0.125 p 1.0. LRd had
  authority 0 throughout (4 pairs, 0 of 18 control tests rejected), so its learning targets were exactly LCL's (every
  weight 1), yet LRd - Ld is the same -0.101 [-0.209, +0.010] p 0.15 (LRfd - LRd: 0.000, achieved identical): at n = 8
  the run-to-run variation of a learning run is as large as LRfd's difference. Relevance neither reduced nor
  measurably increased decoy installs (2/8, 3/8, 4/8).
* **Retention.** Current LCL's decoy-trained weights transfer like its clean ones (RLd - E8 +0.003 p 0.96). LRfd's do
  not: RLRfd - RLd -0.309 [-0.482, -0.134] p 0.023, RLRfd - F -0.019 p 0.88 - held-out performance at the
  pre-learning level. In RLRfd the relevance network ranked the held-out features' needed components below the others
  (AUC 0.36; on page caching's first pass cache, database, search index and TLS all ~0), and at fixed authority 1 that
  steers LCL's repertoire weights away from them.
* **Held-out defect (fixed).** `LCLController.after_learn` refitted the relevance network before checking whether
  learning is on, so in ELRf and RLRfd the network kept training on the held-out trajectories (rho changed between
  passes) - not weights-only for the relevance part; LCL's own weights were frozen as intended. Fixed: relevance is
  updated only while learning is on (`tests/feedback/test_lcl_relevance.py::test_relevance_is_not_refitted_while_
  learning_is_off`). ELRf's and RLRfd's numbers stand for "trained relevance + in-evaluation refits at authority 1";
  whether RLRfd's loss comes from the relevance at selection or from LRfd's LCL weights is not yet separated. Queued
  (`rf_sl_chain.sh` ELRfz, RLRfdz: frozen relevance; RLRfd0: relevance off at evaluation, LRfd's LCL weights alone;
  ~1 h each on one GPU).

**Conclusion.** At ServiceLab's scale learned relevance has nothing to offer LCL: it is not learned (AUC at chance)
and gives no gain at forced authority. The evidence gate behaved as designed - it never granted authority, so the
deployable configuration (LRd) is current LCL - and the one significant effect is the harm it prevents: relevance
trained in the misleading-metric world and given authority by setting left held-out achievement at the pre-learning
level (attribution pending the re-runs). Relevance stays off; nothing to integrate. A test that could show a benefit
needs far more decisions per objective family or sparser outcomes (unit analysis above) - a proposal, not planned.
