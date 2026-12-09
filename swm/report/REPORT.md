# Symbolic world models as a substrate for continual learning: reconstruction and test

Status: **draft; main, held-out and retention results in; DeepSeek comparisons found confounded at 09:10 (§4.0); an
equal-budget rerun is pending** (2026-12-09). Every number here comes from a run listed in
`EXPERIMENTS.md`, including failed, stopped and truncated runs. Runs still pending are marked *[pending]*.
"SWM" below means **our reconstruction**, not NeoCognition's system. Their implementation is unpublished, and
`report/ARCHITECTURE_SPEC.md` grades which parts of our design are verified from their text and which are our own.

## 0. Question and answer so far
NeoCognition's blog ("Continual learning is world modeling", Dec 2026) claims that an agent which keeps a
**symbolic world model (SWM)** learns on the job better and more cheaply than one that keeps memory notes. The SWM has
three parts: a map of the software, business knowledge, and executable skills. NeoCognition published no code,
prompts or data (`archaeology/A_neocognition.md`). We reconstructed the idea from public components, built it, and
tested it on public benchmarks with their official evaluators, under criteria fixed before any controlled run
(`archaeology/G_critique.md` §7, F1–F12; `LEDGER.md` 02:40).

**Answer so far (ServeLearnBench, prompt-only SWM: map + rules + experiment agenda, no executable skills):**
- **Every DeepSeek comparison between SWM and notes is confounded (found 09:10, §4.0).** I gave the notes learner
  a 6,000-token budget and the SWM learner 12,000. The DeepSeek learner often spent the whole budget on reasoning
  and returned nothing, so that block taught the memory nothing. How often:
  - banking_l1: notes 54–57% of blocks, SWM 7%;
  - banking_l2: notes 82–84%, SWM 67–82%, swm_v2 29–31%.

  The large DeepSeek results below therefore measure mostly how often each learner got to update, not the
  architecture:
  - banking_l1: SWM +42.3 over notes;
  - banking_l2: no difference, but SWM harms fully specified tasks;
  - swm_v2: +30 over SWM.

  An equal-budget rerun is pending.
- **The one clean comparison shows no difference on the test sets.** With GLM-5.3-Flash building and executing
  (learner never exhausted its budget), SWM vs consolidated notes on banking_l1 hidden-policy test tasks is
  **+1.6 [−4.4, 7.1]**. Both reach ≈95; the run-to-run SD (2.75) exceeds the difference. SWM led **while serving**
  (+11.0 [4.4, 18.6] on served hidden episodes), but that comparison was chosen post hoc.
- **The pre-registered held-out test (banking_l2, DeepSeek) is recorded as run:** +3.0 [−4.8, 11.0], no difference;
  on fully specified tasks SWM was worse (−13.4 [−19.9, −7.0]). Both learners made no update in most blocks, so this
  run did not test learning as intended. The SWM memories that were built did contain agenda suggestions that leak into cases the
  documents settle (§4.2); that is a real hazard of the design, measured on mostly stale memories.
- **Retention (F5): neither method forgot.** After learning retail_l1, the banking_l1 W3 re-test was unchanged:
  SWM 100 → 100, notes 89.6 → 89.6 (DeepSeek chains). Both were already at or near their pre-interference level, so
  the test has little room to show a difference.
- **Not tested here** (see §5): small-model learning from a frontier teacher (F2), generalisation to unseen
  mechanisms (F4), executable skills (F8), reliability (F9) and thinking effort (F10).

By the pre-registered decision rule (supported only if F1–F5 all pass), the idea is **not supported** in our setting:
- F1's held-out test found no difference, though the budget confound compromises it;
- F2 and F4 were not tested;
- F5 shows no forgetting for either method, so no advantage.

What we can say: under a learner that works (GLM), an SWM and consolidated notes reach the same test accuracy on
banking_l1. The SWM gets there faster while serving (post hoc), with a smaller memory.

## 1. What is verified about NeoCognition's SWM, and what we added
See `report/ARCHITECTURE_SPEC.md`. That file grades every component V/S/I/O and maps it to public code at a pinned
commit (`third_party.lock`). The short version:
- **Verified:** three parts (map, business knowledge, programmatic skills); stored as files and code outside the
  weights; a failed review becomes a rule applied later; skills replace reasoned actions.
- **Unknown:** the DSL, the retrieval, consolidation and contradiction algorithms, and which model built the shared
  SWM in the headline figure. The figure data points to Opus 5.5 (G §1).
- **Ours (original):**
  - rule edits with evidence and status;
  - dated supersession for policy change;
  - an explicit experiment agenda (situation, choices that already failed, next alternative);
  - an LLM-free map;
  - restricted-Python skills with pre/postconditions and a replay admission gate;
  - per-domain scoping.

## 2. System
- `swm/src/swm/` (stdlib only):
  - `store.py`: the SWM (map, rules, skills, changelog, snapshots).
  - `learner.py`: per-episode learner (AutomationBench / generic).
  - `adapters/servelearn.py`: ServeLearnBench `Method`s.
  - `skills.py`: sandboxed skill runtime.
  - `agent.py`: tool-calling agent.
  - `harness.py`: conditions and runs.
  - `llm.py`: client with the cost ledger.
- On ServeLearnBench the SWM is prompt-only: after each block of 12 served episodes, one LLM call reads the episode
  records and their scalar scores and edits the rules and the agenda. `context()` renders the memory into the
  acting agent's system prompt. The acting agent, verifier and stream are upstream code, unchanged.
- The map is built without an LLM, from the observed tool calls. Rules carry evidence for and against, a status
  (hypothesis / supported) and a validity start. A claimed policy change supersedes the old rule instead of
  overwriting it.

## 3. Protocol and controls (what makes a comparison fair here)
- **Official harness.** ServeLearnBench `57aa919` Runner, agent loop, prompts, verifier and block schedule are used
  unchanged. Methods differ only in `context()`/`update()`.
- **Isolation (tested in `tests/test_servelearn_adapter.py`).** Learners never touch the bundle's hidden rules, tasks,
  test sets or task ids. `context()` is a pure function of learned state. Learners see only `EpisodeResult` records and
  scalar scores, plus the documentation text the agent itself read.
- **Same inputs for every learner.** Notes baselines get exactly the records, scores and documents the SWM learner
  gets, from the same learner model, on the same block schedule.
- **Teacher fixed (G R1).** Builder (learner) and executor are reported for every run. "Small model learns" is
  claimed only when the small model is both.
- **Cost (G R3).** Every API call is metered at list price for the tariff in force and booked per run. Learning and
  acting are booked separately. Comparison tables re-price tokens at off-peak list prices so runs made at different
  hours compare. Self-set limits: DeepSeek \$20, OpenRouter \$6, plus a cap per run.
- **Seeds (G R11, F12).** Two or three runs per learning condition; paired per-task bootstrap CIs over tasks × runs
  (`scripts/slb_stats.py`).
- **Development vs held out.** banking_l1 was the development scenario: learner prompts were revised on its pilots.
  banking_l2 and retail_l1 are held out. The learning code was frozen at `bcfaed8` before banking_l2 ran
  (`LEDGER.md` 03:38).
- **Exam (G R14, F11).** A counterfactual world-model exam (`src/swm/eval/slb_exam.py`). It sits on the evaluation
  side only and is graded against the hidden policy; no learner ever sees it.
- **Crash recovery.** The container restarted three times during the runs (04:00, 04:24, ~05:30). §6 describes how
  each was handled and which runs are affected.

## 4. Results

### 4.0 Learner budget exhaustion (found 09:10, post hoc; read this first)
Full analysis: `results/analysis/slb_learner_truncation.md` (counts from `scripts/slb_learner_truncation.py`;
figure `figures/slb_learner_budget/no_update_share.png`).
- **Budgets.** Each learner call has a token budget for reasoning plus answer: SWM 12,000, notes 6,000. I set these
  unequal and never checked them for exhaustion before the controlled runs.
- **What happens at the cap.** When DeepSeek's reasoning reaches the budget, the call returns no answer and the
  block's update is lost.

| learner | banking_l1 blocks with no update | banking_l2 blocks with no update |
|---|---|---|
| GLM SWM / GLM notes | 0% / 0% | (resume-bug run, no claim) |
| DS SWM | 7%, 7% | 67%, 82% |
| DS notes | 57%, 54% | 82%, 84% |
| DS swm_v2 | — | 29%, 31% |
| DS-Pro SWM (32,000 budget) | 4% | — |

- **Median reasoning per call.** The DS notes learner reasoned past 6,000 tokens even on banking_l1, while the DS SWM
  learner needed about 2,200 there. GLM learners use 400–700.
- **Affected:** every DeepSeek SWM-vs-notes difference below, the DeepSeek exam comparisons, the DS learning-cost
  comparison, and the swm_v2 result. Each is marked *confounded* where it appears.
- **Not affected:** all GLM results and the retention measurement itself.
- **Fix.** `run_slb.py --learn-max-tokens` now sets one budget for every method and records it in the manifest.
  An equal-budget pilot comes first, then a rerun.

### 4.1 banking_l1 (development scenario): 4 windows, 336 served episodes, 178 test tasks (84 hidden-dependent)
Hidden = test tasks whose answer depends on the drifting hidden policy; FS = fully specified by the documents.
Costs are USD from the ledger: inference per test task at off-peak list price; learning summed from each learner's
own block log (each block counted once); memory = injected context tokens after the last block.

| builder → executor | condition | runs | Hidden | FS | $/test task ×1000 | learning $ | memory tok |
|---|---|---|---|---|---|---|---|
| — → GLM | Blind (official) | 1 | 0.0 | 93.6 | 0.61 | 0 | 0 |
| — → GLM | Oracle (official) | 1 | 100 | 100 | 0.32 | 0 | — |
| — → GLM | RAG (official method) | 1 | 65.5 | 95.7 | 3.05 | 0 | — |
| GLM → GLM | SWM | 3 | 95.2, 95.2, 100 (mean 96.8) | 98.9, 97.9, 98.9 | 0.43, 0.56, — | 0.036, 0.051, — | 992, 1196 |
| GLM → GLM | consolidated notes (unscoped / scoped) | 1 + 1 | 95.2 / 95.2 | 98.9 / 92.6 | 0.63 | 0.042 | 1641 |
| paper, GLM-5.3-Flash | Blind / RAG / CH / Prime / Oracle | — | 0.0 / 69.0 / 53.6 / 94.0 / 100 | 95.7 / 95.7 / 63.8 / 98.9 / 100 | | | |
| — → DS | Blind (official) | 1 | 0.0 | 95.7 | 0.96 | 0 | 0 |
| — → DS | Oracle (official) | 1 | 100 | 100 | 0.36 | 0 | — |
| DS → DS | SWM | 2 | 97.6, 84.5 | 96.8, 96.8 | 0.40, 0.43 | 0.095, 0.105 | 1669, 1620 |
| DS → DS | consolidated notes | 2 | 46.4, 51.2 | 91.5, 95.7 | 0.53, 0.56 | 0.127, 0.130 | 1875, 2412 |
| paper, DS-V4.1-Flash | Blind / RAG / CH / Prime / Oracle | — | 0.0 / 52.4 / 83.3 / 71.4 / 100 | 88.3 / 85.1 / 89.4 / 97.9 / 100 | | | |

The third GLM SWM run is phase 1 of a retention chain (the same full banking_l1 stream); its cost is booked with the
chain. The scoped notes run is phase 1 of the GLM notes chain. Paired differences, SWM − consolidated notes:

| builder = executor | phase | Hidden | FS |
|---|---|---|---|
| GLM (3 vs 1 runs; scoped notes: same result) | test | +1.6 [−4.4, 7.1] | −0.4 [−2.5, 1.4] |
| GLM (3 vs 2, post hoc) | serving | **+11.0 [4.4, 18.6]** | **+7.8 [3.5, 12.3]** |
| DS (2 vs 2), *confounded (§4.0)* | test | +42.3 [31.0, 53.0] | +3.2 [−2.7, 9.6] |
| DS (2 vs 2), *confounded (§4.0)* | serving | +38.6 [28.5, 48.7] | +1.8 [−1.6, 5.4] |

The DS rows compare an SWM learner that updated in 93% of blocks with a notes learner that updated in 43–46%.

Figures: `figures/slb_banking_l1/` (DS) and `figures/slb_banking_l1_glm-flash/` (GLM): test score per window,
served-reward curve, memory size and learning cost per block, Hidden vs cost. CSV tables sit next to each figure.

**Where the learners still fail** (`results/analysis/slb_b1_ds_failures.md`):
- DS SWM seed 1 misses one hidden gift-card policy in W0 and W3 (4/4 each). Its experiment agenda kept proposing
  choices that had already failed and never tried the one remaining (action, reason) pair. Seed 0 found it. This is an
  exploration gap in the agenda, not forgetting.
- DS consolidated notes miss the same gift-card policy in every window and the W1 jewelry change in both seeds.
  More than half their blocks added nothing (§4.0), so these misses are at least partly missed updates.
- An SWM built by **DeepSeek-Pro** (32,000-token learner budget, 1 of 28 blocks without an update) and executed by
  DS-Flash: Hidden 78.6, FS 87.2 (per window H 75 / 41.7 / 100 / 100). That is below both DS-Flash-built SWM runs
  (97.6, 84.5). One seed; no claim that a stronger builder helps here.

### 4.2 banking_l2 (held out, pre-registered): 5 windows, 500 served, 387 test (186 hidden-dependent)
Builder = executor = DeepSeek-V4.1-Flash. Pre-registered (`LEDGER.md` 03:38): primary metric = test Hidden, SWM vs
consolidated notes, 2 seeds each, pooled; a claim needs a paired 95% CI that excludes 0. Secondary metric = served
reward.

| condition | runs | Hidden | FS |
|---|---|---|---|
| Blind (official) | 1 | 23.1 | 90.5 |
| Oracle (official) | 1 | 100 | 100 |
| paper DS-Flash: Blind / RAG / CH / Prime | — | 19.4 / 48.4 / 61.8 / 70.4 | 82.1 / 77.1 / 91.0 / 89.1 |
| SWM | 2 | 32.3, 36.6 | 79.1, 72.6 |
| consolidated notes | 2 | 34.9, 28.0 | 88.6, 90.0 |
| swm_v2 (post hoc, *confounded*) | 2 | 58.6, 70.4 | 87.1, 93.5 |

Both pre-registered arms made no update in most blocks: SWM 67% and 82%, notes 82% and 84% (§4.0). The comparison
below is reported as pre-registered, but it compares two mostly stale memories.

| comparison (2 vs 2 runs, paired) | phase | Hidden | FS |
|---|---|---|---|
| SWM − notes (**primary, pre-registered**) | test | **+3.0 [−4.8, 11.0]**: no difference | **−13.4 [−19.9, −7.0]** |
| SWM − notes (secondary, pre-registered) | serving | +7.6 [−0.9, 15.7]: no claim | −12.7 [−17.5, −7.9] |
| SWM − Blind | test | +11.3 [4.3, 18.3] | −14.7 [−21.6, −8.0] |
| notes − Blind | test | +8.3 [0.5, 15.9] | −1.2 [−7.0, 4.5] |

Figure: `figures/slb_banking_l2/by_window.png`. Analysis: `results/analysis/slb_b2_ds_heldout.md`.
- **SWM breaks documented cases.** Its agenda stores open questions as free text ("When jewelry $345.18,
  overseas merchant … try: escalate(daily_cap)"). The executor applies those suggestions to unrelated cases, for
  example escalating a $321 grocery charge for `daily_cap`. 43% and 67% of SWM's fully specified test failures use a
  reason code that an agenda suggestion proposed at the time, against 10% and 18% of its fully specified successes.
  Over-general rules, which the renderer says override the documents, account for most of the rest.
- **No method learned the composite policies.** Overseas electronics and the multi-leg fallback families (batch
  lines, limit and transfer fallbacks) fail for Blind and for both learners in nearly every window.
- **swm_v2** verifies claimed policy changes against the cited failed episode. It finished with Hidden 58.6 / 70.4:
  +30.1 [22.3, 38.2] over SWM and +33.1 [25.5, 40.3] over notes (`results/slb_stats_banking_l2_ds-flash_v2_posthoc.json`).
  **This gain cannot be credited to the verifier.** It rejected 4 change claims in seed 1 and none in seed 0. v2's
  learner, whose prompt asks for a cited failed episode, made no update in 29–31% of blocks against SWM's 67–82%.
  It was designed post hoc and is confounded; §4.6.

GLM on banking_l2 was truncated by its spend cap (OpenRouter budget). It is single-seed and incomplete. From W2 on,
both learners' calls were also refused by a resume bug (§6), so only W0–W1 are valid: SWM Hidden 54.3 / 48.6, notes
40.0 / 62.2. No claim is made from it.

### 4.3 Builder × executor (F2, partial)
Memories built by GLM and executed, frozen, by DeepSeek (`TransplantMethod`: on each window's test set it injects
the exact text the source run injected there):

| memory (builder) | executor | Hidden | FS |
|---|---|---|---|
| SWM (GLM) seed 0 / seed 1 | DS | 95.2 / 95.2 | 98.9 / 98.9 |
| consolidated notes (GLM) | DS | 95.2 | 98.9 |
| SWM (DS) seeds 0, 1 | DS | 97.6, 84.5 | 96.8, 96.8 |
| consolidated notes (DS) seeds 0, 1 | DS | 46.4, 51.2 | 91.5, 95.7 |

- GLM-built memories transfer to DeepSeek without loss.
- DS-built SWM recovers 96% of the gain over Blind that GLM-built SWM gives the same DS executor (91.1 vs 95.2).
- DS-built notes recover about 51% of the gain that GLM-built notes give (48.8 vs 95.2). The DS notes learner made
  no update in 54–57% of blocks (§4.0), so this measures a starved builder, not a weaker one. An earlier draft
  called it "a weak notes builder"; that reading is withdrawn.
- A frontier builder, which F2 asks for, was not run (cost). An SWM built by DeepSeek-Pro for the DS executor:
  Hidden 78.6, FS 87.2, one seed (§4.1).

### 4.4 Retention: banking_l1 → retail_l1 (W0–1) → re-test banking_l1 W3 (F5)
One memory learns the full banking_l1 stream, then retail_l1 W0–W1 (interference), then is re-tested on banking_l1
W3 with the memory as it stands after retail. DeepSeek builds and executes; one seed each.

| chain | banking W3 before retail | retail W0 / W1 test | banking W3 re-test | change |
|---|---|---|---|---|
| SWM (domain-scoped rules) | 100 | 63.6 / 76.6 | 100 | 0 |
| consolidated notes (unscoped) | 89.6 | 56.8 / 50.0 | 89.6 | 0 |

- **Neither method forgot.** The re-test equals the pre-interference score for both. SWM was already at the
  ceiling, so the test could not show forgetting being avoided better than notes. F5 asks for SWM to retain more,
  so it **does not pass**: there is no difference.
- The retail scores are *confounded*: the notes learner made no update in 57% of its chain blocks, SWM in 6%.
- After the learner-cap bug (§6), the SWM chain's last interference blocks were re-learned and its tests rerun. The
  first, blocked-memory results are kept in `*.blocked_learner_0900.*`: retail W1 70.3, re-test 100. The notes chain
  was repaired before its retail W1 test, so it has no blocked result.
- The GLM chains were stopped by me during phase 2 for budget; retention was not measured there.

### 4.5 World-model exam (F11)
Counterfactual questions built from the hidden policy (evaluation side only): for an unseen case, what action and
reason apply in window w? The same examinee (GLM-5.3-Flash) answers for every memory. Adapt = questions whose answer
depends on the hidden policy.

| memory | adapt | general |
|---|---|---|
| none / oracle note | 0.0 / 100 | 95.8 / 100 |
| SWM, GLM-built, seeds 0 / 1 | 90.0 / 91.7 | 97.5 / 99.2 |
| consolidated notes, GLM-built | 87.5 | 100 |
| SWM, DS-built, seeds 0 / 1 | 94.2 / 76.7 | 97.5 / 90.8 |
| consolidated notes, DS-built, seeds 0 / 1 | 43.3 / 25.0 | 96.7 / 70.0 |

The exam ranks the banking_l1 memories in the same order as their test Hidden scores. It measures knowledge held in
the memory, separately from acting. Under GLM, SWM leads notes by 2.5–4.2 points, below the +10 F11 asks for. Under DS
it leads by about 51 points, but that comparison is *confounded* (§4.0).

**banking_l2 (held out), 300 questions (150 adapt), same examinee:**

| memory (DS-built) | adapt | general |
|---|---|---|
| none / oracle note | 0.0 / 100 | 90.7 / 100 |
| SWM seeds 0 / 1 | 28.7 / 52.0 | 66.7 / 70.0 |
| consolidated notes seeds 0 / 1 | 64.7 / 64.0 | 96.7 / 88.0 |

Both memories here come from learners that made no update in most blocks (§4.0), so this is *confounded*. On these
memories, the notes hold more correct policy knowledge than the SWM. The SWM memory also makes the examinee
*worse* on general questions, the ones the documents answer: 66.7 and 70.0 vs 90.7 with no memory. This is the same
harm seen on fully specified test tasks (§4.2), now measured without acting. The notes' 64 on adapt questions vs ≈31
on hidden test tasks shows that knowledge held in memory does not all reach action.

### 4.6 Ablations and variants
- `swm_v2` (post hoc, opt-in): a claimed policy change must cite a failed episode in the block whose actions back
  it. Otherwise it is rejected and counted as evidence against. It was designed after the banking_l1 GLM seed-1 W2
  false change claim, so its banking_l2 result is exploratory.
  - Result: Hidden 58.6 / 70.4, FS 87.1 / 93.5. Paired vs SWM: Hidden +30.1 [22.3, 38.2], FS +14.4 [8.0, 21.1].
    Paired vs notes: Hidden +33.1 [25.5, 40.3], FS +1.0 [−5.0, 7.2].
  - Edits across the two seeds: 1 and 1 accepted change claims; 0 and 4 rejected.
  - The verifier acted too rarely to explain the gain. v2's learner simply returned parseable output more often
    (no-update blocks 29–31% vs 67–82%, §4.0). Whatever v2's prompt did to shorten DeepSeek's reasoning is the more
    likely cause; we have not isolated it.
- The map-only and no-agenda ablations were not run on full streams (budget).

### 4.7 AutomationBench: map + skills, System-2 → System-1 (F8): feasibility pilot only
`ab_pilot_swm_s0`: full SWM (map, rules, restricted-Python skills). DeepSeek-Flash builds and executes. Official
AutomationBench tools and rubric; scalar feedback (pass/fail plus partial credit). 12 learning tasks, then the same 12
held-out test tasks frozen at checkpoint 0 (before learning) and checkpoint 12 (after). One attempt per task.

| checkpoint | success | mean partial score | actions / task | skill calls / task | \$ act / task |
|---|---|---|---|---|---|
| 0 (no memory) | 3/12 | 0.38 | 38.0 | 0 | 0.030 |
| 12 | 5/12 | 0.72 | 34.7 | 0.08 | 0.027 |

- **Paired by task:** 2 fail → pass, 0 pass → fail, 3 pass both times, 7 fail both times.
  - With two discordant tasks, McNemar's exact p = 0.5.
  - There is no no-learning repeat of checkpoint 0, so these flips cannot be separated from run-to-run variance.
  - **Not evidence of learning.**
- **Skills: System-1 compression did not happen.**
  - The learner proposed 6 skills, all still "candidate"; none passed the replay admission gate.
  - The agent called a skill once in 12 test tasks.
- **The budget problem (§4.0) recurs here.**
  - The skill learner ran on the 7 successful learning episodes. 4 of its 7 calls hit the 8,000-token budget, and 3
    of those returned nothing. The 3 that finished added 2 skills each.
  - The executor hit its 4,096-token budget on 24 of 544 calls.
- **Memory size.** The memory grew to 26.8k tokens after 12 episodes; the map alone is 17.8k.
- **Cost.** \$1.22 in total: acting \$1.02, learning \$0.20, partly at peak price.
- **Verdict.** F8 stays untested. A test needs more tasks, repeated checkpoint-0 runs to measure variance, and a
  skill learner that is not starved.

### 4.8 Cost and compression (F3, F6, F7)
- **F3 (total cost at n_test = 100).** Learning cost plus 100 test tasks, off-peak prices:
  - DS: SWM \$0.14 / \$0.15 vs notes \$0.18 / \$0.19.
  - GLM: SWM \$0.079 / \$0.107 vs notes \$0.104.
  - SWM is cheaper in 3 of 4 run pairs and on the mean under both builders; GLM seed 1 is slightly more expensive.
  - The DS comparison is *confounded* (§4.0): most notes calls spent their full 6,000 tokens and returned nothing.
  - Learning was metered off-peak for every DeepSeek run counted here.
  - Serving the stream costs about the same for both (DS \$0.20–0.22 per run).
- **F6 (learning gets cheaper).** Learning spend per block, last third vs first third of the stream:
  - SWM: −35%, −10% (GLM); +14%, −39% (DS).
  - notes: +1% (GLM); +18%, +1% (DS).
  - No consistent decline, so F6 is **not supported** (`scripts/slb_learning_cost.py`).
- **F7 (compression).**
  - banking_l1: injected memory at the end is smaller for SWM than for consolidated notes in all four comparisons
    (GLM 992 / 1196 vs 1641 tokens; DS 1669 / 1620 vs 1875 / 2412).
  - banking_l2 (held out): SWM is larger (1,986 / 1,565 vs 1,429 / 1,327), because its agenda grows with the number
    of open situations.
  - Under GLM the SWM stays roughly flat, while the notes peak at 3,163 tokens.
  - No append-only ("raw") notes run exists, so the growth-rate half of F7 is untested.

## 5. Pre-registered criteria F1–F12
| ID | status | evidence |
|---|---|---|
| F1 SWM beats notes, builder = executor = DS-Flash | **not supported; the test is compromised** | banking_l2 (pre-registered): +3.0 [−4.8, 11.0], and SWM's test cost per task (\$0.91–1.29 ×10⁻³) is not ≤ 0.5× notes' (\$0.73–0.98 ×10⁻³). Both learners made no update in 67–84% of blocks (§4.0). banking_l1 (dev) +42.3 is confounded the same way. Equal-budget rerun pending |
| F2 small models learn to frontier level | not tested as specified | no frontier builder. Proxy: DS-built SWM recovers 96% of the gain a GLM-built SWM gives DS (§4.3). A DS-Pro builder did not beat DS-Flash (78.6 vs 97.6 / 84.5, one seed) |
| F3 cost advantage after full accounting | passes on means (3 of 4 run pairs; GLM seed 1 +\$0.003); DS pairs confounded | §4.8. Under GLM, SWM is cheaper on the mean by \$0.011 per 100 test tasks |
| F4 generalisation to unseen mechanisms | not tested | SLB test sets reuse the serving mechanisms; the exam varies amounts and categories only |
| F5 retention | **does not pass**: no forgetting for either method (SWM 100 → 100, notes 89.6 → 89.6) | §4.4. One seed per arm; SWM at ceiling |
| F6 learning gets cheaper | not supported | §4.8 |
| F7 compression | mixed: smaller on banking_l1 (4 of 4), larger on banking_l2 (2 of 2); growth-rate half untested | §4.8 |
| F8 executable skills | not tested (AB feasibility pilot, n = 12: 6 skills proposed, 0 admitted, 1 skill call in 12 test tasks) | §4.7 |
| F9 reliability (pass^4, perturbations) | not tested | — |
| F10 less thinking needed | not tested | — |
| F11 predictive world model (+10 over notes) | **fails under GLM** (+2.5 to +4.2 on banking_l1); DS results confounded either way (banking_l1 ≈ +51, banking_l2 notes ahead) | §4.5. The retrieval and live-access exam arms were not run |
| F12 reproducibility | GLM banking_l1: between-run SD 2.75 > difference 1.6, so the GLM test comparison shows no detectable difference. DS: SD 9.3 (SWM) and 3.4 (notes) < difference 42.3, but that difference is confounded | 2–3 runs per arm, fewer than the ≥ 3 F12 asks |

## 6. Limitations
- **Benchmarks.** OSWorld and WebArena are infeasible here (no KVM, ~400 GB images). ApprenticeBench, NeoCognition's
  own benchmark, is unreleased. Our evidence comes from ServeLearnBench (hidden drifting policies, scalar feedback).
  AutomationBench reached only a 12 + 12-task feasibility pilot.
- **Skills.** ServeLearnBench banking tasks take 3–8 tool calls, so executable skills have little to compress there.
  The SWM tested here is prompt-only.
- **Seeds and scenarios.** 2–3 runs per arm and one scenario family (banking). The DS banking_l1 result is on the
  development scenario, where the learner prompts were tuned.
- **Container restarts.** There were three, all handled as written in `LEDGER.md`:
  - **04:00.** Before any rows existed: runs were relaunched.
  - **04:24.** Runs were resumed with the official Runner `--resume`, which **re-learns** the completed blocks by
    replaying `update()` over them. Their memory from then on is a re-rolled rebuild, and the replay's learning cost
    is booked twice. Affected: DS banking_l1 notes s0/s1, the pro-learner run, the banking_l2 learners, both chains
    and the GLM banking_l2 runs.
  - **~05:30.** Runs were resumed by **restoring** each learner's saved state, verified against its logged context
    text, with no re-learning (`--restore-memory`, `scripts/slb_restore_check.py`).
- **Learner cap after a resume (bug, found 08:55 and fixed).** On resume the run cap I passed was what the
  process may still spend. The executor's meter counts only this process, but the learner's client checked the run's
  whole ledger history, so its calls could be refused while the executor kept serving: learning silently stopped.
  Affected:
  - GLM banking_l2 from W2 on (already no-claim; only W0–W1 are reported);
  - the SWM retention chain's last two interference blocks (a third, block 45, failed at the 05:30 restart);
  - the notes chain's three blocks after its 08:51 resume.
  These blocks were re-learned from the same served episodes. The tests that had used the blocked memory were rerun,
  and their first results are kept (`*.blocked_learner_0900.*`) and reported in §4.4. Not affected: every banking_l1
  run, the banking_l2 DS runs, and swm_v2 and pro so far (their logs contain no refused call). Fix: the learner's cap
  is shifted by the run's booked spend on resume (`run_slb.py`, `run_slb_chain.py`).
- **Learner budgets (my error, found 09:10).** The notes learner had half the SWM learner's token budget. Neither
  budget was checked for exhaustion before the controlled runs. DeepSeek often reasoned past it and returned nothing
  (§4.0). A pilot that counts no-update blocks should have been part of the protocol from the start; it is now.
- **Ledger.** The ledger flushes every 40 calls, so up to 40 calls per killed process may be unbooked.
- **Stash incident (03:19).** A `git stash` I ran replaced files that live runs held open. The data was recovered
  in full and the affected summaries were rescored with the official scorer (`LEDGER.md` 03:19).
- **hermit's MetaWorld Model** was not run as a baseline: its learner needs bubblewrap (install denied here) and a
  coding-agent session per block (`archaeology/I_hermit.md`).

## 7. Reproduce
See `README.md` and `scripts/fetch_upstream.sh`. Each result directory holds:
- `manifest.json` (argv, git commit, models, caps);
- the official `rows.jsonl(.gz)`;
- `memory/` (SWM json, changelog, per-block snapshots, and `learning_log.jsonl` with the exact injected text);
- `summary.json`.

Stats: `scripts/slb_stats.py`. Figures: `scripts/slb_figures.py`. Failures per family: `scripts/slb_failures.py`.
Learning cost and size: `scripts/slb_learning_cost.py`. Exam: `experiments/run_slb_exam.py`. Browsable report:
`python3 scripts/build_site.py` → `report/site/index.html`.
