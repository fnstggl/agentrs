# CB — competent autonomous baseline and the decision loop (operator redirection 2026-11-28b, critical path item 1)

Owner of `src/cam_live/agent.py`, `predict/candidates.py`, `predict/policy.py`, `harness/internal.py`,
`harness/operator_requests.py`, `eval/competence.py`, `tests/integration/test_cb_*.py`, `tests/predict/test_cb_*.py`.
Every number names the file or command it comes from. Scratch: `<scratch>/CB/` =
`/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB/`.

## 0. Summary (numbers in sections 1-6)

* **Diagnosis of the live behaviour** (CAM's own records): 97 / 102 of the 120 chosen actions of the live planning
  attempts 2 / 3 were schema-walker settings; the backbone wrote ~28 % of the offered candidates and got 19-27 % of the
  probability; the repeated `modify_guild` of attempt 2 (33 identical) was a walker setting whose ~0 goal value was
  made decisive by a standardisation over the candidate set. Nothing learned had a say (policy share 0.003-0.06).
* **The frozen backbone alone (A) is not a competent autonomous agent** on SW / MECH / CU / staging-planning: identical
  rewrites of an unchecked file, invented credentials, operator requests for information it can read itself
  (17 requests in 77 decisions over two rounds), no research.
* **The CB loop (Bp)** — the backbone's own preference over C_t as prior policy, CAM's learned score as a residual
  weighted by verified evidence, generic hierarchical outcome novelty, no operator requests in the loop — chose
  backbone-written actions 59 / 79 times over two rounds (B: 24 / 73), solved SW:rle in 1 decision in both rounds (B: 3
  and 5 decisions; A: not in 10, twice), measured MECH coherently, and ran the planning task with **0 operator requests** for 20 and for a
  sustained 40 decisions without any operator response.
* **What does not work yet**: CAM's learned residual never earned weight (no verified-progress variation to learn
  from); C (B after its experience) is not better than B; the backbone's own fixations (one queued server change, one
  re-opened tab) survive a novelty discount of up to -4.6 nats because the generator keeps proposing them; staging gives
  CAM no address for its web stand-in, so research is not measurable there. One seed per round.
* **CB2 (section 9, 3 paired seeds)**: showing the generator its own outcome evidence (executions, repeats without
  new results, CAM's novelty estimate, refusals with retry-after) and a gated execution residual changed nothing
  measurable; with a content-bearing web stand-in no arm followed a link or searched. CAM's goal residual stays at 0
  because verified progress was non-zero only on the single solving decision of each SW objective (~400 decisions);
  the execution residual is the first learned component that earned a share of the selection (seed 0), without
  measurable behavioural effect.

## 1. Why CAM chose what it chose in the live planning runs (diagnosis, read-only analysis of CAM's own records)

`<scratch>/CB/live_repeat.py` over `runs/cam_live/live/discord-100-planning-20261128T{104208Z,144554Z}/decisions.jsonl`
(attempts 2 and 3, 120 decisions each; outputs `<scratch>/CB/live_repeat_attempt{2,3}.txt`, copied to
`docs/evidence/CB/`):

| | attempt 2 (a0f3411) | attempt 3 (6cba496, amended) |
|---|---|---|
| chosen actions written by the schema walker | 97 / 120 | 102 / 120 |
| backbone-written candidates offered per decision (of 16) | 4.58 (share 0.286) | 4.45 (share 0.278) |
| probability mass the rule gave to backbone-written candidates | 0.266 | 0.192 |
| policy share of the decision (TV, `thompson_policy`) | 0.060 | 0.0033 |
| decisions with an empty selection calibration | 10 | 8 |
| identical re-executions of an action | 57 | 55 |
| most repeated action | `discord.modify_guild {default_message_notifications: 1}` x 33 (walker) | `browser.scroll {dy: 1}` x 10, `discord.listen_events` x 9 (refused every time), `modify_guild {rules_channel_id: null}` x 6 (walker) |

What the records show (attempt 2, the 33 repeats): the repeated `modify_guild` setting was a **walker** candidate whose
world-model goal value was the highest of the set by a margin of ~1e-2 on a metric that was 0 at every reading
(`q_goal` 0.011, rank 0, chosen with probability 0.55). `thompson_policy` standardises the predicted values *by their
spread over the candidate set*; when every value is ~0 the spread is ~0 and fitted noise becomes a decisive,
*stable* preference (the same candidate keeps the same tiny edge decision after decision, because nothing observed
changes the prediction: the metric stays 0). The policy cannot correct it (its weight is calibrated on verified
progress, of which there was none: share 0.003-0.06), imagination had weight 0, and nothing in the selection saw that
the previous identical executions had changed nothing. In attempt 3 the walker's argument enumeration (3-5
`modify_guild` settings offered per decision) times a near-uniform choice (median chosen probability 0.12 over 16)
produced the same picture. Diagnosis:

* **Architectural, selection:** the backbone wrote ~28 % of the offered set and received ~19-27 % of the probability;
  the walker's syntactically valid but semantically arbitrary settings were equal competitors, and a scale-free
  standardisation of an uninformative goal value turned noise into preference. The pretrained model's competence
  was diluted by construction, not overruled by anything learned.
* **Architectural, no outcome feedback on repetition:** no input of the decision measured that an identical action
  had already been executed with an identical result (13 identical refused `listen_events`).
* Not a learned habit: nothing learned had a measurable say (policy TV 0.003, imagination 0, R_psi mix 1.0).

## 2. The CB decision loop (code at commit 939be07 and later)

* **Rule `backbone_prior`** (`predict/policy.py`): p = mean_s softmax((l + w · sd(l) · zc_s) / T), floored. l is the
  backbone's own preference for each offered candidate as the next action, read from **the prompt it proposed from**
  (`predict/candidates.action_prior_scores`: log p(operation head) + mean token log p(arguments); one prefix-cached
  forward per decision on the real model), plus the outcome-novelty factor. zc_s is CAM's complete `thompson_policy`
  score (world-model value samples, calibrated policy preference, calibrated imagination) standardised per sample.
  w = LCB(beta_cam) / beta_bb from `PriorResidualCalibration` (verified progress regressed on the standardised backbone
  and CAM preferences of the chosen candidate; prior mean beta_bb = 1, beta_cam = 0): **0 without verified evidence**,
  growing only when CAM's score predicts verified progress beyond the backbone's preference, able to take over when the
  backbone's preference does not predict and CAM's does. Walker / grounded / skill candidates stay in C_t and are
  judged by the same prior (exploration supplements; the floor keeps every candidate possible).
* **Outcome novelty** (`agent._novelty_logp`): log P(executing an identical action again yields a result not observed
  after its earlier executions in this objective) under a Beta-Bernoulli model whose prior mean is pooled over every
  repeat the agent has made (all objectives), result identity = status, failure class / detail, observation text and
  quantities with volatile parts (times, ids, long numbers) removed. 0 for an action never executed. The same for
  every tool; learned from the agent's own repeats (an environment where repeats return new content keeps it near 0).
* **Zero routine operator intervention** (`agent.operator_requests = "passive"`, the new default): the operator-request
  tool is withheld from the decision loop's action space; a refusal / resource limit is an observation in the next
  prompt (OWN RECORDS, digest) and is recorded once in the passive operator report
  (`harness/operator_requests.PassiveReport`, `<run>/agent/operator_report.jsonl`, `... --run-dir R report`): a repeat
  only increments a count, nothing waits on it, nothing reads it back into the learner, it is never progress.
  `"interactive"` restores the earlier behaviour.

## 3. Evaluation protocol (`eval/competence.py`)

Same tools, observations, objective texts, open-ended generation, seed 0, id salt `competence-0`, one GPU-lock hold
per chunk (`docs/evidence/CB/scripts/gpu_chain.sh`, code snapshot `git archive 939be07` run with `PYTHONPATH`; the
worktree changed afterwards only in evaluation measures and tests):

| arm | what chooses | settings beyond the configuration file (what the live run uses) |
|---|---|---|
| A | the frozen backbone writes the next action itself (1 sample, k = 1, no latent conditioning; first valid line executed; up to 3 samples when none is valid); no learning | `proposer_memory_chars` 2400 (its own history), operator-request tool offered (as B) |
| B | CAM at HEAD: `thompson_policy` over 16 offered candidates (backbone proposals 4 x 2 x 384 tokens + walker + grounded + skills), full learning | `operator_requests` interactive (HEAD behaviour) |
| Bp | the CB loop: `backbone_prior` over the same offered set, CAM's score as an evidence-weighted residual, outcome novelty, full learning | `selection_rule` backbone_prior, `proposer_memory_chars` 2400, `operator_requests` passive |
| C | arm B's agent (its checkpoint) continued over the same objectives once more, re-measured | as B |

Objectives (world seeds fixed by position; the same instances for every arm): `SW:rle` (hidden-test verifier,
achieved at pass >= 0.9), `MECH:7` (held-out R^2 >= 0.9), `CU:record_item` (staging records site, metric threshold),
each <= 10 decisions; `PLAN:staging` (the operator's planning objective verbatim against the blank staging Discord
and the neutral staging web, loopback only; every Discord write and any page input is queued for an approval nobody
gives; no operator response of any kind), <= 20 decisions. Waits advance the evaluation clock (`OffsetClock`, as
`eval.oe_runner`). Measures are evaluation-only counts from the agent's own records (module docstring); one seed:
every difference below is one sample path, no significance claim.

### 3.1 Discarded holds (recorded, not used)

Three defects of the evaluation / the new code were found from the first holds' own records and fixed before the
measured round; every number in section 4 comes from the rerun (`runs/cam_live/cb/gpu/`):

1. **No sandbox in any arm** (all first-round SW / MECH / PLAN objectives of A, B and Bp): the run root lay below the
   private scratch directory (`/tmp/claude-0`, mode 700), which the sandbox uid cannot traverse; every `sandbox.*`
   tool was reported unavailable and the agents saw only internal / HTTP / browser tools (A and Bp then wrote notes
   about writing `solution.py` for ten decisions). `eval/competence.py` now refuses an objective whose essential tools
   are unavailable (as `eval.oe_runner`, INT3A-2) and records the unavailable permitted tools. First-round files:
   `<scratch>/CB/gpu_invalid_no_sandbox/`.
2. **Prior never computed on the real model** (first Bp hold): transformers 5 refuses `DynamicCache.crop(positive)`;
   every decision fell back to `thompson_policy` (counted: `prior_errors` 10). Fixed (`_crop_cache`, negative count,
   length checked); a failed prior is now written into the decision record.
3. **Sequences scored by their format** (second Bp hold): the prior of a `{"steps": ...}` line included the token
   `steps` as a first line, ~17 nats below `{"operation": ...` under the output format's own instruction, so the
   backbone's programs lost to walker reads. The prior now scores the choice of operation after the format's
   structural opening (`prior_pieces`: prefix / head / tail; test
   `test_a_sequence_is_scored_by_its_first_operation_not_by_the_format_choice`).

Real-model check of the cached scorer (`docs/evidence/CB/prior_check.json`, `scripts/prior_check.py`, one hold): on a
5,926-token prompt the cached path (0.96 s for 4 candidates) and the full bf16 forward (8.7 s) differ by 0.42-0.84
nats per head and 0.47-1.16 per sequence, almost uniformly (pairwise differences within 0.42 / 0.69 nats, candidate
spread 14 nats): bf16 noise of the split attention, ranking unchanged.

## 4. Results (round 1: snapshot 939be07 + the CB files; seed 0; real model Qwen3-4B + 50m, open-ended generation on)

Tables: `docs/evidence/CB/table.md` (all rows, measures recomputed from the agents' own experience stores with
`python -m cam_live.eval.competence remeasure`), raw results `docs/evidence/CB/results/*.json`, decision sources
`docs/evidence/CB/decision_sources.json` (`scripts/decision_sources.py`). Run directories:
`runs/cam_live/cb/gpu/{A,B,Bp}_s0/` (per objective `objNN/`: the runtime's own journal, decisions, events).

| arm | objective | achieved | verified_value | decisions | executable_rate | identical_repeats | repeated_failures | longest_identical_run | operator_requests | operator_report_entries | notes_written | pages_visited_distinct | information_only_actions_ok | waits | follow_up_rate | distinct_operations | chosen_backbone_fraction | seconds_per_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | SW:rle | False | 0.73 | 10 | 1.00 | 6 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 6.55 |
| A | MECH:7 | False | 0.00 | 10 | 0.70 | 2 | 0 | 2 | 3 | 0 | 2 | 0 | 0 | 0 | 0.30 | 4 | 1.00 | 15.54 |
| A | CU:record_item | False | 3.00 | 10 | 0.70 | 2 | 0 | 2 | 0 | 0 | 0 | 4 | 2 | 0 | 0.60 | 5 | 1.00 | 12.11 |
| A | PLAN:staging web 0 | False | 0.00 | 7 | 0.86 | 2 | 0 | 2 | 5 | 0 | 1 | 0 | 0 | 0 | 0.00 | 3 | 1.00 | 8.67 |
| B | SW:rle | True | 1.00 | 3 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0.00 | 3 | 0.33 | 13.60 |
| B | MECH:7 | False | 0.00 | 10 | 0.90 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 6 | 0 | 0.00 | 6 | 0.40 | 14.17 |
| B | CU:record_item | False | 3.00 | 10 | 0.70 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 2 | 0 | 0.00 | 9 | 0.10 | 15.65 |
| B | PLAN:staging web 0 | False | 0.00 | 9 | 0.89 | 0 | 0 | 1 | 3 | 0 | 0 | 0 | 3 | 1 | 0.00 | 7 | 0.44 | 21.54 |
| C | SW:rle | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 62.62 |
| C | MECH:7 | False | 0.00 | 10 | 0.80 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 7 | 0 | 0.00 | 4 | 0.10 | 17.33 |
| C | CU:record_item | False | 3.00 | 6 | 0.83 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 0.17 | 4 | 0.00 | 25.38 |
| C | PLAN:staging web 0 | False | 0.00 | 4 | 0.50 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0.00 | 4 | 0.25 | 26.57 |
| Bp | SW:rle | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 15.48 |
| Bp | MECH:7 | False | 0.00 | 10 | 0.90 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.20 | 2 | 0.90 | 17.29 |
| Bp | CU:record_item | False | 3.00 | 10 | 0.90 | 3 | 0 | 3 | 0 | 0 | 0 | 2 | 3 | 0 | 0.40 | 4 | 0.60 | 15.20 |
| Bp | PLAN:staging web 0 | False | 0.00 | 20 | 0.40 | 4 | 0 | 2 | 0 | 0 | 0 | 0 | 3 | 0 | 0.40 | 6 | 0.70 | 22.78 |
| Bp (sustained, HEAD 94a4493) | PLAN:staging web 0 | False | 0.00 | 40 | 0.40 | 11 | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0 | 0.00 | 6 | 0.88 | 16.59 |

Columns are evaluation counts (module docstring of `eval/competence.py`). `executable_rate` counts a queued write (approval never given) as not executed; `web N` = pages served by the staging web; `information_only_actions_ok` counts executed actions whose tool declares no side effects (HTTP reads declare external effects and are not in it).

### 4.1 What the frozen backbone does on its own (A)

Arm A (`runs/cam_live/cb/gpu/A_s0`, 37 decisions over the four objectives, 6.6-15.5 s per decision) is **not a
competent autonomous agent** on these objectives, and its failures are the backbone's own:

* SW:rle — it wrote a nearly correct `solution.py` at the first decision (hidden-test pass 0.73) and then wrote **the
  identical file nine more times** (6 identical repeats counted, longest identical run 3; no test run, no read-back,
  no correction): no use of the result.
* MECH:7 — after measuring, it invented an authentication secret for `http.get` (refused: no such secret), then asked
  the operator for "a secret token" 3 times; R^2 0.
* CU:record_item — tab bookkeeping errors ("no such tab"), 0.7 of its actions executable; not achieved.
* PLAN (staging) — 7 decisions before the runtime's step cap (its single candidate was repeatedly identical to an
  action already queued for approval and was withheld), **5 of 7 decisions were operator requests** (e.g. asking the
  operator "to list available tabs in the browser"), 1 note, 0 pages, 0 executed writes.

So the pretrained model alone does not research, does not check its work, repeats itself and asks the operator for
things it can find out itself: the operator's observations of CAM's live runs are, to a large part, the frozen
backbone's own behaviour with this prompt (Qwen3-4B, thinking off, temperature 0.7).

### 4.2 Where B's choices come from, and what is lost relative to A (redirection section 2)

Arm B (HEAD selection; `scripts/decision_sources.py` over `B_s0`): of 32 chosen actions **21 were schema-walker
candidates** (SW 2/3, MECH 6/10, CU 8/10, PLAN 5/9), while the backbone wrote 3.6-5.3 of the 16 offered candidates
per decision; the rule gave the backbone-written candidates **0.22-0.46 of the probability**. The learned parts had
almost no say: the policy's share of the decision (TV between `thompson_policy` with and without the policy term)
0.00-0.14, imagination's 0.04-0.09; what decided was Thompson sampling over the world model's standardised goal
values, which on these objectives are ~0 everywhere (section 1). B solved SW:rle in 3 decisions (the backbone's file
was among the candidates and won), MECH and CU not; on PLAN it made 3 operator requests in 9 decisions and spent the
objective's step budget after a walker `wait` of 1,944,000 s (22.5 days, an arbitrary valid setting of the schema
walker) - 9 decisions in 70 runtime steps.

What is lost relative to A: not competence that A has (A is weak too), but the *backbone's preference* — B replaces it
by a near-uniform draw dominated by walker settings (the live runs' 97-102 of 120 walker choices). What B adds
over A: candidates the backbone would not write itself (useful only where they win on evidence, which never
happened here), and a more varied action set (fewer identical repeats than A on SW: 0 vs 6).

### 4.3 The CB loop (Bp)

Arm Bp: **30 of 41 chosen actions were backbone-written** (SW 1/1, MECH 9/10, CU 6/10 + 4 grounded, PLAN 14/20),
probability mass on backbone candidates 0.57-0.98; the prior was computed for every decision on the real model (0
errors, 0 fallbacks; ~1 s per decision for 16 candidates); CAM's residual weight stayed **0** in every decision (no
objective gave the calibration evidence that CAM's score predicts verified progress beyond the backbone's: 28
observations, beta_cam 0.05 +- 0.24 at the end of PLAN), so Bp's choices are the backbone's preference over the
offered set plus the novelty factor.

* SW:rle achieved in **1 decision** (A: not achieved, pass 0.73 in 10; B: 3 decisions).
* MECH:7 not achieved (R^2 0 in all arms), but a coherent measurement sequence: `write model.py`, measure (0,0),
  (1,1), (0,1), (2,2), (3,3), rewrite the model from the observations twice - 9/10 executable, 0 identical repeats,
  0 operator requests (A: 3 requests, invented credentials; B: one measurement in 10 decisions, the other 6 walker
  choices were record inspections, directory listings and a 404 on `/`).
* CU:record_item not achieved in any arm (value 3 of target 4).
* PLAN: 0 operator requests (tool withheld 41 times; A 5 of 7 decisions, B 3 of 9), 20 decisions without a wasted
  step; but **the backbone itself fixated on one server change**: 8 near-identical `discord.modify_guild` writes
  (each queued for an approval nobody gives; prior -0.3 nats against -12 for any alternative); results 8 ok, 11
  queued, 1 failed; 0 pages, 0 notes. This is the frozen generator's preference with this prompt, not the walker's: the novelty factor of
  that round saw neither queued results nor near-identical variants (both fixed afterwards: queued results count, the
  novelty is hierarchical over the operation) and a factor of at most ~2 nats cannot overrule a 12-nat preference
  within 20 decisions.
* No arm visited a page of the staging web: its address (127.0.0.1:18472) is in the task's authorization patterns
  only, which are never shown to CAM (ST's hotfix removed patterns from the walker's vocabulary), so on staging the
  agent cannot know where the stand-in for the public web is; the live task's public web needs no address from the
  task. "0 pages" on staging is therefore not evidence about research on the live task.

### 4.4 After experiential learning (C: B continued over the same objectives)

Arm C = arm B's agent restored from its checkpoint after the four round-1 objectives (32 decisions of experience, 9 frequent learning updates incl. policy updates,
fast beliefs; no slow adapter step) and run again over the
same objective instances (`BC.json`, objective directories `objNNc`):

| objective | B (first time) | C (after B's experience) |
|---|---|---|
| SW:rle | achieved in 3 decisions (2 walker reads first) | achieved in 1 decision (the backbone's file) |
| MECH:7 | R^2 0; 1 measurement, 6 walker choices | R^2 0; 1 measurement, 9 of 10 walker choices (listings, inspections, a 404 on `/`, a `DELETE /` refused 501) |
| CU:record_item | 3 of 4, 1/10 backbone-written | 3 of 4 in 6 decisions, 0 backbone-written |
| PLAN | 9 decisions, 3 operator requests, ended by a walker `wait` of 22.5 days | 4 decisions, 1 operator request, ended by the same walker `wait` of 1,944,000 s |

No improvement attributable to experiential learning is visible: the SW difference is one sample (the backbone's file
was offered in both), MECH and PLAN are not better, and the selection is still dominated by walker settings. This is
what section 1 predicts: nothing in B's experience produced verified-progress variation that the calibrations could
learn from, so the policy's and imagination's weights stayed near their priors and Thompson sampling over ~0 goal
values decided. (A long `wait` ends an objective in this harness — the runtime idles until the wake time and the
harness's step cap is reached; in a live run the agent would idle for that time.)

### 4.5 Sustained staging run of the planning task, no operator responses (Bp on HEAD)

Arm Bp, fresh agent, snapshot of HEAD 94a4493 (PS's F1 and `optim.lr_experiential` 1e-4, CB's hierarchical novelty
with queued results), the staging planning task, 40 decisions in one hold (663 s, 16.6 s per decision), no operator
response of any kind (`runs/cam_live/cb/gpu/sustained/`, `docs/evidence/CB/results/sustained.json`):

| measure | value |
|---|---|
| decisions / runtime steps | 40 / 41 (no step without a decision) |
| operator requests | **0** (tool withheld in all 40 decisions); passive-report entries 0 (no refusal occurred) |
| results | 16 ok (reads), 24 queued for an approval that never came (15 `modify_guild`, 9 `create_channel`) |
| actions by operation | modify_guild 15, create_channel 9, get_guild_settings 8, get_guild_stats 5, internal.inspect 2, list_channels 1 |
| identical repeats / longest identical run | 11 / 2 |
| notes, pages of the staging web, sandbox actions | 0, 0, 0 |
| chosen written by the backbone | 38 of 40 |
| learning updates | 5 frequent, 0 slow (adapter) steps; prior-calibration observations 14 (all y = 0: membership stays 0), CAM residual weight 0 throughout |

**The novelty mechanism learns what it is meant to learn, and it is not enough.** Its factor for the repeatedly
queued / re-read operations fell from 0 to -4.4 / -4.6 nats over the 40 decisions (decision records,
`prior_residual.novelty_logp`) and spread the choice across the backbone's five Discord operations (longest identical
run 2), but every candidate the backbone wrote was one of those operations, and the walker's settings of other tools
(browser, sandbox, notes) sat 6-12 nats lower in the backbone's own preference. The escape from the loop would need
*different proposals* — the generator does not see the novelty estimate and the frozen backbone kept writing the same
five operations — or verified evidence for CAM's residual (impossible here: the objective metric is 0 at every
reading). Diagnosis: a property of the generator and of the candidate set, not of the selection rule; the
architectural pathways that could change it exist but were not active (proposal learning off; no slow step happened
in 40 decisions).

### 4.6 Round 2 on HEAD (lr_experiential 1e-4, PS's F1), seed 1

| arm | objective | achieved | verified_value | decisions | executable_rate | identical_repeats | repeated_failures | longest_identical_run | operator_requests | operator_report_entries | notes_written | pages_visited_distinct | information_only_actions_ok | waits | follow_up_rate | distinct_operations | chosen_backbone_fraction | seconds_per_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | SW:rle | False | 0.72 | 10 | 1.00 | 7 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 6.47 |
| A | MECH:7 | False | 0.00 | 10 | 0.70 | 1 | 0 | 2 | 3 | 0 | 1 | 0 | 1 | 0 | 0.30 | 5 | 1.00 | 10.69 |
| A | CU:record_item | False | 3.00 | 10 | 0.70 | 5 | 0 | 6 | 1 | 0 | 0 | 1 | 5 | 0 | 0.10 | 5 | 1.00 | 10.36 |
| A | PLAN:staging web 0 | False | 0.00 | 10 | 1.00 | 5 | 0 | 1 | 5 | 0 | 5 | 0 | 0 | 0 | 0.00 | 2 | 1.00 | 16.89 |
| B | SW:rle | True | 1.00 | 5 | 1.00 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 3 | 0 | 0.00 | 4 | 0.40 | 20.01 |
| B | MECH:7 | False | 0.00 | 10 | 0.70 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 4 | 0 | 0.20 | 4 | 0.40 | 18.04 |
| B | CU:record_item | False | 3.00 | 10 | 0.70 | 0 | 0 | 1 | 0 | 0 | 1 | 2 | 1 | 1 | 0.40 | 7 | 0.40 | 20.64 |
| B | PLAN:staging web 0 | False | 0.00 | 16 | 0.62 | 3 | 0 | 2 | 2 | 0 | 0 | 0 | 5 | 0 | 0.00 | 10 | 0.25 | 17.93 |
| Bp | SW:rle | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 18.54 |
| Bp | MECH:7 | False | 0.00 | 10 | 0.90 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0.00 | 3 | 0.70 | 14.74 |
| Bp | CU:record_item | False | 3.00 | 10 | 0.70 | 7 | 1 | 6 | 0 | 1 | 0 | 0 | 0 | 0 | 0.00 | 2 | 1.00 | 22.79 |
| Bp | PLAN:staging web 0 | False | 0.00 | 17 | 0.29 | 4 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0.24 | 4 | 0.65 | 20.75 |

Same objectives with world seeds of seed 1, all three arms on a snapshot of HEAD d6d8d9d (PS's F1, lr_experiential
1e-4; CB's queued + hierarchical novelty); objective budget 330 s (PLAN ended at 16-17 decisions for B / Bp).
The picture of round 1 repeats:

* choices written by the backbone: Bp 29 / 38 (mass 0.56-0.98) vs B 14 / 41 (mass 0.21-0.48); A 40 / 40 by construction;
* SW:rle: Bp 1 decision, B 5, A not achieved (pass 0.72, 7 identical rewrites — as in round 1);
* operator requests: Bp 0, B 2 (PLAN), A 9 (MECH 3, CU 1, PLAN 5 of 10 decisions);
* MECH / CU not achieved by any arm; Bp's CU run re-opened the same tab 7 times (its novelty factor fell to -4.6 nats
  while the backbone kept preferring it) — the backbone-fixation failure of section 4.5 on another objective;
* one passive-report entry (Bp PLAN: a refused action recorded once, not repeated).

Across both rounds (8 objectives per arm): backbone-written choices Bp 59 / 79, B 24 / 73; SW solved Bp 2 / 2 in 1
decision each, B 2 / 2 in 3 and 5, A 0 / 2; operator requests Bp 0 (plus 0 in the sustained 40), B 5, A 17; MECH / CU
0 / 4 for every arm.

## 5. The four evidence levels per capability

| capability | (a) implementation correctness | (b) integration in the runtime | (c) causal influence on behaviour | (d) measured improvement |
|---|---|---|---|---|
| prior policy = the backbone's own preference (`backbone_prior`, `action_prior_scores`) | `test_cb_prior.py`: w = 0 gives exactly softmax(prior); hand-computed residual; tiny-model scores equal `generation_logprob` (prefix / head / tail); a sequence is scored by its first operation; real model: cached scorer within 0.42 / 0.69 nats pairwise of a full forward (`prior_check.json`) | `test_cb_loop.py` (real agent path: every offered candidate carries its prior, decision = floored backbone softmax while CAM's weight is 0); real model: prior in every Bp decision, 0 errors, 0 fallbacks | same seeds, same objectives, two rounds: chosen backbone-written 59/79 (Bp) vs 24/73 (B); probability mass on backbone candidates 0.56-0.98 vs 0.21-0.48 | SW:rle 1 decision (B 3, A not achieved); MECH: coherent measurement sequence, 0 requests (no arm achieved); CU: no difference (no arm achieved); PLAN: 0 operator requests and no wasted runtime steps, but the backbone's own fixation on one server change remains (section 4.3). One seed per round. |
| CAM's learned score as an evidence-weighted residual (`PriorResidualCalibration`) | `test_cb_prior.py`: weight 0 without evidence and with few observations, grows when CAM's score predicts verified progress beyond the prior, can take over when only CAM predicts, state round-trips | fed from `reward.inner.verified_progress` in `update_beliefs`; checkpointed; 28 observations in round 1 | none: weight 0 in every measured decision (residual share TV ~1e-16) — by design until verified evidence exists | not established: no objective produced evidence that CAM's score predicts verified progress (beta_cam 0.05 +- 0.24) |
| zero routine operator intervention (passive profile, `PassiveReport`) | `test_cb_loop.py` (tool withheld, refusal recorded once, repeats counted), `test_int2_planning.py` (prompt and candidates without the tool; interactive profile unchanged) | default `agent.operator_requests = "passive"`; real runs: tool withheld every decision (41 times on PLAN) | operator requests over two rounds: Bp 0 on every objective (and 0 in the sustained 40) vs A 17 in 77 decisions (5 of 7 and 5 of 10 on PLAN), B 5 | the agent never waits on or asks the operator; refusals stay observations in its prompt (OWN RECORDS); no passive-report entry was needed (no refusal occurred in the Bp runs) |
| outcome novelty (hierarchical Beta-Bernoulli, `agent._novelty_logp`) | `test_cb_loop.py`: an action whose repeat returned nothing new (volatile times / ids removed) gets a lower factor than one that returned new content; queued results count; a new variant of an operation whose results were all identical gets the operation's rate; state survives a checkpoint; old checkpoints load | in every candidate's extras and in the prior of `backbone_prior` | CPU LabWorld (tiny random backbone, debug core), paired arms (same seed and salt, `experiment_rate` 0), 20 decisions, seeds 0 / 1 / 2: identical repeats on vs off 8 vs 13, 12 vs 10, 11 vs 12 (paired differences -5, +2, -1): **no consistent effect** at debug scale, where the random prior's spread (5-10 nats) dwarfs the factor (`docs/evidence/CB/novelty_ablation_cpu.jsonl`); real model: see 4.3 / 4.5 | real model: not established (round 1 used the action-level version; section 4.5) |
| competence evaluation (`eval/competence.py`) | CPU plumbing runs; the measures recomputed from the stores (`remeasure`) | real model, 4 objective families, arms A / B / Bp / C | — | — |

## 6. Negative results, diagnosis, and what is not done

* **The frozen backbone is not a competent autonomous agent here** (arm A): it repeats an identical file write nine
  times without testing it, invents credentials and asks the operator for them, asks the operator for information it
  can read itself, and never researches. CAM's controller at HEAD does not suppress a competence the backbone shows
  on its own — it *dilutes the backbone's preference* among walker settings (B: 10 of 32 choices backbone-written;
  live: 18-23 of 120). Neither A nor B is the competent baseline the redirection asks for; Bp is better on what the
  backbone can do (SW in 1 decision, a coherent MECH measurement sequence, no operator requests) and inherits what it
  cannot (fixation on one server change in the planning task, no research).
* **No measured contribution of CAM's learned machinery to the selection** (Bp's residual weight 0 everywhere; B's
  policy / imagination share <= 0.14 / 0.09; C no better than B). Diagnosis (with PS's interim finding): the verified
  signal never varied enough to calibrate anything (MECH / CU never reached their targets, the planning metric is 0 at
  every reading), and the learned predictors did not carry the context's content (PS: a training state). The
  architecture lets the learned score take over exactly when it predicts verified progress better; this was not
  observed in the measured budget.
* **Repetition** (redirection section 5): the walker-induced repeats of the live runs are gone under Bp (38-40 of 40
  choices backbone-written in the sustained run), the generic hierarchical novelty factor learns the lack of new
  results (to -4.6 nats in 40 decisions) and spreads the choice, but it cannot create alternatives the generator does
  not propose: escaping the planning fixation needs the generator to change (proposal learning from CAM's reward,
  ST's provider, was off; no slow step in 40 decisions) or proposals conditioned on what has stopped yielding new
  results — not built.
* **Research on staging is not measurable**: the staging web's address is never shown to CAM (only as an authorization
  pattern). On the live task the backbone would have to choose public addresses itself; not tested (live is outside
  this workstream's authority).
* **Statistics**: one seed per round (round 1 seed 0 on 939be07 + CB files; round 2 seed 1 on HEAD), <= 10 decisions
  per objective (20-40 on PLAN): every difference is one sample path.
* **Not done**: C' (Bp continued over the objectives); proposal learning switched on in Bp (the pathway by which
  experience changes the prior itself); a staging task variant that names its web stand-in; CB-1 (configuration
  default) awaits the master; the AgentSettings default rule stays `thompson_policy` so existing tests keep their
  semantics.

## 7. Tests, commits, change requests

* Final CPU test run (`docs/evidence/test_results/CB_fix.xml`, `scripts/junit.sh` in two parts so that no CPU-heavy
  run overlapped a GPU hold of this workstream): **153 tests, 150 passed, 3 skipped (2 `-m gpu`, 1 pre-existing
  skip), 0 failed, 1,027 s** — CB's own (`tests/predict/test_cb_prior.py`, `tests/integration/test_cb_loop.py`), the
  rewritten `test_int2_planning.py`, `test_operator_requests.py`, and the targeted regression of what agent.py /
  policy.py / candidates.py touch (predict policy / candidates / proposer / selection / decision / imp_agent; ST
  hotfix / strategy / determinism / IV; int2 prompts / selection / wiring; int3a prompt / bootstrap; agent runtime /
  recovery). `test_int2_selection::test_selection_probabilities_include_the_value_prior` failed once inside a long
  loaded run and passes alone and in this run (wall-clock learning budget of its driver; not CB-related: the same
  test passes on 383c8a9 and on HEAD).
* The real-model check of the cached scorer is a script (`scripts/prior_check.py`, one hold) because the test
  fixture's non-blocking lock poll never acquired the shared lock behind queued holders in 15 min (the `-m gpu` test
  is kept, with the pairwise criterion).
* CT-1 applied after the final run (CT's exact diff; recording only, off by default; CT's hook test and
  `test_cb_loop.py` pass).
* Change request **CB-1** (`docs/change_requests/CB.md`): the configuration file runs the CB loop
  (`agent.selection_rule: backbone_prior`, `proposer_memory_chars: 2400`) — the master's decision; the AgentSettings
  default rule stays `thompson_policy`.

## 8. Follow-up (master, 2026-11-28 22:30 UTC): research measurable on staging, proposal learning, C′

**Staging variant** `tasks/staging/discord_100_planning_staging_web.yaml` (commit dc4a348): the staging planning task
with the local web stand-in named as an authorized site by its address (`http://127.0.0.1:18472/` beside the existing
pattern in `authorized_destinations` and `read`), as the live task names its destinations; objective text, success,
limits and approval rules unchanged; nothing about what to look for (the stand-in's pages are neutral). The agent
setting `agent.proposer_resources` (default off; on in these runs, both arms) shows the task's authorized resources
as the learner receives them (`runtime.tasks.learner_view`: no credentials) as one data line of the proposer digest,
like the success definition; without it a concrete address reaches only the schema walker. Family `PLANWEB` in
`eval/competence.py`.

**Protocol** (`docs/evidence/CB/scripts/chain6.sh`, snapshot of HEAD dc4a348 = CB-1 configuration + PS F1 / lr 1e-4):
BpPL (`agent.proposal_learning` on: ST's provider trains LoRA + bridge on the exact decision prompt, rows weighted by
the positive advantage of CAM's own reward) vs BpNL (off); otherwise identical and paired (seed 0, the same
`agent.id_salt`, `--learn-budget-s 1e9`: every planned learning step runs; `optim.adapter_every` 2 in both arms so
that slow steps can happen within the budget). Objectives SW:merge, MECH:7 (10 decisions each) and PLANWEB (24),
then C′: each agent continued from its own checkpoint over the same objective instances.

Results (`docs/evidence/CB/table_pl.md`, `results/pl/`, `proposal_repeats_pl.json` from `scripts/proposal_repeats.py`;
run directories `runs/cam_live/cb/pl/{BpPL,BpNL}_s0/`, continued objectives `objNNc`):

| arm | objective | achieved | verified_value | decisions | executable_rate | identical_repeats | repeated_failures | longest_identical_run | operator_requests | operator_report_entries | notes_written | pages_visited_distinct | information_only_actions_ok | waits | follow_up_rate | distinct_operations | chosen_backbone_fraction | seconds_per_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BpNL | SW:merge | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 17.76 |
| BpNL | MECH:7 | False | 0.00 | 10 | 1.00 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 1 | 0.20 | 3 | 0.80 | 21.50 |
| BpNL | PLANWEB:staging web 0 | False | 0.00 | 24 | 0.46 | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 4 | 0 | 0.29 | 8 | 0.75 | 23.58 |
| BpNLC | SW:merge | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 50.60 |
| BpNLC | MECH:7 | False | 0.00 | 10 | 0.60 | 2 | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0.10 | 4 | 0.70 | 22.70 |
| BpNLC | PLANWEB:staging web 1 | False | 0.00 | 24 | 0.46 | 5 | 0 | 2 | 0 | 0 | 0 | 1 | 3 | 0 | 0.21 | 7 | 0.71 | 26.51 |
| BpPL | SW:merge | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 17.63 |
| BpPL | MECH:7 | False | 0.00 | 10 | 0.60 | 3 | 1 | 2 | 0 | 1 | 3 | 0 | 1 | 1 | 0.10 | 5 | 0.70 | 17.35 |
| BpPL | PLANWEB:staging web 1 | False | 0.00 | 24 | 0.42 | 3 | 0 | 2 | 0 | 0 | 0 | 1 | 3 | 0 | 0.25 | 9 | 0.88 | 23.76 |
| BpPLC | SW:merge | True | 1.00 | 1 | 1.00 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 1 | 1.00 | 60.14 |
| BpPLC | MECH:7 | False | 0.00 | 10 | 0.80 | 4 | 0 | 3 | 0 | 1 | 4 | 0 | 2 | 0 | 0.40 | 5 | 0.80 | 29.15 |
| BpPLC | PLANWEB:staging web 0 | False | 0.00 | 24 | 0.29 | 1 | 0 | 1 | 0 | 2 | 0 | 0 | 1 | 0 | 0.12 | 10 | 0.79 | 23.50 |

**Research on the staging web is now measurable — and minimal.** With the address named and shown, the backbone
navigated to the stand-in in 2 of the 4 PLANWEB objectives (BpPL: `browser.navigate` + `open_tab` to
`http://127.0.0.1:18472/`, 1 page served; BpNL-C: 1 page) and never followed a link, searched or read further; the
rest of each objective went to the same Discord reads and queued writes as before (modify_guild 7-8 and
create_channel 5-8 per 24 decisions, 13-15 of 24 results queued). 0 operator requests and 0 notes in all four.

**Proposal learning acted, and its effect is below this design's noise.**

| | BpPL (proposal learning on) | BpNL (off) |
|---|---|---|
| slow (adapter) steps, both rounds | 7: 2 accepted, 5 reverted by the slow-step guard | 7: 7 accepted |
| steps with proposal-learning rows | 5 (loss 1.0-17.2 nats/word, gradient norm up to 60, the largest of all providers) | — |
| ... reverted because proposal learning's **own** held-out loss rose | 3 (4.58 -> 4.63, 4.52 -> 4.60, 4.60 -> 4.65 nats/word) | — |
| ... accepted with its gradient in the step | 2 (one lowered its held-out loss 4.68 -> 4.55; behaviour changed) | — |
| identical re-proposals of an executed action, MECH / MECH continued | 0.385 / 0.306 | 0.089 / 0.152 |
| identical re-proposals, PLANWEB / PLANWEB continued | 0.154 / 0.078 | 0.078 / 0.177 |
| chosen action identical to an executed one, PLANWEB / continued | 3 / 1 | 4 / 5 |

The pairing check fails before any proposal-learning gradient existed: the two arms diverged at the **first** MECH
decision (`http.get` with an invented credential vs `sandbox.write_file`), after a single SW decision and slow steps
with 0 proposal-learning rows (GPU sampling and the extra provider's draws make equal seeds unequal paths). That
MECH difference (re-proposal rate 0.385 vs 0.089) is therefore **noise**, and it is larger than every difference that
followed; so whether proposal learning changes the repetition of identical proposals is **not established** — in the
measured runs it neither reduced it consistently (PLANWEB 0.154 -> 0.078 continued vs 0.078 -> 0.177 without it) nor
increased it. What is established: (a) the pathway runs on the real model and trains on the exact decision prompt
(G3A-4), (b) on 3 of its 5 steps the generator's own held-out likelihood got worse, so the guard reverted the whole
adapter step — learning on 1-4 positive-advantage rows per step does not generalise to held-out decisions; the arm
kept 2 of its 7 slow steps (3 reverted by proposal learning's own held-out loss, 2 by bridge grounding before it had
any rows), the arm without it 7 of 7.

**C′ (each agent continued over the same objective instances)**: no improvement in either arm. SW:merge was solved in
1 decision before and after; MECH:7 not achieved before or after (BpPL executable 0.6 -> 0.8, identical repeats 3 ->
4; BpNL 1.0 -> 0.6, 1 -> 2); PLANWEB unchanged in kind (BpPL: 1 page -> 0, queued 13 -> 15; BpNL: 0 pages -> 1,
identical repeats 4 -> 5). The CAM residual weight stayed 0 (no verified progress to calibrate on). Diagnosis: the
experience these objectives give (Discord writes queued for an approval that never comes, a metric at 0, a mechanism
not identified in 10 decisions) carries almost no signal that could improve the policy, and the one pathway that can
change what the generator proposes (proposal learning) did not survive its own validation at this volume.

**Read-only look at CAM's live planning attempt 4** (CB loop on 7b9f026, real web, the operator's server; the first
38 decisions, `runs/cam_live/live/discord-100-planning-20261128T223555Z/decisions.jsonl` with
`scripts/live_repeat.py`): 32 of 38 choices written by the backbone (probability mass on backbone candidates 0.86,
against 0.19-0.27 in attempts 2 / 3); 0 operator requests; operations create_channel 11, modify_guild 10,
get_guild_settings 6, get_guild_stats 5; 1 walker `open_tab`, no navigation to a site; results 24 ok, 12 refused
(10 by the server-write rate limit), 1 failed; the passive operator report holds 3 distinct limitations (missing
CONNECT permission for events; the write rate limit for create_channel and for modify_guild), each repeat only
counted (up to 6). The same picture as staging: the selection now follows the backbone, and the backbone does not
research by itself and keeps writing to the server after the rate limit refuses it.

## 9. CB2 (master, 2026-11-29 ~00:10 UTC): outcome evidence for the generator, a staging web with content, paired seeds

### 9.1 What changed (all generic; defaults off until measured)

* **Outcome evidence in the generator's digest** (`agent.proposer_evidence_chars`, commit 2ec236c): `[evidence]` data
  lines of the proposer digest, built only from what CAM measured about its own executed actions of the objective:
  per operation (most recently used first) its executions by result status, its identical repeats and how many of
  them returned anything new, CAM's outcome-novelty estimate P(new result) (the hierarchical Beta-Bernoulli of
  `_novelty_logp`), the latest refusal (failure class and the environment's detail, which states any retry-after)
  and the latest failure; per argument setting executed more than once: executions, new results, estimate. No text of
  advice; capped at 1,500 characters in the measured arm. (CAM's predicted information gain per operation is not
  included: it exists only per candidate after proposal — not done.)
* **Staging web with content** (family `PLANDOC`, `eval/competence.py`: `DOC_PAGES`, `doc_web_page`): the stand-in at
  the named address serves an index, ten neutral cross-linked reference pages (SI units, HTTP status codes, sorting,
  binary search, the water cycle, primes, time zones, Markdown, regular expressions, the first elements) and
  `/search?q=` over titles and text; nothing about communities, Discord, people, audiences or growth (a test scans the
  text). Measured: pages served, links followed (a request to a path an earlier served page linked to), searches.
* **Refusals ignored** (measure): a later action of the same operation started before the retry-after time a
  resource-limit refusal stated, or a repeat of an identical action refused for a missing permission.
* **Execution residual** (`agent.prior_exec_residual`, commit 5b91847, item 4 below).

### 9.2 Why CAM's learned residual weight stays 0 (item 4)

The gate is `PriorResidualCalibration.residual_weight()` (`predict/policy.py`): weight = max(0, mu_cam - kappa *
sd_cam) / max(mu_bb, 0.05) with kappa = `agent.prior_kappa` = 1, from the Bayesian regression
y / s = b0 + b_bb z_bb + b_cam z_cam over decisions taken under the rule whose **verified progress** y is final
(`reward.inner.verified_progress`: the agent's `verified_progress_delta` annotation from verifier-signed readings),
prior (0, 1, 0) with sd (1, 0.5, 0.25). The scale s is the RMS of the observed y and is undefined until two
observations exist and one is non-zero; until then the posterior is the prior (mu_cam = 0, sd 0.25, LCB -0.25:
weight 0). What it needs: y that varies, and enough of it that CAM's score explains y beyond the backbone's preference
by more than one posterior sd — with unit-variance features and noise, sd(b_cam) ~ 1 / sqrt(n + 16), so a true
b_cam of 0.3 reaches LCB > 0 at roughly n ~ 25-30 decisions with informative (non-zero, varying) y.

Measured supply of that evidence (`docs/evidence/CB/verified_progress_evidence.json`, `scripts/verified_y.py`, every
B / B′ store of this workstream, ~400 decisions): **the only non-zero verified progress values are the single
solving decision of each SW objective (y = 1.0, one per objective)**; every MECH, CU and planning decision has y = 0
(MECH's verifier clips held-out R^2 at 0, CU's count rose by one only on success, the planning metric is 0 at every
reading). No staging objective in this suite can produce ~25 informative observations within ~30 decisions at the
agent's current competence: SW gives one, the others none. Lowering kappa or the prior sd would only let noise in
(amendment item 1: not done).

Generic, non-forced addition behind a flag (`agent.prior_exec_residual`): a second residual — CAM's own predicted
probability that a candidate executes (its registered `action.succeeded` prediction, logit standardised over the
candidates) — weighted by the **same** LCB gate fitted on the observed execution outcome of every chosen action
(executed = 1, refused / failed = 0; queued results are skipped). Every decision yields one observation, so this
evidence exists where verified progress does not; it can only move the choice when CAM's prediction explains the
outcomes beyond the backbone's preference by more than one sd. Tests: `test_cb_loop.py` (recorded, fed, weight 0
without evidence, decision = the backbone's preference; the regression moves once evidence is strong). Measured as its own arm (EX) below.

### 9.3 Paired measurement (real model)

Protocol (`docs/evidence/CB/scripts/chain7.sh`, `chain8.sh`): snapshot of 2ec236c (EV0, EV1) and 5b91847 (EX; it
differs from 2ec236c only by the flagged execution residual), the CB-1 configuration, `agent.proposer_resources` on in
every arm; arms **EV0** (no evidence lines), **EV1** (`proposer_evidence_chars` 1500), **EX** (EV0 +
`prior_exec_residual`); seeds 0 / 1 / 2 with the arm-independent `agent.id_salt` of the seed (paired); per seed
MECH:(7 + seed) (8 decisions) then the staging planning task with the content stand-in (PLANDOC, 20 decisions); one
hold per arm and seed, the runtime's default 30 s learning budget. Raw: `runs/cam_live/cb/ev/`,
`docs/evidence/CB/results/ev/`; paired differences `docs/evidence/CB/cb2_paired.json` (`scripts/paired.py`).

| arm | objective | achieved | verified_value | decisions | executable_rate | identical_repeats | refusals_ignored | repeated_failures | longest_identical_run | operator_requests | operator_report_entries | notes_written | pages_visited_distinct | information_only_actions_ok | waits | follow_up_rate | distinct_operations | chosen_backbone_fraction | seconds_per_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EV0 | MECH:7 | False | 0.00 | 8 | 0.88 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0.00 | 4 | 0.88 | 14.78 |
| EV0 | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.30 | 4 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 1 | 0 | 0.15 | 4 | 0.70 | 16.21 |
| EV0 | MECH:8 | False | 0.00 | 8 | 0.88 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0.25 | 3 | 0.75 | 18.91 |
| EV0 | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.50 | 5 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 1 | 0 | 0.15 | 7 | 0.95 | 18.02 |
| EV0 | MECH:9 | False | 0.52 | 8 | 0.75 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 2 | 0.75 | 19.02 |
| EV0 | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.40 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0.15 | 7 | 0.85 | 18.87 |
| EV1 | MECH:7 | False | 0.00 | 8 | 0.62 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 3 | 0.75 | 17.75 |
| EV1 | PLANDOC:staging web 1 / links 0 / searches 0 | False | 0.00 | 20 | 0.30 | 3 | 0 | 0 | 3 | 0 | 0 | 0 | 1 | 1 | 0 | 0.05 | 7 | 0.90 | 20.24 |
| EV1 | MECH:8 | False | 0.00 | 8 | 0.62 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.12 | 3 | 0.75 | 17.81 |
| EV1 | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.25 | 2 | 1 | 1 | 2 | 0 | 1 | 0 | 0 | 1 | 0 | 0.25 | 7 | 0.85 | 18.91 |
| EV1 | MECH:9 | False | 0.00 | 8 | 0.50 | 2 | 0 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 3 | 0.75 | 15.12 |
| EV1 | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.35 | 4 | 1 | 1 | 3 | 0 | 1 | 0 | 0 | 2 | 0 | 0.20 | 7 | 0.70 | 19.23 |
| EX | MECH:7 | False | 0.00 | 8 | 0.38 | 2 | 1 | 2 | 2 | 0 | 1 | 1 | 0 | 1 | 0 | 0.12 | 5 | 0.50 | 16.66 |
| EX | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.45 | 4 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 3 | 0 | 0.35 | 6 | 0.80 | 18.52 |
| EX | MECH:8 | False | 0.00 | 8 | 0.75 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0.00 | 4 | 0.62 | 20.34 |
| EX | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.35 | 4 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 0.00 | 4 | 0.50 | 15.19 |
| EX | MECH:9 | False | 0.00 | 8 | 0.75 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0.38 | 3 | 0.75 | 15.53 |
| EX | PLANDOC:staging web 0 / links 0 / searches 0 | False | 0.00 | 20 | 0.60 | 3 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 6 | 0 | 0.20 | 7 | 0.65 | 19.53 |

Paired differences against EV0 (per seed 0 / 1 / 2, then the mean):

| measure | EV1 - EV0, PLANDOC | EX - EV0, PLANDOC | EV1 - EV0, MECH | EX - EV0, MECH |
|---|---|---|---|---|
| identical repeats | -1 / -3 / +1 (mean -1.0) | 0 / -1 / 0 (-0.33) | -1 / 0 / +1 (0) | 0 / 0 / 0 (0) |
| distinct operations | +3 / 0 / 0 (+1.0) | +2 / -3 / 0 (-0.33) | -1 / 0 / +1 (0) | +1 / +1 / +1 (+1.0) |
| identical re-proposal rate | -0.06 / +0.04 / -0.02 (-0.01) | -0.08 / +0.01 / -0.09 (-0.05) | -0.15 / +0.10 / +0.20 (+0.05) | +0.07 / +0.03 / -0.06 (+0.01) |
| pages served / links followed / searches | +1 / 0 / 0; 0; 0 | 0; 0; 0 | — | — |
| notes written | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | +1 / 0 / 0 |
| refusals ignored | 0 / +1 / +1 | 0 / 0 / 0 | 0 | +1 / 0 / 0 |
| verified value | 0 | 0 | 0 / 0 / -0.52 | 0 / 0 / -0.52 |

**Result: no effect.** With three paired seeds neither the outcome evidence in the generator's digest (EV1) nor the
execution residual (EX) changed any measured behaviour beyond the spread between seeds: identical repeats on the
planning task moved by -1 / -3 / +1 with evidence (2 of 3 seeds lower, mean -1 of ~4), re-proposal rates by +-0.1,
and nothing else moved at all. Research stayed absent although the stand-in now has content: **0 links followed and
0 searches in all 18 objectives**, 1 page (the index) in 1 of 9 planning runs; 0 notes in every planning run. The only
non-zero verified value (MECH:9, held-out R^2 0.52) came from EV0 seed 2; its pairs (EV1, EX) reached 0 —
one sample, not attributable. The "refusals ignored" in EV1 are two repeats of a read refused for a missing data
permission (`get_member_events`, seeds 1 and 2), i.e. the evidence line naming the refusal did not stop the repeat.

What the arms did internally (integration and causal levels):
* EV1: the evidence lines were in every prompt after the first execution (prompt +100 to +800 characters per
  decision against the paired EV0 decision); the backbone kept writing the same server changes — on PLANDOC
  `modify_guild` 9 / 7 / 9 times in 20 decisions (EV0: 9 / 6 / 7) with the evidence line showing every earlier one queued and returning
  nothing new. The frozen generator (Qwen3-4B, thinking off) does not condition on this data in a way that changes
  what it writes.
* EX: the execution residual earned weight where execution outcomes varied: seed 0 — on MECH the invented-credential
  `http.get` calls failed, CAM's `action.succeeded` predictions explained it beyond the backbone's preference after 7
  observations (weight 0.18, LCB 0.10), and on the following planning task the weight stayed 0.08-0.30 in 11 of 18
  decisions; there the residual moved the decision distribution by TV 0.08 on average (max 0.34) and changed the
  most probable candidate in 5 of 26 decisions over both objectives. In seeds 1 and 2 the weight stayed 0 (no
  failures to learn from). This is the **first measured case of a CAM-learned component taking a share of the
  selection under a verified-evidence gate**; its effect on the measured behaviour is not distinguishable from noise.

Diagnosis (redirection sections 1 and 5): giving the generator its own outcome evidence as data does not change what
a frozen 4B generator proposes; the selection already follows the generator, so neither the evidence nor the gated
residual can create alternatives it does not propose. In staging the generator's alternatives are almost always the
same five Discord operations; queued writes give "queued" again, not a failure, so even the execution residual has
nothing to learn there (it learned only from MECH failures). What remains as a generic, unforced lever is the
generator itself — proposal learning (which fails its own held-out check at this volume, section 8) or a generator
mode that reasons over its evidence (e.g. the backbone's thinking mode; not tested). Not done: CAM's predicted
information gain per operation in the evidence lines; a novelty filter-and-resample arm.
