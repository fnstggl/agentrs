# CB — competent autonomous baseline and the decision loop (operator redirection 2026-11-28b, critical path item 1)

Owner of `src/cam_live/agent.py`, `predict/candidates.py`, `predict/policy.py`, `harness/internal.py`,
`harness/operator_requests.py`, `eval/competence.py`, `tests/integration/test_cb_*.py`, `tests/predict/test_cb_*.py`.
Every number names the file or command it comes from. Scratch: `<scratch>/CB/` =
`/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB/`.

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
