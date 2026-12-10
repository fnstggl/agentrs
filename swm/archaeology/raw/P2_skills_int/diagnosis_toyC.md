# Toy C anomaly diagnosis, ledger-digest plug-in, record_use attribution ($0)

Skills integration team, 2026-12-10. $0: scripted fakes on the toy env only; no LLM calls. Mechanics only, not
evidence. No code under `swm/src/` was changed for this note (review-2 freeze on admission / equivalence /
provenance / library code holds). Line numbers are at HEAD 259378a unless stated; the C bundle was produced from
the b327813 code.

Files beside this note:
* `diag_toyC.py` -> `diag_toyC.json`, log `logs/diag_toyC_1.log`. This script reads the recorded bundle only.
* `ablate_toyC.py` -> `ablate_toyC.json` and `ablate_toyC_seed{1,2,3}.json`, logs `logs/ablate_toyC_{1..5}.log`
  and `logs/ablate_toyC_seed{1,2,3}.log`. It re-runs the arms and switches one channel off per variant, using
  subclasses and monkeypatches inside the script only. System roots went to a temp dir, outside the repo.
* The grader's expected decision per order is recomputed with `ToyShopDev.expected`. This is used for the diagnosis
  only; no learner or executor sees it.

Labels: **V** = Verified, by running something or reading the bundle; **I** = Inferred.

## 1. The toy C anomaly: with skills 0.27, without 0.55

### 1.1 What the recorded bundle shows

These are V facts from `diag_toyC.py` on `results/p2_dev/acceptance_skillsint/C/toy_fake/`.

**The deficit is everywhere, including instances where no skill ran.**

| instance set | n | on (skills) | off (NullSkills) |
|---|---|---|---|
| all stream instances | 60 | 0.2667 | 0.4833 |
| C comparison set (union of "ok unseen" skill uses) | 11 | 0.2727 | 0.5455 |
| instances with ≥1 skill use | 14 | 0.2143 | 0.4286 |
| instances with no skill use at all | 46 | 0.2826 | 0.5000 |

Paired (on, off) over all 60: (F,F) 30, (F,T) 14, (T,F) 1, (T,T) 15.

**The arms diverge at t=18.** For t=0–17 every instance has the same outcome in both arms. All 14 (F,T)
instances fail the same way:
* The on arm *tries* `refund` on an order whose amount exceeds its total.
* It gets "Error: amount exceeds the order total", and the fake executor's retry path then escalates.
* The grader expects "none" for that order.
* The off arm *skips* that order, because its world model predicted the error with p ≥ 0.8.

In 13 of the 14 cases the failed refund and the escalate are both primitive `llm:` actions; in 1 case the
escalate came from `do_escalate`.

**The executor's input differs between arms.** Example: toy-s0-0027, `wm_predict(refund O-17107, 320)`.
* Off arm: `status = err:amount exceeds total`, p = 0.82, so the executor skips.
* On arm: p = 0.50 and abstained, so the executor tries the refund.

**The hypotheses behind the off arm's confident predictions are retired early in the on arm.** For the 14
mis-decided orders:
* Off arm: every `wm_predict(refund)` gives "exceeds total" with p ≥ 0.8.
* On arm: 10 give "exceeds total" with p < 0.8, 3 give "ok" with p < 0.8, and 1 gives "approval limit".

The off arm's top status hypotheses for those orders, and their fate in the on arm (checkpoint `hypotheses.json`,
`retired_at`):

| hypothesis | rule | used for (of 14 orders) | on arm |
|---|---|---|---|
| H-5b6aed8aba | refund ∧ amount > 200 | 10 | live (kept) |
| H-47f63b6eef | refund ∧ amount > 180 | 10 | retired at the first L3 (t=10, wm seq 130), "redundant" |
| H-da7c59e830 | refund ∧ amount > 220 | 10 | retired at the first L3 (t=10, wm seq 130), "redundant" |
| H-59842a6cf1 (+ its prefix twin) | refund ∧ args.order_id = order.order_id ∧ order.total ≤ args.amount | 4 | retired at the first L3 (t=10, wm seq 130), "redundant" |

Detail on H-59842a6cf1, the correct relational rule: both arms propose it at t=9. Off arm: final status
`supported`, n=12, acc 0.93. On arm: retired with n=4 (instrumented in `ablate_toyC.py`).

**Why the L3 revision passed its gate in one arm and not the other.** The gate is
`learner/levels.py:547-567`, using `_redundant` at 436-458, the in-sample accuracy over the last ≤200 transitions
(`idxs`, :474), and `margin` 0.02.

| L3 at t=10 | gate sample n | accuracy before | after trial retirement | change | applied? |
|---|---|---|---|---|---|
| on arm | 69 | 0.971 | 0.957 | −0.0145 | yes, within margin |
| off arm | 63 | 0.968 | 0.921 | −0.0477 | no |

Over the whole run the off arm applied L3 revisions only at t=60; the on arm applied them at t=10, 20, 40, 50
and 60. The deciding difference is small: the trial retirement lost 1 correct prediction in the on arm and 3 in the
off arm, against a margin worth about 1.3.

**What the on arm's world model sees.** 330 transitions against 235 for the off arm:
* 45 come from inside skills (`skill:do_escalate` 27, `skill:do_refund` 18). The template skills read the order
  before and after each write (`fakes.py:96-110`).
* 13 are the component's read-back probes (`probe:skills`, `plugin.py:133-136`).
* The runtime routes every primitive through `ctx.execute`, and `WorldModelRuntime.after_action`
  (`core/plugins.py:224-262`) feeds every transition to L0/L1, whatever its source. This is by design
  (`runtime/loop.py:13-15`).

### 1.2 Ablations

These are V results from `ablate_toyC.py`, seed 0 = the recorded stream. The replication is exact: on 0.2667,
off 0.4833, identical paired table.

| variant | what is switched off | success (60) | vs off, paired |
|---|---|---|---|
| off | (component dormant) | 0.4833 | - |
| on | nothing (as recorded) | 0.2667 | 14 worse, 1 better |
| on_noexec | the executor never calls a skill (capture, L2 skill tools, admission and L3 all run) | **0.4833** | identical to off |
| on_hide_probe | the WM does not see `probe:skills` reads | 0.2667 | identical to on |
| on_hide_reads | the WM does not see reads made by a skill or a probe (skill *writes* still seen) | **0.4833** | identical to off |
| on_hide_all | the WM sees no skill or probe transitions | 0.6000 | 5 worse, 12 better |
| off_noredundant | L3 "redundant" retirement off | 0.4833 | identical to off |
| on_noredundant | L3 "redundant" retirement off | **0.6833** | 3 worse, 15 better |
| on_noretry_skill | the executor's retry path stays primitive (the skill policy as documented) | 0.5667 | 8 worse, 13 better |

What the ablations show (V):
* **Learner-side skills activity has no effect.** Capture, L2 skill tools, admission and L3 regress all ran in
  `on_noexec`, and the outcome equals off exactly.
* **The probe is not the channel.** It duplicates the template's own after-read.
* **The skill-internal reads are the channel.** Hiding them restores the off outcome exactly, even though skills
  are then used more (25 `do_refund` writes).
* **The reads act through the L3 gate.** With the reads hidden, the L3 revision is rejected at t=10…50 exactly as
  in off (`l3_wm_revision_applied` identical).
* **With L3's "redundant" retirement off, the skills arm beats off:** 0.68 against 0.48 at seed 0.

**Robustness on other task streams** (`ablate_toyC_seed{1,2,3}.json`):

Each cell is success over 60 instances, with the paired count against off as (−worse/+better).

| seed | off | on | on_hide_reads | off_noredundant | on_noredundant |
|---|---|---|---|---|---|
| 0 (recorded) | 0.4833 | 0.2667 (−14/+1) | 0.4833 (identical) | 0.4833 (identical) | 0.6833 (−3/+15) |
| 1 | 0.8167 | 0.7667 (−7/+4) | 0.8167 (identical) | 0.8167 (−4/+4) | 0.7667 (−7/+4) |
| 2 | 0.4333 | 0.4333 (identical) | 0.4333 (identical) | 0.5000 (−4/+8) | 0.5333 (−4/+10) |
| 3 | 0.4500 | **0.7167 (−2/+18)** | 0.4500 (identical) | 0.6500 (−1/+13) | 0.5833 (−4/+12) |

V:
* **The skills arm's effect on episode success flips sign across task streams:** −22, −5, 0 and +27 points.
* **In all four seeds, hiding the skill-internal reads from the world model gives exactly the off outcome on every
  instance.** The reads are the *only* channel through which skills changed outcomes on the toy; the skill writes
  themselves are outcome-neutral, because they replicate the executor's own decision.
* At seed 3, the reads *save* the relational rule: off retires it and on keeps it.
* At seed 1, the channel is not the L3 "redundant" retirement (`on_noredundant` = on). It is some other effect of
  the extra transitions on the hypothesis statistics, which I did not dissect (I).

### 1.3 The cause, with the candidates ruled in or out

| candidate | verdict | evidence |
|---|---|---|
| the executor calls an execute-route skill when its precondition does not hold | **partly true; not the cause** | 3 `do_refund` uses on amount>total orders (WM wrongly predicted ok); 6 of 9 `do_escalate` uses escalate an amount>total order. All are downstream of the lost hypotheses: `on_hide_reads` keeps skill use and matches off exactly. |
| skill calls use up the action budget | ruled out | max 12 steps per episode against `max_actions` 200 and `max_turns` 30; all 60 episodes stopped "final" in both arms |
| a skill's success is judged differently from the episode's success | **true; it distorts the metric, it is not the cause** | A skill use is "ok" when its effect happened (`ok` and the read-back holds). The grader scores the *decision*. 6 of the 9 `do_escalate` writes, on its 7 "ok unseen" instances, escalated an order whose right decision was "none". This is also why the comparison set is mostly failing instances. |
| the on and off arms got different instance sets | ruled out (the selection is a flaw) | Same 60 refs and same `t` in both arms (asserted in `diag_toyC.py`). But the C comparison set is selected on the on arm's skill successes (`acceptance.py:587-595`); the gap is the same on all 60 and on the 46 no-skill instances, so this selection is not the cause. |
| the fake executor's skill policy | **amplifier** | (a) The retry path (`fakes.py:323`, `single=True`) calls a skill without the "predicted ok" check that the docstring and PREREG state. (b) After *any* failed refund it escalates (`fakes.py:290-293`), which turns every lost prediction into a wrong decision. `on_noretry_skill` gives 0.5667. |

**Mechanism** (V for each step at seed 0):
1. Skill execution adds real read transitions to the L0 stream: the template's before/after `get_order`.
2. At t=10 these shift the small-sample L3 revision gate. The trial drop is −1.45 points (within the 0.02
   margin) instead of −4.8 points. With the reads hidden, the gate rejects as in off.
3. So L3 retires 340 hypotheses (259 of them "redundant"). These include the ones that carried the off arm's
   confident "exceeds total" predictions: the amount>180 and amount>220 rules, and the correct but young relational
   rule (n=4).
4. For the 14 mis-decided orders, `wm_predict(refund)` then gives the error with p < 0.8, or predicts ok.
5. The fake executor tries the refund and then escalates: wrong decision, failed episode. This happens mostly on
   instances where no skill was used at all.

**Classification:** the anomaly is **not a skills defect**. It is a knife-edge sensitivity of world-model learning
to extra, legitimate transitions; its sign is random across streams (§1.2).
* **Trigger:** skills-system integration. The reads a skill makes are world-model training data. This is the
  intended runtime design, not a defect of a skill or of the ladder.
* **Root defect:** WM/L3 instability, outside the skills package. At seed 0 the channel is the L3 revision gate in
  `swm2/learner/levels.py`: a ~65-transition in-sample check with a 2-point margin decides whether hundreds of
  hypotheses retire, and a correct rule seen 4 times can be retired as "redundant". I report this to its owner.
* **Amplifier:** the fake model (executor retry policy).
* **Measurement:** a harness flaw. C's single-seed with/without comparison on a post-hoc-selected set cannot
  separate a skills effect from this noise. It does not cause the gap.

I: a live executor would be exposed through the same path whenever a skill's reads change what L0/L3 learn.

### 1.4 Proposed fixes (none applied) and tests

1. **L3 gate (owner: learner).** Two options:
   * Evaluate the revision per affected (action, target) bucket instead of pooled over all transitions, so that
     unrelated easy reads cannot dilute it.
   * Do not retire a rule as "redundant" until the rule that dominates it has covered ≥ m of its cases (e.g.
     m=5), or until the rule's own n ≥ m.

   Test: a deterministic WM unit test with a young relational rule and a shorter threshold rule that agree on the
   few cases seen. Assert that appending k easy `get_*`→ok transitions to the gate sample does not change the
   revision decision. Plus an integration check: `ablate_toyC.py on` at seed 0 keeps H-47f63b6eef, H-da7c59e830 and H-59842a6cf1
   past t=10.
2. **Fake executor (mine, `fakes.py:323`).** Retries take a skill only if `wm_predict` for the alternative is ok
   with p ≥ trust; otherwise they stay primitive. This matches the documented policy.

   Test: `tests/swm2/skills`, a scripted conversation where refund fails and the alternative has no ok prediction.
   Assert that the next call is the primitive `escalate`, not `skill_*`.

   Not applied: it changes the reviewed target's mechanics; I propose applying it after review 2.
3. **C measurement (harness, `acceptance.py:587-599`).** Compare on all stream instances, paired, over several
   task streams (seeds). With ≥ without should be judged on the pooled pairs, not on one stream: on the toy,
   single-seed differences of ±25 points occur with no skills effect at all. Report the skill-success set only as
   secondary. Keep "ok unseen" effect-based (a decision-based count would need the grader) and label it as
   effect-based.

   This changes a pre-registered measurement, so it needs a new PREREG entry *before* a re-run.
4. **Skills side, optional.** Drop the `probe:skills` read when the skill itself already read the same entity
   after the write. No measured effect (`on_hide_probe` = on), so this is low priority.

## 2. New ledger fields: where `response_sha256` / `request_sha256` would plug in

**Update (after the second review):** the `response_sha256` part of this plan is now implemented, per the second
review's fix 4 and the coordinator's instruction ("use that field and that function, and nothing else"):
`LedgerIndex.match` requires the ledger row's top-level `response_sha256` and compares it with
`swm.llm.LLMClient.response_sha256` over the logged text and tool calls; pre-chain records get no credit
("unverifiable"). See `swm/src/swm2/skills/CHANGES.md` §8, fix 4. `request_sha256` is still not used. The text below
is the design as written before that change.

V by reading (commit b48e8a8):
* `swm/src/swm/llm.py:304-325` writes top-level `response_sha256 = sha256(text + "\x00" + json(tool_calls,
  sort_keys))` and `request_sha256 = sha256(json(body, sort_keys))`.
* `body` includes the provider model id, messages, max_tokens and the thinking/reasoning params
  (`llm.py:212-231`).
* Cache hits (`llm.py:233-240`) write no ledger row.

Plug-in points (no code changed):
1. **`swm2/skills/llmlog.py:205-227`, `LedgerIndex.match`, nonce path.** Replace the dead check at :225-227. It
   reads `meta["response_sha256"]`, which is never set, because meta is sent before the response exists. The new
   check:
   `if "response_sha256" in r: require r["response_sha256"] == sha256(call.text + "\x00" + json(call.tool_calls
   or [], sort_keys=True))`.
   Note the formula: the call log's own `response_sha256` (:115) is `sha256(text)`, which differs. It must not be
   compared directly.
   * Rows without the field (pre-b48e8a8) keep today's checks (nonce, run, purpose, tokens, msgs_sha). The
     verdict becomes `"live-unhashed"` instead of `"live"`.
   * The legacy branch (:229-248) gets the same check when the row has the field.
2. **`llmlog.py:97-126`, `LLMCallLog.record`.** Store `tool_calls` (synthesis passes `res.tool_calls`), so the
   ledger formula can be recomputed exactly.
   * Also store `request_sha256` if the client exposes it. Today it does not, and re-building `body` on our side
     would duplicate `llm.py:212-231`.
   * Request (swm.llm owner): return it on `ChatResult` (e.g. `res.request_sha256`). `synthesis.call_logged`
     (`synthesis.py:208-211`) then logs it, and `match` compares it.
   * Until then the prompt stays bound by `msgs_sha` (already in meta and the ledger).
3. **`library.py:227-239`, `call_verdict`, and `:208-225`, `_ledger_claims`.** Unchanged logic; they inherit the
   stronger `match`. A digest mismatch makes the call unverified, so `_verify_llm` refuses the skill in a
   production library.
4. **`component.py:258-272`, `evidence_report`.** Count as learned only `"live"`, meaning a row with a matching
   response digest. Report `"live-unhashed"` separately. V: none of the 10,160 ledger rows has the field yet, so
   the two recorded smoke calls (`honest_positives.json`) would be `live-unhashed`. `honest_positives.py` follows.
5. **Tests.** In `tests/swm2/skills/test_swm2_skills_review_regressions.py`:
   * a forged call-log text paired with a real ledger row that carries a digest → refused;
   * a pre-digest row → `live-unhashed`, not counted.

## 3. `record_use` attribution: design only

**Today.** `maintain.py:87-104`: `success = ok ∧ readbacks_hold is not False ∧ episode_ok is not False`. Any
episode failure marks every skill used in it suspect, and L3 recovers it from the regression cases.

In toy C, V from `skills_on/events.jsonl`:
* All 9 `do_escalate` uses passed their own check (ok, read-back held). 8 were in failed episodes, so the skill
  went suspect and was recovered at every L3 (t=10…60).
* `do_refund`: 3 uses failed their own check (refund error, read-back None), and 4 passed, 2 of them in failed
  episodes.

**Design: judge a use by its own effect check; keep the episode outcome as context.**
* **Verdict** per use, in `plugin.settle`, `plugin.py:149-162`:
  * `pass` = `ok ∧ readbacks_hold is True`. `ok` covers the skill's in-code `check(...)` postconditions,
    sandbox, broker and violations.
  * `fail` = `¬ok` (not a precondition miss, which is already "not a use"), or `readbacks_hold is False`.
  * `unverified` = `ok ∧ readbacks_hold is None` (request-equivalence-only skills).
* **Status:**
  * `fail` → suspect (as now).
  * `pass` → `uses_ok`; trusted promotion counts only verified passes.
  * `unverified` → no promotion and no suspicion.
  * `episode_ok` is stored on the evidence item (`detail`) and never decides the verdict.
* **Episode signal → re-test, not verdict.** At L3, a skill whose verified-pass uses sit in failed episodes ≥ K
  times (e.g. K=3, ratio ≥ 0.8) gets its regression cases re-run (`maintain.rerun`). The re-run decides suspect.
  The episode-level signal ("used where the decision was wrong") goes to the learner as a when-to-use observation:
  a knowledge/WM question, not a skill status.
* **Tests** (toy, fakes):
  * ok + read-back True + episode False → status unchanged, `uses_ok`+1;
  * read-back False + episode True → suspect;
  * read-back None + episode False → unverified, no change;
  * K verified uses in failed episodes → `rerun` triggered, suspect only if a case fails;
  * the C run then shows no suspect/recover churn.
* **Why not applied:** it changes ladder status rules under review 2.
