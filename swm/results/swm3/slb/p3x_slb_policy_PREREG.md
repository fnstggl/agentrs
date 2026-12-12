# Pre-registration: policy learning from score feedback on ServeLearnBench (`p3x_slb_policy_m1`)

Written before the measured run. Development runs that preceded it are listed at the end; nothing below was
changed after the measured run started.

## Question
Does first-class policy induction from score feedback (`swm2.policy`: per-kind decision tables induced from
(looked-up fields, decision, score) rows of ALL episodes, contrast from lower-score rows, hypothesise-and-test in
serving, the table and the line about the request in the executor's context before it decides) make the new
architecture learn the hidden policy of ServeLearnBench -- where the same architecture without it scored Hidden 0.0
in three runs (`p3x_slb_skills_w0{a,b,c}`), our older integrations 94.4 (v1, 3 runs) and 100 (v2 pilot)?

## Design
- Scenario `banking_l1`, window 0 only: 84 serving tasks (official order, learning after every task), then the 41
  frozen test tasks of window 0 (16 Hidden, 25 Fully Specified), each on a private copy of the window snapshot.
- Runner `experiments/swm3/slb/run.py` (protocol and deviations as in its docstring), model `ds-flash`, thinking
  off, one repetition, `--no-skills` for every arm (isolates learning; the skills component is under concurrent
  development).
- Arms:
  - `R0` plain agent (no learning; tested from empty stores);
  - `R1` notes baseline (one free-text learner call per task; whole notes file in the prompt);
  - `R2` the three-component SWM as it is now (structural map + knowledge + experiences + controller + online
    context; learner variant swm3), no skills;
  - `R2P` = `R2+policy_learning=true` -- identical configuration plus the policy component with its defaults
    (`swm2.policy.store.DEFAULTS` as frozen after development run 5: serve, explore, max_explore 5, table 320
    tokens, per-request line 170 tokens, one structured learner call every 12 learning tasks plus bounded
    on-demand calls when an unsettled situation has no untried trial suggestion, deterministic plausibility filter
    for conditions (`plausible_only`), policy-change run 3 / 4 with at least 3 full-score rows).
  - All arms run on the working tree as it is at launch; it contains another engineer's uncommitted block-learner
    options (`l2_block = 0`, i.e. off, and `rules_briefing`, inert without a rulebook) -- the same for every arm.
- Code: worktree `agentrs-swm3` (branch `swm3/main`, uncommitted working tree); the sha256 of `src/swm2/policy/*.py`,
  `src/swm2/core/system.py` and `src/swm2/knowledge/hygiene.py` at launch is recorded in
  `p3x_slb_policy_m1/code_sha256.txt`; the plan sha256 is pinned by the runner in `plan.json`.
- Infrastructure: an episode whose executor call failed is not a result; the unit is re-run on resume.
  Per-run-id ledger caps: learning 0.45 USD per arm, test 0.25 USD.

## Metrics
- Primary: Hidden test score (x100, mean reward over the 16 Hidden test tasks). Contrasts `R2P - R2` and
  `R2P - R1`, paired on the test task, task bootstrap 95% CI (10,000 resamples; `experiments/swm3/policy/analyze.py`,
  cross-checked against the runner's `analyze`).
- Secondary: Fully Specified test score and the same contrasts; serving-stream score by block of 12 tasks (learning
  curve, all tasks and Hidden tasks); executor turns, executor prompt tokens and cost per test task; learning cost
  per serving task (all learner roles; the policy learner call separately); exploration log (exploratory
  decisions, how many were new, their scores); policy tokens injected per task.

## Decision rule (fixed now)
- "Supported": R2P Hidden >= 85 AND `R2P - R1` on Hidden > 0 with the CI lower bound > 0.
- R2P Hidden >= 85 but the CI of `R2P - R1` includes 0: "learns the hidden policy; not shown better than notes" --
  the gap to the older integrations is closed, superiority over the simple baseline is not established at n = 16.
- R2P Hidden < 85 and `R2P - R2` CI lower bound > 0: "partial": the component learns, the target is missed; the
  failures are classified (never learned / learned not shown / shown ignored / shown wrong) from the traces.
- `R2P - R2` CI includes 0: "not supported".
- Any Fully Specified loss of R2P against R2 with a CI excluding 0 is reported as a cost of the component whatever
  the Hidden result.
- One run of the frozen configuration; it is reported whatever it shows. With one repetition, between-run variance
  is not measured (v1 showed an SD of 7.65 points on Hidden across three runs): stated as a limitation.

## If budget remains (hard cap 3.00 USD for this whole task, development included)
Window 1 for `R2P` (and `R1` if affordable) continuing from the window-0 systems: the policy changes across windows;
reported as a curve (serving by block of 12, Hidden test score of window 1, versions opened, cuts), exploratory.

## Development runs before the measured run
Five development runs of the R2P arm alone on the same window (the test set of window 0 was therefore seen
during development: the measured run is a confirmation on a development scenario, not a held-out estimate; the
reserved scenarios stay sealed). Spend before the measured run: 0.97 USD.

| run | what it ran | Hidden / Fully Specified (test) | serving mean | what changed afterwards |
|---|---|---|---|---|
| dev1 | 22 serving tasks, stopped | - | - | nothing served until request kinds are told apart; single-support rules marked tentative |
| dev2 | 84 + 41 | 6.2 / 88.0 | 0.548 | trial failures no longer seed regions; two own failures per region; thresholds need contrast; default advice names no decision; LLM field prior (hard) |
| dev3 | 31 serving tasks, stopped | - | - | false policy-change cut (run 2 -> 3/4, >= 3 full); entity fields always candidates |
| dev4 | 84 + 41 | 18.8 / 96.0 | 0.595 | LLM field prior dropped (it omitted the deciding field and trapped the default) for a deterministic plausibility filter; LLM-ranked trial decisions per unsettled situation, named to the executor ("decide exactly X") |
| dev5 | 84 + 41 | 81.2 / 100.0 | 0.726 | none: this configuration is frozen |

Block size: the deterministic induction runs after every task in all runs; the LLM call was scheduled every 12
tasks (dev1-2), every 6 (dev3-4) and every 12 plus on demand (dev5). Block size 1 for the LLM call was not run.

