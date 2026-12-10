# DRAFT pre-registration: Round-2 acceptance runs (A, B, E, H2, I) under the R2.0 protocol

Status: **draft, nothing run.** Written 2026-12-10, about 02:00 UTC; updated about 02:20 UTC with the
knowledge-quality team's R2.2–R2.4 (4d3eb8c) and the integration items they asked for. It becomes binding only when
committed with a frozen snapshot (see "Freeze") and after the coordinator's review. All costs below are estimates.

## What changes from round 1

| | Round 1 (live A, E, H; A ablation) | Round 2 |
|---|---|---|
| executor budget | 20 turns, 40 actions | **AutomationBench protocol** (`AB_PROTOCOL`): 50 turns, no action cap, last turn's calls not executed |
| budget visible to the executor | no | yes: a `[budget]` line after every tool result |
| repetitions | 1 (A ablation: 3) | **≥ 3 per arm** for A and E, with a cluster bootstrap over tasks (repetitions averaged within a task) |
| L1 | fires on any big surprise or repeated error; notes may prescribe | **R2.5 gate**: no call on successful reads or on errors that state their cause; notes diagnose; chains scored by outcome |
| learned procedures | none | **R2.1**: the learner may write `procedure` entries; L0 checks their triggers and injects them |
| retrieval | global BM25 statistics | **R2.7**: scope-local statistics (99ae5f3) |
| knowledge write path | wave 2, no write policy | **R2.2–R2.4** (4d3eb8c, `archaeology/P2_round2_knowledge.md`) with the repository write policy **enforced** in every arm: `SWMConfig(knowledge_write_policy="enforce")`, harness flag `--write-policy enforce`, written into each new system's `repo.json` at creation |
| episode-scoped entries | n/a | served only in their own episode: the runtime passes the episode's evidence id as retrieval context (briefing, `wm` pull channel, procedures) |
| L3 duplicate finders | lexical Jaccard, one kind | `method="signature"` (fact and rule as one class; a mixed-kind group is merged in place); under the enforced policy a merged general entry that lacks support stays a hypothesis |
| L2 prompt | no refusal handling | names the refusal tags `[outcome]`, `[ids]`, `[duplicate]`, `[scope]`, `[promotion]` and the response to each (open a question; restate without ids or `episode_scoped`; `kn_confirm` / `same_as` / `distinct_from`; keep the observed scope; leave it a hypothesis) |
| scopes | `ab/<app>` | unchanged: `ab/<app>` (task-family scopes considered and not adopted, see below) |
| flagged tasks | not reported | the four tasks with an unsatisfiable Slack assertion are **flagged and kept** |

- **Baselines.** Every baseline is re-run under R2.0. No round-1 number is reused as a baseline.
- **What gets credit.** The harness changes (R2.0 budget and budget line) go to every arm. Learning is credited only
  with differences *between* arms that share the protocol.

## Freeze

- **Code.** A new snapshot of the then-current commit, recorded by tree hash, with Round-2 code complete: R2.0, R2.1,
  R2.5, R2.6 and R2.7 here, R2.2–R2.4 from the knowledge-quality team (4d3eb8c) and the integration of R2.2–R2.4
  listed in the table above.
  - The A-ablation snapshot (dd21e40) is not reused.
  - Runs import the snapshot (`SWM_SRC`, `PYTHONPATH`), and the ledger is pinned (`SWM_COST_LEDGER`).
- **Model.** ds-flash for executor and learner, with thinking off. Off-peak only: no paid call 01:00–04:00 or
  06:00–10:00 UTC on weekdays.
- **Run ids.** `p2acc_live_<crit>R2_<date>`, one cap per criterion, plus a total cap.
- **Tests.** At the frozen commit the full suite has 0 failures in both venvs: the AutomationBench venv
  (`swm/tests`) and system Python (`tests`, and the knowledge, wm and sandbox tests).
- **Write policy.** `--write-policy enforce` on every criterion and arm (learned, fresh, ON, OFF, small, large). The
  bundle records `write_policy`; a bundle that says `off` is not a round-2 result.
- **The write policy is frozen as committed.** It is not tuned against round-1 A's entries or against round-2 output.
  Any change after the freeze needs a new pre-registration.

## Criteria, slices, arms

S is the sales dev list shuffled with `Random(0)`, as in round 1. R is the hr list (see `PREREG_live_H2.md`).

| crit | stream / probes | arms | reps | primary outcome |
|---|---|---|---|---|
| **A** | stream `S[0:40]`, learning on (L0–L3). Probes `S[52:87]`, 35 tasks, unseen, learner frozen. These are the round-1 ablation's probes, so the two results can be compared across protocols. | learned system vs fresh system (empty repository and fresh WM); probes run on fresh copies | 3 | learned − fresh probe score, cluster CI95. Also the existing A checks: kinds, provenance, authorship, predictive ablation |
| **B** | the A-R2 stream's own transitions ($0), plus 300 probe transitions sampled with seed 0 | world model vs frequency baseline ($0) vs LLM predictor baseline (one ds-flash call per transition: action, args, the agent-visible history, predict the status class) | 1 | accuracy and log-loss; `accuracy_gt_llm`. The LLM predictor is not yet written: about 60 lines at $0, tested with a fake before the freeze |
| **E** | `S[0:30]` | in-task learning ON vs OFF; independent stream pairs | 3 | ON − OFF score, cluster CI95; chain instances with outcome (`resolved`, episode score) |
| **H2** | hr `R[0:40]` learn; `R[40:50]` recall; `R[50:74]` score | small vs large system | 3 (score probes) | as in `PREREG_live_H2.md` |
| **I** | marketing: 10 tasks, shuffled with `Random(0)` | one stream SIGKILLed during the L2 call of task 5, then resumed | 1 | equality at restart (briefing, predictions, WM, repo content, tree and head) and stream continuity |

- **Optional plain baseline**, coordinator's choice and priced separately: the executor alone (no briefing, no WM
  tools, no notes, no procedures) under R2.0, on the A probes ×3. This separates "SWM vs nothing" from "learned vs
  fresh SWM".
- **Flagged tasks.** `S[0:40]` contains 2 of them (positions 22 and 33), and `S[0:30]` contains 1 (position 22).
  `S[52:87]` contains none. They stay in, and every result reports them separately.

## Write-policy diagnostic (reported, not a criterion)

Every bundle carries `write_refusals` (`experiments/p2/acceptance.py:write_refusals`). It holds:
- learner write calls, each counted once even when a system was copied for probes;
- restatements merged at write time (`merged_at_write`);
- calls the policy refused, the refusal rate, and counts by tag and by tool;
- the first 12 refused calls (tool, tag, kind, brief, reason).

Every round-2 result reports them. They are not used to change the policy or to re-run anything.

- **Toy-fake check ($0, Verified).** Criteria A, B and E–I ran under `--write-policy enforce` and under the default.
  - Statuses are the same either way: B, E, H and I pass; A, F and G fail.
  - The 30-task stream logs 126 learner write calls: 7 refused (2 `[outcome]`, 5 `[duplicate]`) and 20 merged at
    write time.
  - H's synthetic distractors needed adapting under the enforced policy (`conform_fixture`, reported in H's bundle):
    - 682 confirmed entries without two-episode support are held as hypotheses;
    - 150 briefs naming episode ids are episode-scoped.

    Toy H recall is 0.9209 under both policies.
  - **G now fails on toy.** It passed (54 → 26 entries) before R2.2. L3 finds no duplicates, with either finder,
    because R2.2 merges or refuses restatements at write time. G is not a round-2 criterion. Its definition (L3
    compression ≥ 30%) needs the coordinator's decision.

- **Known weakness (Source: `P2_round2_knowledge.md` §5–6, their replay of round-1 A, counterfactual).**
  - Of A's 90 `kn_add` calls, the policy would refuse 29: 20 by the outcome gate and 9 for identifiers.
  - Of 25 entries the diagnosis graded, it would refuse 11. These are 2 of the 3 wrong entries, 2 unverified entries
    and **7 correct ones**.
  - The outcome detector reads domain words such as "scoring" and "rubric" as grading claims.
- **Expectation.** A live learner sees the refusal and can respond (open a question, restate). The rate we measure is
  therefore not comparable one-to-one with the replay's 29/90.
- **Round-1 reference (Verified, $0).** Live A (round 1, no policy) logged 135 learner write calls and 0 refusals.

## Scopes: task-family scopes considered, not adopted

The knowledge-quality team notes that one scope per app makes widening and "same-scope contrast" vacuous (§6, and §7 open
item 1). A task-family scope would have to come from agent-visible task metadata only.

Measured on the 87 sales dev tasks, at $0 (`experiments/p2/r2_family_scopes.py` →
`results/p2_dev/round2/family_scopes_sales_dev.json`, counts only):
- **What the agent sees per task.** There is 1 system prompt and 1 tool list (`api_search`, `api_fetch`,
  `base64_encode`) for all 87 tasks. Only the instruction varies.
- **Services named in the instructions.** Matching against the 47 services of the agent-searchable API catalog:
  - 41 of 87 instructions name no service;
  - the rest form 19 distinct service sets (15 tasks name only Salesforce).
- **Not used.** The task name and the services the task's world allows are benchmark metadata. The second is derived
  from the assertions, which are grader data.

**Decision for round 2: keep `ab/<app>`.** An instruction-derived family would be a heuristic classifier that leaves
half the tasks unassigned. It would also cut retrieval across families, and A's probes are other tasks. Widening and
contrast checks therefore stay weak on AB in round 2. This is reported as a limitation, not fixed by tuning.

## Cost estimate

Basis: `results/p2_dev/round2/cost_estimate_50turns.json`, computed from live A's ledger (off-peak).

- The executor's cost per turn is flat at about $0.00035, because of caching.
- At 20 turns: $0.0063 per task, plus $0.0043 per task for L1, L2 and L3.
- Under 50 turns, episodes that were capped run longer. The **central** estimate extends them to 40 turns; the
  **upper** estimate extends them to 50.

| unit | central | upper |
|---|---|---|
| frozen probe execution | $0.0094 | $0.0109 |
| learning-stream task (executor + learner) | $0.0137 | $0.0152 |

| crit | composition | central | upper |
|---|---|---|---|
| A | 40 learning tasks + 35 × 3 × 2 = 210 probe execs | $2.53 | $2.90 |
| B | A's stream ($0) + 300 LLM predictions × about $0.0003 | $0.09 | $0.12 |
| E | 30 × 3 × 2 = 180 learning tasks | $2.47 | $2.74 |
| H2 | 40 learning tasks + 24 × 2 × 3 = 144 score execs (recall $0) | $1.90 | $2.18 |
| I | 10 learning tasks + 1 re-run L2 | $0.15 | $0.17 |
| **total** | | **$7.14** | **$8.11** |
| optional plain baseline | 105 execs | $0.99 | $1.14 |

- **Proposed caps.**
  - per criterion: the upper estimate + 15%;
  - total: $9.35, or $10.65 with the plain baseline.
  - A guard stops a criterion at its cap. Pairs or tasks that are not complete are reported and not imputed.
- **Risk to the estimate.** The prompt grows to about 67k tokens by turn 49 (extrapolated). That is within the model's
  context, but a cache miss would raise the per-turn cost. The guard stops the run if spend passes the cap.

## Reading rules (pre-registered now, applied unchanged)

- **A.**
  - The learned arm helps if the cluster CI95 lower bound of learned − fresh is above 0. It hurts if the upper bound
    is below 0. Otherwise the result is inconclusive.
  - The existing A pass conditions are unchanged, and the task-score result is reported beside them.
- **E.**
  - **Pass** requires ≥ 1 chain instance whose `outcome.resolved` is true. "Next action differed" alone no longer
    counts.
  - ON − OFF is reported with the cluster CI95.
- **B.** The round-1 thresholds apply, and `accuracy_gt_llm` is live.
- **H2.** As in `PREREG_live_H2.md`.
- **I.** The round-1 thresholds apply.
- **Invalid run.** A criterion with > 20% of episodes ending in API errors is invalid and is not re-run without a new
  pre-registration.

## Order and timing

1. A-R2 stream, then A-R2 probes. B is computed from A at $0, then its LLM baseline runs.
2. E-R2.
3. H2.
4. I-R2.

Each runs in background jobs with logs on disk. Probes are interleaved repetition-major, as in the ablation.
