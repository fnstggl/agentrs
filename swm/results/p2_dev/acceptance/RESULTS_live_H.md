# Live acceptance H (scalable retrieval) on AB dev -- results

- status: **fail** (thresholds as coded at 51b3429: `{"repo_entries_min": 2000, "briefing_budget_tokens": 1500, "recall_min": 0.8, "score_margin": 0.05}`)
- run id `p2acc_live_H_20261210`, model ds-flash (executor and learner, thinking off); spend $0.22383 (run cap $0.35); paid calls of the process that wrote the bundle 482, of which in peak hours 0; stopped by guard: None
- ledger, all processes of this run id: 482 calls, $0.22383, peak-hour calls 0, first 2026-12-10T00:33:12+00:00, last 2026-12-10T00:48:45+00:00; by purpose (calls, $): `{"act": [445, 0.155553], "learn_L1": [37, 0.068278]}`
- time window (UTC): ['2026-12-10T00:32:56+00:00', '2026-12-10T00:48:46+00:00']
- code snapshot: `/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606`
- label: live LLM run (dev environment)

| measure | value | threshold |
|---|---|---|
| entries small / large | 197 / 2919 | large >= 2000 |
| max briefing tokens (large) | 1500 | <= 1500 |
| recall per recall-probe | [0.625, 0.625, 1.0, 0.714, 0.75] | |
| mean recall | 0.7429 | >= 0.8 |
| mean score small / large (12 paired probes) | 0.495 / 0.607 | large >= small - 0.05 |
| large-small, paired bootstrap CI95 | +0.112 [-0.046, +0.303] | (reported) |
| small repository | /home/user/agentrs/swm/results/p2_dev/acceptance/A/ab_live/system | |

Usage by role (systems after the probes):

| system | executor $ | executor calls | learner L1 $ | L1 calls | learner L2 $ | L2 calls |
|---|---|---|---|---|---|---|
| small | 0.4001 | 1133 | 0.1143 | 74 | 0.1416 | 226 |
| large | 0.4102 | 1138 | 0.1134 | 73 | 0.1416 | 226 |


## Reading

Model: ds-flash for executor and learner (same model both sides), thinking off. Code: frozen snapshot dd21e40;
thresholds unchanged. This is the fresh run (`p2acc_live_H_20261210`), started 00:32:56 UTC and finished 00:48:46, with
0 peak-hour calls.

**What this run shows.**
- Retrieval stays bounded at scale. With A's learned repository plus 2,722 synthetic distractor entries (2,919
  entries), the largest briefing was 1,500 tokens, within the 1,500 budget.
- The executor did not score worse with the large repository. Over 12 paired unseen probes, mean score was 0.607 large
  vs 0.495 small; large-small is +0.112, CI95 [-0.046, +0.303]. This passes the margin rule (large >= small - 0.05).

**Why it fails.** Mean recall is 0.743, below the 0.8 threshold.
- Per probe: 0.625, 0.625, 1.0, 0.714, 0.75.
- Gold is the 37 non-episode entries the small repository served for the 5 recall probes: 19 examples, 13 rules and
  5 facts.
- About a quarter of them were pushed out of the 1,500-token package by other-domain synthetic distractors. Package
  ranking under load is the weak point.

**What it does not show.**
- That the large repository helps. The +0.112 has a CI that includes 0. It is one run per condition on 12 tasks, and
  AB executor variance alone is that large.
- Anything about distractors from the same domain. The distractors are synthetic entries (`swm2.knowledge.synth`,
  seed 7) from other domains, authored `harness/H`.
- Note: L1 stayed on during the probes. `learn=False` turns off L2 and L3 only, so 37 L1 calls are in this run.
- Note: the usage tables above are cumulative and include A's history, because the small system is a copy of A's.

**Deviation from the pre-registration (found 2026-12-10 ~01:00 UTC during the recall diagnosis).** The pre-registration
lists recall probes `S[52:57]` and score probes `S[57:69]`; the run used `S[55:60]` and `S[60:72]` (verified from the
episode traces). Cause: the harness's AB stream length defaults to 3 (`ARGS.n or 3`) and `make_dev` takes probes after
`offset + n`, so `--offset 52` shifted both slices by 3. Both slices are still unseen by criterion A's repository
(A used `S[0:52]`); no threshold or metric is affected, but the tasks are not the pre-registered ones. Diagnosis of the
missed gold entries: `H/RECALL_DIAGNOSIS_live.md`.

**Deviation: the partial H run was discarded.**
- A first H process (`p2acc_live_H_20261209`) started 00:30:08 and was killed by the container restart at about
  00:31. By then it had made 22 calls ($0.010973) and completed 1 small-probe episode (ep0053
  `sales.calendly_discovery_call`, score 1.0).
- As instructed, it was discarded and not merged. Its directory was moved to `H/ab_live_partial_20261209_DISCARDED/`
  and its ledger rows are kept.
- H was re-run from a fresh copy of A's system under the new run id.

**Harness bug found after the run.**
- With `--from-root`, `copytree` also copied A's `knowledge.git.bundle` and `knowledge_head.txt` into `system_small`.
  The harness exported only the large system, so the small system's bundle was A's stale one (head 73f8f327).
- Fix: at about 00:52 UTC, the bundle was re-exported from the live small repository: head f954b8e6, 174 commits,
  verified. The stale pair was moved out of the results tree.
- The harness now also exports `system_small` (working tree; the frozen snapshot is unchanged).
- This affected no measured value.

**Related mechanics finding (not this run).** With the current working tree (WM wave 3, b1cded8), toy-fake H recall
drops from 0.894 (snapshot code) to 0.628.
- Swapping packages isolates the cause to `swm2/wm`. The fake learner now promotes more WM rules (17 vs 4), and more
  of them lose rank to distractors.
- The cause was not traced further.
