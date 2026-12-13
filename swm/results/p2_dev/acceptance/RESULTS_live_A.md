# Live acceptance A (autonomous knowledge acquisition) on AB dev -- results

- status: **fail** (thresholds as coded at 51b3429: `{"kinds_required": ["fact", "rule", "mechanism", "example", "question", "episode"], "kinds_blocked": ["skill"], "learner_provenance_share": 1.0, "evidence_resolves_share": 1.0, "ablation_ci95_lower_gt": 0.0}`)
- run id `p2acc_live_A_20261209`, model ds-flash (executor and learner, thinking off); spend $0.548622 (run cap $0.75); paid calls of the process that wrote the bundle 1194, of which in peak hours 0; stopped by guard: None
- ledger, all processes of this run id: 1194 calls, $0.548622, peak-hour calls 0, first 2026-12-09T23:53:00+00:00, last 2026-12-10T00:29:52+00:00; by purpose (calls, $): `{"act": [913, 0.327372], "learn_L1": [55, 0.079691], "learn_L2": [226, 0.14156]}`
- time window (UTC): ['2026-12-09T23:52:56+00:00', '2026-12-10T00:29:53+00:00']
- code snapshot: `/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606`
- label: live LLM run (dev environment)

| measure | value | threshold |
|---|---|---|
| tasks in stream | 40 | |
| entries by kind | {"episode": 40, "fact": 53, "mechanism": 2, "question": 46, "rule": 20, "example": 17} | each of ['fact', 'rule', 'mechanism', 'example', 'question', 'episode'] >= 1 |
| missing kinds | [] | none |
| learner provenance share | 1.0 | 1.0 |
| evidence refs resolving | 1.0 | 1.0 |
| non-learner authors | [] | none |
| predictive ablation on 336 unseen probe transitions: accuracy with / without repository hypotheses (4) | 0.9613 / 0.9613 | |
| with-without, paired bootstrap CI95 | +0.000 [+0.000, +0.000] | lower > 0 |
| stream success rate | 0.275 | (not a criterion) |

Episodes: 52 (stream + frozen probes); mean score stream 0.480, probes 0.651

Usage by role:

| system | executor $ | executor calls | learner L1 $ | L1 calls | learner L2 $ | L2 calls |
|---|---|---|---|---|---|---|
| A | 0.3274 | 913 | 0.0797 | 55 | 0.1416 | 226 |


## Reading

Model: ds-flash for executor and learner (same model both sides), thinking off. Code: frozen snapshot dd21e40;
thresholds unchanged.

**What this run shows.** Over 40 AB sales tasks, a live learner that saw only agent-visible material and scalar
feedback built a repository with every required kind: 53 facts, 20 rules, 2 mechanisms, 17 examples, 46 questions
and 40 episodes.
- Learner provenance is 1.0 and evidence refs resolve at 1.0.
- No non-learner author appears in the journal.
- L2 tool calls (ok/total):
  - kn_add 90/110
  - wm_test_hypothesis 103/105
  - wm_add_hypotheses 6/17
  - kn_confirm 8/10
  - kn_open_question 3/10
  - kn_contradict 2/3
  - kn_supersede 2/2
- L1 produced 55 chains, 17 of them with an accepted hypothesis.

**Why it fails.** The pre-registered predictive ablation is the only failing check.
- The repository carried only 4 world-model hypotheses: the 2 mechanisms plus rule payloads.
- On 336 unseen probe transitions, adding them changed no prediction. Accuracy was 0.9613 with and without them, and
  the paired CI95 is [0, 0, 0], so its lower bound is not > 0.

The repository's text (facts, rules, examples) reaches the executor through the briefing. The coded ablation does not
measure that channel.

**What it does not show.**
- That the repository helps task performance. That needs the task-score ablation below, which was not run.
- Learning across the stream: mean score was 0.485 on the first 20 tasks and 0.474 on the last 20, with 11/40
  successes (not a criterion).
- Anything beyond one domain and one seed.

**Note on authorship (knowledge-team fix adopted after this run).** The harness now also requires
`authorship_report(repo)["no_human_content"]`. On this run's bundle the check returns True, but only vacuously. The
frozen code predates per-writer git identities, so all 162 commits are `unattributed`. The criterion therefore still
rests on the journal authors, which are all `learner/*` or `learner/L0`.

**Task-score ablation: cost estimate only (not run; awaiting approval).**
- Design: the same unseen probe tasks, each run once with A's repository and once with an empty one. The learner is
  frozen (L2 and L3 off), the executor is the same, and the paired bootstrap is the same.
- Cost: only executor calls are paid. Live A measured $0.0063 per AB task off-peak (mean over 52 episodes; max
  $0.009).
- Probe pool: 35 sales dev tasks are unseen by A's repository (`S[52:87]`). H used 17 of them, but in its own copies.

| probes x conditions x repeats | off-peak | peak (2x) |
|---|---|---|
| 30 x 2 x 1 | ~$0.38 | ~$0.76 |
| 35 x 2 x 1 | ~$0.44 | ~$0.88 |
| 35 x 2 x 2 | ~$0.88 | ~$1.76 |

- Add about 20% headroom for long episodes.
- Power: E's paired score differences had an SD of 0.42. With n=35 the CI half-width is about +/-0.14, so only a
  large effect would be detectable. Repeats reduce executor noise.
