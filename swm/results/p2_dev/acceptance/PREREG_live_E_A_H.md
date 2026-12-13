# Pre-registration: live acceptance runs E, A, H on AutomationBench dev (written 2026-12-09 23:53 UTC, before the first live call)

## Code freeze
- Snapshot: `/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606/`
  (`src/`, `experiments/p2/`, `archaeology/raw/P2_env/`). HEAD is `dd21e40` (later than 51b3429). There are no
  `src/` changes between 51b3429 and dd21e40.
- Working changes copied into the snapshot: `experiments/p2/acceptance.py` only. `working_diff_sha256` is
  `423b2e2a87278c48049a11fd06db6698c7ae9bc70e48464d14b30fb5434b1586`, and `tree.sha256` is in `SNAPSHOT.txt`.
- What the working changes do:
  - live LLM factory, with run ids `p2acc_live_<criterion>_<YYYYMMDD>`;
  - spend guards: a per-run cap and a cap over all `p2acc_live_*` run ids;
  - one task at a time, so a tripped guard stops the run;
  - E runs on and off interleaved per task;
  - `--probes`, `--offset` and `--from-root` options;
  - extra reported fields: the H paired CI, the E success-difference CI, the time window and the spend.
- `THRESHOLDS` is byte-identical to 51b3429; this was checked with `diff`. No metric is changed.
- Every process runs with `PYTHONPATH=<snapshot>/src`,
  `SWM_SRC=<snapshot>/src` and `SWM_COST_LEDGER=/home/user/agentrs/swm/results/cost_ledger.jsonl`, and in the AB venv.

## Model and conditions
- Executor and learner both use **ds-flash** (the same model on both sides), with thinking off, through `swm.llm.LLMClient`.
- System config is the harness's AB config: engine E4 (L1 on in-task, L2 agent engine, L3 every 10 tasks), max 20
  executor turns, 40 actions, an L2 budget of 6 turns / 12 tool calls / 6 writes, and a briefing of at most 1500 tokens.
- Feedback to the learner is scalar only (upstream `partial_credit` and `task_completed_correctly`).
- The skills slot is empty, as in all runs.

## Tasks
- AB development tasks only (`AB_DEV` plus amendment 1), domain `sales` (87 dev tasks).
- Order: sorted names, then `random.Random(0).shuffle`. Let `S` be that list.

| Criterion | Tasks |
|---|---|
| E | `S[0:30]`, 30 tasks; each task once with in-task learning ON and once OFF, interleaved per task, in two fresh systems. |
| A | stream `S[0:40]` (40 tasks, learning on), then 12 unseen probe tasks `S[40:52]` with the learner frozen (L0 only). |
| H | small repository = criterion A's final system, copied. Recall probes `S[52:57]` (5 tasks, retrieval only, no execution). Score probes `S[57:69]` (12 tasks), each run once with the small and once with the large repository (paired, learner frozen). Large = small + 2,722 synthetic distractor entries (`swm2.knowledge.synth.generate(seed=7)`, open questions excluded). |

`S[0:30]` contains 3 tasks that the smoke runs used in separate systems. They are fresh systems here.

## Primary metric and threshold (as coded in `THRESHOLDS`)

### E
- **Pass:** at least 1 causal-chain instance in the ON system. An instance is: a surprise or error trigger, then a
  hypothesis (accepted by L1, or proposed by the world model at that step), then an injected note, then a next
  action that differs from the failing call.
- **Secondary:**
  - ON−OFF mean partial-credit score, with a paired bootstrap CI95 over tasks (2000 resamples, seed 0);
  - the same for binary success.
- ARCHITECTURE §9 allows either a positive paired difference or counted and inspected instances. The coded
  threshold is the instance count.

### A
- **Pass requires all of:**
  - at least 1 entry of each kind: fact, rule, mechanism, example, question, episode (skill is blocked);
  - learner provenance on 100% of entries;
  - 100% of evidence refs resolve to logged transitions or feedback;
  - no non-learner author;
  - the predictive ablation's CI95 lower bound is above 0.
- The predictive ablation: on the probe transitions, accuracy of the frequency baseline plus the repository's
  hypothesis entries, minus the frequency baseline alone; per transition, paired bootstrap.
- Task-score ablation is not part of the coded A metric and is not run.

### H
- **Pass requires all of:**
  - the large repository has at least 2000 entries;
  - the largest briefing is at most 1500 tokens;
  - mean recall over the 5 recall probes is at least 0.8;
  - mean score with the large repository is at least the small repository's mean minus 0.05, over the 12 paired probes.
- Gold for recall is the non-episode entries the small repository serves for each probe. It is labelled before the
  distractors are added.
- The paired CI95 of large−small is reported.

## Budget and stopping rules
- Per-run caps (ledger spend per run id): E $0.90, A $0.75, H $0.35. Total cap over `p2acc_live_*` is $2.40
  (team allowance $2.50).
- A run stops when its guard trips. It is then analysed on the completed tasks or pairs and reported as truncated.
  There is no early stopping on results.
- Peak hours (01–04 UTC) are allowed if a run reaches them. Calls made in peak hours are counted and reported.
- If more than 20% of a run's episodes end with an API error, that run is reported as invalid.
- If a code bug blocks a run: stop it, report the bug, fix it without touching thresholds or metrics, and label the
  rerun "rerun" with the fix described.
- E and A run in parallel processes. H starts after A finishes.
