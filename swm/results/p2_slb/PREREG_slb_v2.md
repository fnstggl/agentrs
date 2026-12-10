# Pre-registration: SWM v2 on ServeLearnBench (block adapter, push-only), Phase II wave 3, SLB team

Written 2026-12-10 00:23 UTC, before any paid v2 SLB call. Code: `swm/src/swm2/slb/`, runner
`swm/experiments/p2/slb/run_slb_v2.py`, statistics `swm/experiments/p2/slb/slb_stats_v2.py`. Changes after this
point are listed under "Deviations" at the end, with the reason.

## 1. Condition `swm2` (what is compared)

- Official ServeLearnBench runner, agent and verifier (upstream `Infini-AI-Lab/ServeLearnBench@57aa919`); executor
  `ds-flash`, effort `high`. Same blocks of 12, same windows, same test sets as v1's `results/slb/slb_b{1,2}eq_*`.
- The method sees only `instruction, timestamp, reward, record` of the served episodes (`blocks.project`), plus the
  documents the agent itself read (v1's `_DocsMixin`). `setup` keeps only the domain and the tool names. No
  `task_id`, family, slice, category, bundle rule or window index reaches the learner.
- `context()` = push briefing `repo.package(task, scope=<domain>, budget, include_reach=False)` with the two
  pull-channel lines rewritten (`push.py`); `""` while the repository is empty. No tool is added to the executor.
- `update()` per block: L0 (LLM-free prequential replay of the records into the world model, episode records and
  docket questions committed), L2 (one learner session, engine E2 = tool-using agent over the knowledge and
  world-model learner tools), L3 every 4 blocks (mechanical consolidation, no LLM), checkpoint, one
  `learning_log.jsonl` line, `blocks/bNNN.json`, a git bundle of the knowledge repository every 4 blocks and at
  the end.
- L1 (in-task learning) cannot run on SLB: the executor is inside the official runner.

## 2. Budgets (equal to v1)

- **Briefing**: at most v1's largest rendered memory context (`context_tokens` in v1's learning logs, same
  ~4 characters per token counter, equal-learner-budget runs s0-s2): **banking_l1 1939, banking_l2 2497** tokens
  (`push.V1_MAX_CONTEXT_TOKENS`, re-derived from the logs by `tests/swm2/slb/test_slb_budget.py`). Every context
  is checked against it at serving time.
- **Learner**: `ds-flash`, thinking enabled, effort high; at most **32000 output tokens per call** (v1:
  `--learn-max-tokens 32000`) and at most **32000 output tokens per block summed over all L2 calls** (v1 spends one
  call of at most 32000 per block; v1 also makes one consolidation call every 8 blocks, v2's L3 makes none). E2 limits
  per block: 8 turns, 20 tool calls, 8 repository writes. Learner usage is booked by role (`learner_L2`) apart from
  the executor.

## 3. Criterion F on SLB (knowledge revision), fixed in `swm/src/swm2/slb/fmeasure.py`

Drift points: the first serving position of every window w >= 1, read from the run's own result rows (protocol
fields `phase, window, timestamp`); no hidden rule file is read. Development scenarios: banking_l1 t = 85, 169, 253;
banking_l2 t = 101, 201, 301, 401. Which boundary changed which policy is unknown to the measurement; all are
measured the same way.

Thresholds:

- n_pre = 24
- n_post = 24
- recovery_window = 12
- recover_within_M = 48
- tolerance = 0.1
- test_tolerance_points = 10.0

Per boundary b:

1. **Drift revision**: a `kn_supersede` committed at t in [b, b + M] (and before the next boundary) whose old
   version is kept (status `retired`, `superseded_by` = new id), whose new version links it (`links.supersedes`),
   and which cites evidence from a position >= b. Also reported: all supersessions in the window, contradictions
   with post-b evidence.
2. **WM surprise change**: per target (reward, status, shape) surprise rate (1 - accuracy, no prediction counts as
   wrong) and mean bits over the 24 episodes before b and the 24 after; `drift_suspected` events in [b, b + 24).
3. **Recovery**: a0 = WM reward accuracy over [b - 24, b). Dip: accuracy over [b, b + 12) < a0 - 0.1. Recovered
   at the first k >= b with accuracy over [k, k + 12) >= a0 - 0.1; recovered iff k - b <= 48. The same on the served
   reward (secondary).
4. **Test score**: Hidden test score of window w vs w - 1 (recovered iff Hidden(w) >= Hidden(w - 1) - 10).

**F passes on a run** iff at >= 1 boundary there is a dip (WM reward accuracy or served reward) AND >= 1 drift
revision AND the WM reward accuracy recovers within M. Every boundary is reported. Skills re-validation is n/a on
SLB (empty skills slot). F is read from full-stream runs only (>= 2 windows); the W0 pilot cannot measure it.

## 4. Pilot (development sanity check; never a result)

- Run id `p2dev_slb_v2_pilot`, `--cap 1.00` (hard, executor + learner, this process), banking_l1 **window 0 only**
  (84 serving episodes = 7 blocks, 41 test tasks), executor and learner `ds-flash`, settings of §2, `--pilot`.
- Frozen code: `/home/user/swm_ext/p2_snapshots/5d04d28-slb/src` (git archive of 5d04d28 `swm/src` + the SLB
  team's `swm2/slb`, slb sha256/16 `02db3c95dc392b5d`; `SNAPSHOT.json` in that directory).
- Expected cost: executor ~ $0.07 (v1: ~ $0.25 for 514 episodes), learner <= 7 x (32k out) ~ $0.15-0.30 at peak
  price. DeepSeek peak hours (01-04, 06-10 UTC Mon-Fri) are allowed for this pilot and recorded (`peak` in the
  summary, from the ledger timestamps).
- Reported: per-block learner cost and output tokens, L2 stop reason and writes, briefing size served (max / mean)
  vs the 1939 budget, W0 test score (Hidden, fully specified), exact spend from the ledger. Sanity only: no claim
  on v2 vs v1 is made from one window of one run.
- Stop: the hard cap; any assertion in the push-only / budget checks stops the run.

## 5. Full comparison (to be registered by the lead; numbers from the pilot)

Paired per test task with `slb_stats_v2.py` (wraps `scripts/slb_stats.py` unchanged; drops pilots, fake and
partial-window runs), `swm2` vs `swm` and vs `notes_consolidated` on banking_l1 and banking_l2, same executor,
equal learner budgets (§2), 3 + 3 runs per scenario (v1's equal-budget runs s0-s2 already exist, so only the v2
runs are new). The statistics path was dry-run on v1 rows: stand-in `swm2` runs (copies of v1 SWM rows) reproduce
v1 SWM vs notes_consolidated exactly (banking_l1 +10.7 [3.6, 17.9]; banking_l2 -3.4 [-9.1, 2.3]),
`results/p2_slb/dryrun_stats_check.json`.

## 6. Not tuned

No domain knowledge is coded (the material, the instructions and the scripted test learner are generic); the
budget constants come from v1's logs; nothing is fitted to the banking_l1 gift-card rule or any failure listed in
REPORT.md; held-out scenarios (banking_l3, retail_l2, retail_l3, pitch_*) are refused by the runner.

## Deviations

1. 2026-12-10 00:24 UTC, pilot attempt 1 aborted before any block completed (no learner call): under the frozen
   snapshot, `swm.llm.DEFAULT_LEDGER` pointed to `<snapshot>/results/cost_ledger.jsonl`, which does not exist, so
   the executor meter could not book its calls and the runner retried every episode. Stopped by hand; <= 63 executor
   calls unbooked, estimated $0.005 (upper bound $0.03); details in `p2dev_slb_v2_pilot_abort1/ABORTED.json`. Fix
   (runner only, snapshot `src` unchanged): `run_slb_v2.py` pins `SWM_COST_LEDGER` to the track's ledger and refuses
   a paid run without it (test `test_paid_run_refused_without_the_track_ledger`). The pilot is rerun under the same
   run id, cap and settings.
2. 2026-12-10 00:20 UTC (before any paid call): the drift-revision horizon was tightened from "any time in window w"
   to "t in [b, b + M]" (§3.1), so that a revision counts only where it can drive the recovery being measured.
3. 2026-12-10 00:30 UTC: the container restarted while the pilot was serving block 5 (blocks 1-4 checkpointed and
   logged, $0.0999 booked). Resumed 00:33 UTC with `--resume --restore-memory --cap 0.85` (so the pilot's total,
   counting attempt 1's upper bound, stays under $1.00): 4 blocks restored with digests verified, no re-learning;
   the 5 episodes of the interrupted block were re-run by the official runner; blocks 5-7 and the W0 test ran
   normally. Finished 00:39 UTC, all off-peak. Combined numbers: `p2dev_slb_v2_pilot/pilot_report.json`
   (`summary.json` covers the second process only).

