# Pre-registration: item A, re-synthesis of unit skills from the AB pilot (P2_skills_diagnosis §4.7 A, §4.8)

Status: written 2026-12-09; updated 2026-12-10 04:20 UTC for the current ladder (lead release after the review-4
re-check, LEDGER 8ddbe2e). **Released**: committed before the first call. Nothing below may be changed after the run
starts. Any deviation is reported as a deviation; the deviations from the 2026-12-09 text are listed at the end.

## Command (exactly)
```
SN=/home/user/swm_ext/p2_snapshots/r3resynth_190f6728ca55
cd $SN
SWM_COST_LEDGER=/home/user/agentrs/swm/results/cost_ledger.jsonl PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
    timeout --signal=INT --kill-after=60 <seconds until 05:55 UTC> \
    /home/user/swm_ext/venvs/automationbench/bin/python -B \
    archaeology/raw/P2_skills_impl/resynth.py --run-id p2dev_skills_resynth_s0 --cap 1.00 --units 25 --repair \
    --retry-budget 32000
```
- Model: `ds-flash`, through `swm.llm.LLMClient`, with `run_id` `p2dev_skills_resynth_s0` and `run_cap_usd` 1.00.
  `GuardedLLM` also refuses any call whose worst-case cost would cross the cap. The ledger is pinned
  (`SWM_COST_LEDGER`) to the repository's `results/cost_ledger.jsonl`, so `ledger_spend`, the guard and the
  provenance check read the same file the client writes.
- Thinking stays at the provider default and `--budget` stays at 12000. The one change from the smoke is the retry
  budget, 32000 instead of 24000. The smoke's only failed unit used 21,935 reasoning tokens of a 24,000 budget.
- Off-peak: launched after 04:15 UTC and stopped by 05:55 UTC at the latest (`timeout`; peak starts at 06:00).
  A run stopped by the timeout is reported as stopped, with the units it reached; it is not resumed at peak.
- Code: a frozen snapshot of commit e805bbe (it contains the review-4 gap fixes, 37be35f; e805bbe differs from
  37be35f only in `PROVIDER_CAPS` of `swm/llm.py`), exported with `git archive` from the commit's trees, not from
  the working tree: `/home/user/swm_ext/p2_snapshots/r3resynth_190f6728ca55` (`src`, `tests`, `experiments/p2`,
  `archaeology/raw/P2_env`, `results/ab_pilot_swm_s0/trajectories`, `resynth.py`; read-only).
  - `SNAPSHOT.txt`: commit e805bbe6a99909e57c39902ade303ba7b78fa436; tree_src 190f6728ca555d57f08ee12697b62c33c1d5891b;
    tree_tests 4ab63f7b3f722db636bd6053aa0ba66ff6d7c545; resynth.py blob bd353c512af3910d88b3ae9f4a561535304b830c;
    `files.sha256` (273 files) sha256 827550e57cb24f62c3ed19cf552aef900d45de7d55cb569a264606a54585d982;
    after deviation 6 (resynth.py amended, blob 5797c51c285d7603c61fd898dd12fc036afd7720):
    ba54ed93eb522714126afc3bd4d73679add53caa707e3a83a178080f92c1dc07.
  - The manifest is committed with this file as `resynth_s0_snapshot_files.sha256`.
  - Tests on that code (the same `src`/`tests` trees as 37be35f except `PROVIDER_CAPS`): full `tests/swm2`, AB venv
    246 passed, 4 skipped, 0 failed; swm venv 177 passed, 10 skipped, 0 failed (`P2_skills_int/logs/review4_full_*`).
  - Run inside the snapshot (AB venv, `tests/swm2/skills`): 63 passed, 46 skipped, 1 collection error. The snapshot
    holds no smoke artefacts, cost-ledger copy or pilot memory: the data-dependent tests skip, and
    `test_swm2_skills_review3_regressions.py` fails at import because it reads the smoke library's code.
- Output: the run directory `archaeology/raw/P2_skills_impl/p2dev_skills_resynth_s0/` inside the snapshot (the only
  writable path there); copied unchanged into the repository after the run.

## Ladder in this code (current; replaces the 2026-12-09 description)
- Production mode: `SkillLibrary.open(out / "library", log)` without `allow_fake`. A record is admitted only through
  the fresh pipeline (`SkillsKit.synthesize` -> `propose` -> `admit`); `propose` verifies its provenance: the call is
  in the run's own call log `llm_calls.jsonl` (`LLMCallLog`, hash-chained: every line carries the hash of the
  previous one, `chain()` re-walks the file), the code is one of that call's outputs, and the call matches exactly
  one cost-ledger row whose top-level `response_sha256` equals the digest of the logged text and tool calls
  (`LedgerIndex.match`). This is the first run whose learned skills can be production-admissible.
- Static gate, including the `helpers` pre-filter (R2.8b ii).
- L1 and L2 as in the procedure below; after L1 and again over L1+L2: the runtime effect contract from the broker
  logs (with the review-4 fixes: observed fields bound to one lookup role and slot, list elements one-to-one), the
  parameter rule (pinning / perturbation holds) and the log-based plus counterfactual read-back rule. A write keeps
  route `execute` only if every write is confirmed by read-back and its contract fields are strictly bound.
- `resynth --revalidate` is disabled; a paid run's library is never mutated afterwards.

## Admission recomputation (added 2026-12-10)
The review-4 re-check (P2_review4_skills.md §8.5-8.6) asked for four further checker fixes (B: element index bound,
one shared index across list fields, seen-but-free values loose/unbound with case-folding, a run's own writes never
lookup sources). They are being made in the working tree while this run uses the snapshot. After the run, the
admission levels of this run's synthesised candidates are recomputed at $0 with the fixed checker: the same records
(same code, same verified provenance) proposed into a FRESH production library and admitted through the same
pipeline (no LLM call; repairs are not redone; the run's own library is not touched). BOTH results are reported:
the levels from the run as executed (snapshot code) and the levels under the fixed checker, per skill, with every
admission's evidence (level, route, L2 instances, contract summary). Hand-built controls are never counted.

## Inputs
- The 7 successful learn trajectories of `results/ab_pilot_swm_s0` (episodes 2, 3, 5, 6, 9, 11, 12), unchanged.
  - Discovery is LLM-free and deterministic. It finds 16 effect units, which give 13 distinct unit keys.
  - One unit is synthesised per key, so `--units 25` means all 13 keys.
- L2 instances come from all 36 pilot trajectories of development tasks.
  - A task name is checked with `ab.is_dev` before its file is opened.
  - No `AB_HO_ID` or `AB_HO_APPS` task is loaded.
- No new episodes are run. No grader is called. No simulator state is read in any decision.
  - The audit channel (harness diffs plus a verbatim reference re-execution) is written to `audit.jsonl`. It is
    analyst-only and never a gate.

## Procedure (fixed)
For each unit:
1. One synthesis call.
2. On truncation, one retry at 32000 tokens; if that also truncates, the call is logged as failed.
3. Static gate.
4. L1 on a fresh copy of the source instance: request equivalence, plus read-back probes where the service has them.
5. L2 on up to 3 other dev instances with the same unit key:
   - arguments are bound LLM-free from those traces' requests;
   - an instance whose bound arguments contain an id generated by an earlier write of that trace is skipped as
     not independent.
6. `admitted_L2` needs 2 or more passing other instances and no failing L2 case.
7. Candidates that fail S or L1 get repairs: at most 2 rounds × 2 draws, each draw a new version.
   - A repair never replaces an admitted version.
   - The third repair retires the skill.

## Primary metric
The number of distinct skills reaching `admitted_L1`, and the number reaching `admitted_L2`. Report the rejection
or hold reason for every other candidate at each stage: synthesis, gate, L1, holds, L2.

## Secondary metrics
- Truncation rate (`finish_reason == "length"` per call). Target: 0.
- Static-gate rejections and holds, by check class: dialect, names, effects, grounding, bodies, literals, composition.
- Audit agreement: `audit.agreement()` between the agent-visible verdict and the harness-consistency flag. Every
  disagreement is reported with its cause. This metric is never used to admit or reject.
- L2 coverage: how many admitted_L1 skills had fewer than 2 bindable other instances. These are the cases for the
  item-B proposer.
- Exact spend from the cost ledger for the `run_id`, plus calls per status.

## Success criterion (pre-registered, from §4.8)
Both conditions must hold:
- 3 or more unit-effect skills reach `admitted_L2`, each passing on 2 or more other dev instances.
- No `admitted_L1` skill fails a §4.6 probe. Re-run `tests/swm2/skills/` after the run; its probes do not depend on
  the new library.

Anything less is reported as a failure of the criterion, with the per-stage funnel. The criterion is not relaxed
after the fact.

## Expected cost
Observed in the smoke (`p2dev_skills_smoke`, off-peak; total $0.027395):
- a successful synthesis call: $0.0023–0.0029, which would be about $0.005 at peak;
- a truncated call plus its failed retry: $0.022.

Estimates for this run:

| truncation rate | 13 units, off-peak | 13 units, peak | repairs (up to 4 draws × ~6 failing skills) | total |
|---|---|---|---|---|
| 0% | ≈$0.04 | — | ≈$0.07–0.15 | ≈$0.1–0.2 |
| 50%, smoke rate, with a 32k retry (≈$0.03 per pair) | ≈$0.2 | ≈$0.4 | ≈$0.07–0.15 | ≈$0.3–0.6 |

The cap is $1.00. DeepSeek had about $1.58 left after the smoke.

## Known limits, stated before the run
- AB has no agent-visible GET endpoint for some write effects: Asana task tags, Intercom notes, Google Ads list
  membership. Those skills can only reach the request-equivalence level, so they route `advise` even at L2.
- Coarse signatures (for example `notify_slack_of_asana_task(channel_name, ...)` against a request that carries a
  channel id) cannot be bound LLM-free on other instances. They stay at `admitted_L1` unless item B, the LLM
  argument proposer (< $0.1), is run.
- L2 instances are other dev tasks with the same unit key, not re-instances of the source task (amendment §4.5.1).

## Deviations from the 2026-12-09 text (made before the run; lead release 2026-12-10)
1. Code: a frozen snapshot of e805bbe instead of "the working tree as of this file"; the 40-test count is replaced by
   the current full-suite counts above. The `sha256sum`/`git status` record is the snapshot's `SNAPSHOT.txt`,
   `files.sha256` and `working_status.txt`.
2. The command runs from the snapshot, with `SWM_COST_LEDGER` pinned, `PYTHONDONTWRITEBYTECODE=1`, and a `timeout`
   that stops it by 05:55 UTC (off-peak window); the arguments are unchanged.
3. The ladder description is the current one (R2.8b contract / parameter / read-back rules, review-4 fixes,
   production mode); the procedure steps and the success criterion are unchanged.
4. Added: the $0 recomputation of admission levels with the fixed checker; both results are reported.
5. Off-peak wording: launched 04:15-05:55 UTC (the 2026-12-09 text said outside 01-04 and 06-10 UTC).
6. **Attempt 1 aborted, resynth.py amended by one line (04:18 UTC).** Attempt 1 (launched 04:17:31 UTC) made ONE
   synthesis call ($0.003116, ledger run_id `p2dev_skills_resynth_s0`) and stopped: the production library refused
   the record ("fake-model call"). `GuardedLLM` kept the client in `.client`, but `llmlog.base_llm` unwraps only
   `.llm`, so the call was logged with origin "fake" and `llm_run_id` "" and could not match its ledger row. The
   fix adds `self.llm = client` to `GuardedLLM.__init__` (no other change; checked at $0: `origin_of` -> "live",
   `llm_run_id` -> the run id, and the attempt-1 call matches its ledger row once the run id is set). The snapshot's
   resynth.py is replaced by the amended file (the same change is in the repository working tree, for the lead to
   commit), the manifest is regenerated, and attempt 1's files are kept unchanged as
   `p2dev_skills_resynth_s0_attempt1_aborted/`. Attempt 2 uses the same command and run id. The cap of $1.00
   covers both attempts (the guard reads the ledger spend of the run id), and the reported spend includes
   attempt 1.
7. **Recorded after the run (not pre-registered): how the $0 recomputation proposed "the same records".**
   `archaeology/raw/P2_skills_int/recompute_admission.py` replays the run's own pipeline (synthesize -> admit ->
   repair) into a fresh production library, with each LLM call answered from the run's logged call whose purpose,
   learner run and message digest equal the new request (no model call; every record keeps its original call ids
   and is verified against the cost ledger). Repair prompts quote failure evidence, and for
   `send_gmail_message` that evidence contains the id the AB environment generates for a sent message, which
   differs on every run. So 1 of the 50 calls (`llm-cda9611f76a381a4`, the repair that produced
   `s-send-gmail-message-v2`) was matched modulo 16-hex-digit ids (`masked_sha`; listed in the summary's
   `replayed_modulo_generated_ids`), and 49 by exact digest. Without that fallback the record cannot be re-proposed
   at $0, and the recomputation reports `send_gmail_message` as a candidate for that reason alone.
