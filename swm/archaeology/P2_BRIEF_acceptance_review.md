# Brief: independent A–J acceptance review (gate before any benchmark campaign)

Read `swm/archaeology/P2_BRIEF_COMMON.md` first. Its rules bind you.

You are the independent verification team. The teams that built SWM v2 claim results against acceptance criteria A–J
(`swm/report/ARCHITECTURE_V2.md` §9; the pass rules there were fixed before the runs). Your job is to decide, for each
criterion, whether the evidence meets the pass rule. **Default to FAIL when evidence is missing.**

## Inputs

- Evidence bundles: `swm/results/p2_dev/acceptance/<criterion>/`.
- Pre-registrations: `PREREG_live_*.md` in that directory, plus any under `swm/results/p2_slb/` and
  `swm/archaeology/raw/P2_skills_impl/`.
- Code: `swm/src/swm2/`. Tests: `swm/tests/swm2/`.
- Team reports: `swm/archaeology/P2_*.md` and `swm/src/swm2/skills/CHANGES.md`. Treat them as claims to check, not as
  evidence.
- The cost ledger: `swm/results/cost_ledger.jsonl`. LLM calls are also recorded in each run's call log.

## Per criterion

1. **Evidence kind.** Did the claim come from an inspectable end-to-end run on a *real* development environment (AB dev,
   AppWorld train/dev, SLB dev scenarios)? Or only from the toy environment, fake LLMs or unit tests? Fake-LLM and
   toy-only evidence is "mechanics only" and cannot pass a criterion whose rule requires a real environment.
2. **Pre-registration.** Was the pass rule fixed before the run? Compare file timestamps and git history with the run's
   first ledger row. Was the analysis the pre-registered one? List every deviation.
3. **Trace.** Pick at least 3 concrete events per criterion and follow each from the trace to the code path and to the
   git commit in the run's knowledge repository. Archived repositories are `*.git.bundle`; clone them into your own
   `out/` directory. Examples of events: a surprise, a written entry, a superseded entry, a skill admission or skill
   call, a restart digest.
4. **Statistics.** Recompute every reported number from the raw episode files: means, paired differences, CIs. Use a
   paired bootstrap; `swm/scripts/slb_stats.py` shows the convention. Report disagreements.
5. **Integrity.** Look for each of these:
   - held-out data used anywhere (the reserved lists are in `P2_BRIEF_COMMON.md` and
     `swm/archaeology/raw/P2_env/`);
   - hand-authored knowledge or skills counted as learned: check git authors and `authorship_report`;
   - grader code or hidden simulator state reachable from the learner, executor or skills sandbox;
   - failed or crashed tasks silently dropped: compare the planned task list with the episode files;
   - mocked interactions reported as benchmark results;
   - a frontier model's work credited to a small model.
6. **Verdict:** PASS, FAIL or MECHANICS-ONLY, with one sentence of reasons and the file:line or path evidence.

Also check criterion J: does a single run exercise A–I together, and does each event resolve to code and commits?

## Limits

- Free only, except replays the bundle cannot answer without calls. Those need a spend cap of at most $0.50 under
  run_id `p2rev_acc_*`, and you must say why each call was needed.
- Write only `swm/archaeology/P2_acceptance_review.md` and `swm/archaeology/raw/P2_acceptance_review/`. Put clones,
  bundles and nested repositories under `.../out/`, which is git-ignored.
- Do not edit `swm/src/`, results or pre-registrations. Never touch held-out data.

## Reply

At most 600 words:
- an A–J verdict table, with the evidence kind for each criterion;
- integrity findings;
- the statistics you could not reproduce;
- what must happen before a campaign.
