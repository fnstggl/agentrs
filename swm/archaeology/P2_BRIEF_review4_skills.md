# Brief: fourth independent review of the skills ladder, after the R2.8b redesign

Read `swm/archaeology/P2_BRIEF_COMMON.md` first. It binds you.

## History

Reviews 1–3 (`P2_review_skills.md`, `P2_review2_skills.md`, `P2_review3_skills.md`) each found loosenings that
admitted wrong skills. In review 3, two of them (R1, R2) sent a hidden extra post through the real execution path. The
lead concluded that analysing skill source syntactically is not sound, and redesigned the ladder around what the broker
observes and enforces (`swm/report/ARCHITECTURE_V2.md` §14 R2.8b). The skills team implemented it at commit 18aae9b
(`swm/src/swm2/skills/contract.py`, `readback.py`, `CHANGES.md` §9). That account is a claim for you to verify.

## Central question

**Can a skill admitted at execute ever cause a write that a correct skill for the same unit would not have caused?**

Attack the runtime effect contract itself, not just the static pre-filters, which are now acknowledged to be evadable.
Suggested angles:
- **Free contract fields accept any text.** Can a skill smuggle memorised instance data, or redirect an effect,
  through a free field? Is "free" assigned too generously?
- **Pinning.** Can an attacker get a parameter pinned to a harmful default? Can the unreachable branches that pinning
  admits ever become reachable?
- **Count bounds.** Are per-element bounds for list parameters exploitable, for example by duplicates or by extra
  elements?
- **"Looked up earlier in the run" fields.** Can a skill choose *which* earlier lookup to use and so change the
  target?
- **Counterfactual read-back.** Can a skill detect the counterfactual run and behave differently?
- **Broker bypass.** Is there any route by which a write does not pass through `EffectBroker` at use, for example
  another plugin path, a recovery path, or composites?
- **Composites.** Do component contracts compose soundly?
- **Plugin.** Are suspect transitions and the no-recovery rule enforced?

Also:
- Re-run every earlier candidate from reviews 1–3 in fresh libraries.
- Re-run the over-tightening controls, the honest hand-built skills (C1–C4, G8a, R11, C2, C2b). They are controls
  only; never call them learned.
- Report honest positives from the recorded smoke runs in mechanics mode and in production mode.

## Limits

- No paid calls.
- Write only `swm/archaeology/P2_review4_skills.md` and `swm/archaeology/raw/P2_review4_skills/`. Put clones,
  libraries and bundles under `out/` or `bundles/`.
- Do not edit `swm/src/`. Never commit, stash or check anything out.
- **Do not print benchmark task files.** Grep with `-l` or with counts, never with content, over
  `/home/user/swm_ext/AutomationBench/automationbench/domains/`. Review 3 accidentally printed lines of a task file,
  which may contain held-out tasks.
- AppWorld data stays out of the repository. Never touch held-out data.

## Reply

At most 500 words:
- a verdict: can an execute-admitted skill cause a write a correct skill would not (yes or no, with the mechanism);
- contract attack results;
- old candidates;
- controls;
- honest positives;
- blocking defects, with file:line.
