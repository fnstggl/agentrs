# PREREG — SWM3 follow-up D3 (tests of the D2 diagnosis)

Registered 2026-12-12 ~06:20 UTC, before any paid probe of run id `p3x_dev_d3probe_20261212`. Code: branch
`swm3/d3` = the D2 snapshot (2b1a328f1) + three changes only: (1) controller option `gate_is_relevance` (a satisfied
gate no longer sets relevance to 1.0 for knowledge items), (2) controller option `preamble_tokens` (head of
`control/principles.md` shown at task start), (3) per-arm config overrides in the runner. Not yet repaired for audit
round 2. Development data; executor ds-flash; same probes, seed, repetitions and frozen pristine-copy protocol as D2.

Background (results/swm3/dev2/RESULTS.md and the $0 diagnosis of its saved logs): the store learned in D2 (`r2sys`)
gave no gain (r2 0.734 vs fresh2 0.786, plain 0.733, notes 0.826, earlier store 0.823). The diagnosis found that
74% of the items injected in r2 were selected only because a generic gate fired ("a mailbox / Drive list
succeeded"), that five family-specific trigger procedures fired through a second channel in nearly every episode,
that almost nothing from the store was shown at task start, and that the notes baseline's gain comes from ~18
generic statements shown at turn 0.

`principles.md` (this directory) was produced before registration by ONE ds-flash call
(`experiments/swm3/distill.py`, $0.002) over the 154 active learner entries of the unchanged `r2sys` store: 12
proposed, 9 kept by the deterministic filter (each cites entries from >= 3 task families; no instance data). It is
used exactly as produced; no probe was run with it before registration.

## Arms (all on the D2 store, no new learning; 35 tasks x 2 reps; cap $2.60, estimate $2.2)
- `nr`   R2, store present, nothing served (`control.serve=false`, procedure plugin off).
- `r2g`  R2 with the gate fix and the procedure plugin off.
- `r2gp` r2g + the principles preamble (600-token limit; the file is ~340 tokens).
- `pre`  preamble only: no items, no lookup tool, procedure plugin off.
Reference arms from D2, same units (not interleaved in time): plain, notes, fresh2, r2, r1ctl.

## Hypotheses (score difference, cluster bootstrap over tasks, CI95; SUPPORTED = lower bound > 0)
- H1 the store as served in D2 was harmful: nr − r2 > 0.
- H2 the gate fix removes the harm: r2g − r2 > 0.
- H3 generic principles at task start carry the gain: r2gp − r2g > 0 and pre − plain > 0.
- H4 the repaired learned arm beats the baselines: r2gp − fresh2 > 0 and r2gp − plain > 0.
- H5 (descriptive) r2gp − notes and pre − notes, with CIs.
NOT SUPPORTED = CI includes 0 with a point estimate < +0.05; otherwise INCONCLUSIVE. Secondary: items and tokens
injected per episode by kind (from the per-episode controller summary, not the cumulative log), api_search,
errors, prompt tokens, cost.
Decision rule: if H4 is SUPPORTED on both comparisons, the next step is a fresh learning run with these serving
settings and a revised learner (so that the principles are learned online, not distilled post hoc) before any
larger evaluation. Otherwise continue diagnosis; no scaling. No rerun of this design after seeing results.

## Amendment 1 (2026-12-12 ~07:00 UTC, after a first look at arm means) — 79 infrastructure failures; rerun of those units
A network outage on the host (DNS resolution failed for several minutes; the same outage ended a concurrent agent
session) hit the probe run: 79 of 280 episodes ended with `stopped = error` and the final message "LLM call failed
after 5 attempts: ... Name or service not known" (75) or "IncompleteRead" (4); the median such episode took 0
actions. They are spread evenly over the arms (nr 20, pre 20, r2g 19, r2gp 20). My runner recorded them as scored
attempts (score from an unfinished episode), which depressed every arm to 0.55–0.60; I saw those arm means and
paired differences before noticing the cause, so this amendment is written with that knowledge. The exclusion
criterion is mechanical and outcome-independent: an episode whose trace has `stopped == "error"` is an
infrastructure failure. Such rows are relabelled `infra_error`, kept in the rows files, never counted, and their
units are re-run with the same code (the runner now labels them itself). The D2 runs had no such episodes (all 420
ended `final`). Everything else in the registration stands.
