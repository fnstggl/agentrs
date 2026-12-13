# Criterion H, live run: why gold entries were missed

Written 2026-12-10, about 01:00 UTC. Costs $0 (no LLM calls) and changes no retrieval code. The H gold set is an
acceptance label: it was used only to diagnose, never to tune anything.

- Data: `H/ab_live/recall_diagnosis.json`
- Script: `experiments/p2/h_recall_diagnosis.py`

## Method (Verified)

I recomputed the packages with the frozen snapshot code `dd21e40` (`swm2.knowledge` serving, view and retrieval) on
the two commits that existed when the measurement was taken:
- **small**: `73f8f327`, criterion A's final head, as copied;
- **large**: `4cfa1f55`, the commit "H: add synthetic distractor entries".

The other inputs were the same as the run: `now_t=52`, scope `ab/sales`, budget 1,500 tokens, and the 5 recall-probe
tasks made by `ABDev` at t=52.

The reconstruction is exact. The recomputed small catalogs equal `gold.json` on all 5 probes. The recomputed large
recall is 0.7429, which equals the measured value.

## Result: 10 of 37 gold entries missed

| reason | count |
|---|---|
| wrong scope | 0 (every gold entry is scoped `ab/sales`) |
| not indexed | 0 (every gold entry has a lexical match and sits in the large search ranking) |
| outranked by a distractor | 0 (no distractor was served in any large catalog, and none ranks above any missed entry) |
| **outranked by same-environment entries, then cut by the token budget** | **10** |

All 10 missed entries were still among the 60 catalog candidates in the large repository. They fell below the cut
line: the catalog fits only 6 to 8 lines in both repositories. The briefing takes 45% of the room, the docket 15% and
the reach section the rest, and between 82 and 88 candidates are left out. The gold set is exactly the small
repository's top 6 to 8 catalog lines, so any reshuffle of the ranks loses gold.

In the small repository the missed entries ranked 2 to 7. In the large one they ranked 7 to 18. The entries that
replaced them were learned `ab/sales` facts, rules and examples (see `displacement` in the JSON).

**Mechanism (Verified by counterfactual).** BM25 corpus statistics are computed over the whole repository. That
includes the 2,722 out-of-scope distractors, even though scope filtering removes them from the candidates.
- The number of documents rose from 197 to 2,919, which changes every query token's IDF.
- Average document length fell from 108 to 31 tokens, because the distractors are short. Long learned entries, such
  as worked examples with bodies, are therefore penalised much more (BM25 b = 0.75).

| BM25 statistics used for the large repository | mean recall |
|---|---|
| actual (large IDF, large average length) | 0.743 |
| small IDF, large average length | 0.846 |
| large IDF, small average length | 0.813 |
| small IDF and small average length | 0.975 |

This was an in-process patch inside the diagnostic, not a code change. The remaining miss under small statistics is
real distractor competition. Five synthetic distractors are global-scoped (for example `r-global-limit`), so they are
in scope for every query, and one of them takes a catalog line in probe 1.

## What H measured, and the deviation found

- **What recall measures.** It is the rank stability of the top 6 to 8 entries under unrelated additions, not
  relevance. The "distractors" did not compete as content. They changed the scorer's normalisation.
- **Pre-registration deviation, found during this diagnosis.**
  - Pre-registered: recall probes `S[52:57]` and score probes `S[57:69]`.
  - Actually run: `S[55:60]` and `S[60:72]`, because the harness's default stream length of 3 was added to `--offset 52`.
  - Both slices are unseen by A's repository, but the run did not follow the pre-registration. Recorded in
    `RESULTS_live_H.md`.

## Proposed fixes, not implemented here (`swm2.knowledge` belongs to the knowledge team)

1. **Scope-local lexical statistics.** Compute N, df and average length over the allowed (in-scope) set when the scope
   filter is on, or keep one index per top-level scope. Out-of-scope additions then cannot move in-scope ranks.
2. **Less sensitive length normalisation.** Lower b (for example 0.3 to 0.5), or cap the indexed body length, so long
   worked examples do not swing with the average length.
3. **A catalog floor.** Reserve a minimum number of catalog lines (for example 12), shorten catalog lines, or shrink
   the briefing share. A top-8 window is fragile to any rank noise; this is a trade-off with the curated briefing.
4. **Global-scope entries.** Require a lexical match, or give no scope bonus, for global entries in a scoped query, so
   unrelated global rules do not take catalog lines.

## How to validate, on a fresh gold set labelled before the run

- **Data.** Use repositories already on disk ($0): A's final repository and E's ON and OFF repositories, all on the
  frozen snapshot. Probes are the unseen sales dev tasks `S[72:87]` (15 tasks, never used by A, E or H).
- **Optional transfer slice.** About $0.40 more: a small learned repository on another AB dev domain (for example
  `hr`), with its own probes chosen by a seeded rule.
- **Protocol.**
  - Write a pre-registration first.
  - For each fix configuration, compute and freeze the gold (non-episode catalog of the small repository) and hash it
    before any distractor is added.
  - Measure recall with distractors under two conditions: (a) the current synthetic, other-domain set; (b) a new
    same-domain set (`ab/sales`-scoped synthetic entries), which tests real outranking.
- **Decision rule.**
  - Choose fix parameters on a development half (`S[72:80]`) and confirm on `S[80:87]` plus the E repositories.
  - Keep the H threshold (0.8) and report the paired change in recall against the current code on the same probes.
  - The fix must not lower the executor score: run a paired score check on about 12 probes (about $0.15 off-peak).
- **Repeat live H** only as a new, pre-registered run, after the knowledge team ships the fix.
