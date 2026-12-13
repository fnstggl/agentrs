# Pre-registration: live H, round 2 (H2), on AutomationBench dev app `hr`

Status: **approved with `PREREG_round2.md` (coordinator's review, about 02:30 UTC, 2026-12-10); not run.**
- Written 2026-12-10, about 01:45 UTC; updated about 02:50 UTC with the review's decisions.
- No paid call has been made for H2.
- It becomes binding when committed together with the frozen code snapshot (see "Freeze" in `PREREG_round2.md`).

## Why a round 2

- Live H (round 1) failed recall: 0.743 against a threshold of 0.8 (`RESULTS_live_H.md`). That number stands and
  is not re-scored.
- The diagnosis (`H/RECALL_DIAGNOSIS_live.md`) found the cause. BM25 statistics were computed over the whole
  repository, so 2,722 out-of-scope distractors changed IDF and the average document length inside `ab/sales`.
  Ten gold entries then fell below the catalog cut, outranked by other `ab/sales` entries.
- The fix computes the statistics over the entries eligible at the query scope (`swm2.knowledge`, 2026-12-10).
  Its effect so far:
  - toy-fake H recall goes from 0.6275 to 0.9418;
  - out-of-scope entries no longer change the in-scope ranking, by construction and by test.
- The H gold set is an acceptance label, so the fix was not tuned against it, and H2 needs a fresh one.
- Every sales dev task is used:
  - A used `S[0:52]`;
  - the A task-score ablation uses `S[52:87]`.
- H2 therefore runs on a different app.

## App and slices

- **App:** take the largest AB dev app other than sales, breaking ties alphabetically. AB_DEV counts are hr 84,
  marketing 84, finance 75, operations 66 and support 48, so the app is **`hr`** (84 dev tasks, scope `ab/hr`).
  This choice uses task counts only. No hr task content was opened to make it.
- **Task list:** `R` = the sorted hr dev task names, shuffled with `random.Random(0)`. This is the same rule that
  produced `S` for sales.

| slice | tasks | use |
|---|---|---|
| `R[0:40]` | 40 | learning stream, all levels on, as in A. Produces the **small** system. |
| `R[40:50]` | 10 | recall probes: retrieval only, no execution, $0 |
| `R[50:74]` | 24 | score probes: each runs 3 times with the small and 3 times with the large system, learner frozen, each repetition on its own copy |
| `R[74:84]` | 10 | not touched; kept in reserve |

## Gold labelling (before the measured run)

H2 runs as three separate commands. Each one writes its outputs and their sha256 to disk before the next starts.

1. **`learn`** (paid).
   - Runs the stream `R[0:40]` and freezes the small system.
   - Records the knowledge head and the content digest.
2. **`label`** ($0, no LLM).
   - For each recall probe, gold is the non-episode entries that the frozen small system serves in its push package
     at 1,500 tokens. This is the round-1 definition, kept for comparability.
   - `gold.json` and its hash are written and handed to the coordinator for commit.
   - No distractor exists yet, and no large-system code has run.
3. **`measure`** (paid only for the score probes).
   - Builds the large system and computes recall against the committed `gold.json`.
   - Runs the paired score probes.

## Distractors (large = small + D)

- **D1, comparability:** the 2,722 synthetic other-domain entries of round 1 (`synth.generate(seed=7)`, open
  questions excluded).
  - With scope statistics these cannot move the `ab/hr` ranking, except through the 5 global-scoped entries.
- **D2, the new part:** 300 in-scope distractors.
  - Generated `synth` entries re-scoped to `ab/hr` and its sub-scopes, with seed 11.
  - They use the synthetic vocabulary, not hr content, so the test asks whether the retriever keeps learned entries
    above plausible same-scope noise.
  - D2 is labelled as distractors before the run and is never gold.
- **Fixtures, not learner writes (coordinator's decision 1).** D1 and D2 are inserted through the repository API
  (`swm2.core.fixtures.fixture_transaction`), bypassing the learner write path.
  - The git author is `fixture:H`, and the entries keep their generated statuses. This keeps H2's difficulty the
    same as round 1's.
  - The small system, as learned, runs under the enforced write policy (`PREREG_round2.md`). The policy is
    suspended in memory for the fixture transaction only.
  - The authorship check counts the class `fixture` separately (`authorship_large`). Fixture content never counts
    as human or learned content.
  - Implementation: D1 is `synth.generate(seed=7)` without open questions. D2 is `round2.d2_entries(300)`: active
    claim entries (fact, rule, example, mechanism) without links, sampled with seed 11, ids prefixed `d2-`, scope
    paths re-rooted under `ab/hr`.
- **Secondary diagnostic only:** the conform variant, in which the same fixture is conformed to the policy
  (`conform_fixture`: an unsupported confirmed entry becomes a hypothesis, and a brief that names episode ids becomes
  episode-scoped). Its recall is reported beside the primary.

## Outcomes and pass rule (the round-1 thresholds, unchanged)

- The large repository has at least 2,000 entries.
- The largest briefing is at most 1,500 tokens.
- Mean recall over the 10 recall probes is at least 0.8, against the gold from step 2.
- Mean large-system score is at least the small-system score minus 0.05, over 24 tasks × 3 repetitions per arm. The
  cluster bootstrap CI95 of large − small (over tasks, repetitions averaged within a task) is reported.
- Secondary, $0, reported and not part of the verdict:
  - recall under the old whole-repository statistics (`bm25_stats="global"`) on the same gold;
  - recall split by D1 only, D2 only, and D1 + D2;
  - recall of the conform variant.

## Freeze, budget, hygiene

- **Code:** the round-2 snapshot (`PREREG_round2.md`, "Freeze"), which includes the scope-statistics change. The
  A-ablation snapshot (dd21e40) is not reused.
- **Commands:** `round2.py H2-learn`, `H2-label` and `H2-measure`, run through `round2_launch.sh`.
  - `label` refuses to overwrite `gold.json`.
  - `measure` refuses if `gold.json` differs from the hash recorded at labelling.
  - `H2-measure` starts once the coordinator has committed `gold.json`.
- **Model:** ds-flash for executor and learner, through `swm.llm.LLMClient`.
- **Ledger:** run id `p2acc_live_HR2_<date>`, pinned to `results/cost_ledger.jsonl`.
- **Cost:** 40 learning tasks plus 144 score executions under R2.0.
  - Central $1.90, upper $2.18 (`PREREG_round2.md`).
  - Cap **$2.51**, inside the round-2 total cap of $12.00.
  - Paid calls are off-peak only (not 01:00–04:00 or 06:00–10:00 UTC on weekdays).
- **Data hygiene:** AB dev `hr` tasks only. No held-out split is opened.
- **Choices left open in the draft, taken as proposed** (the review requested no change):
  - the app is hr;
  - D2 has 300 entries;
  - there is no second, retriever-independent gold set. The step-2 gold measures robustness to growth, not ranking
    quality, and that limitation is reported.
