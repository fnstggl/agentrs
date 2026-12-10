# Pre-registration: NEO practice extension: SkillWeaver's practice loop in a same-model SWM build (round 3b)

**Status: final.** Written and committed by the lead at about 05:40 UTC on 2026-12-10, before any paid call of this
extension. It is binding from that commit.

This extends `PREREG_neo_ab_dev.md`, which stays unchanged (sha `c4f916b3…`, amendment 1). Everything not stated
here follows that file:
- the partition `6498ad8f…`;
- the protocol and executor;
- the test-time rules and analysis;
- the guards;
- the total cap.

This is a separate document because the launcher hash-checks `PREREG_neo_ab_dev.md` and the main builds are running
under it. Editing that file would stop their 10:00 UTC resume. The extension's commands are hash-checked by hand:
1. Before each command, the lead records this file's sha256 in `results/p2_dev/neo_ab/logs/practice_prereg.sha256`.
2. The lead checks that the working copy equals the HEAD copy.

## 1. Question

Does SkillWeaver's practice loop make learned skills reach execute, and raise ds-flash success on `test_dev`, when
added to an otherwise identical same-model build?
- The loop is Team SW's port, `swm2/skills/sw_port`: OSU-NLP SkillWeaver (MIT, f2a63d6) plus CUAWright's input gate,
  slot filling and regression replay (MIT, 35dbcf3).
- The two builds differ only in practice. Builder and stream executor are ds-flash in both, so there is no
  stronger-model help.
- The motivation was recorded before this run:
  - the item-A resynth gave 9 skills at `admitted_L1` and 0 at L2;
  - 8 of the 9 lacked a natural other instance;
  - the NEO pilot builds, which had no practice, produced 0 skill candidates.

## 2. Build

`swm_flash_1x_practice`:
- builder ds-flash, stream executor ds-flash;
- learning budget 1x, identical to `swm_flash_1x`;
- plus `PRACTICE_BUDGET`, per learning-stream task:
  - 4 natural practice-pool episodes;
  - 1 re-attempt;
  - 2 SkillWeaver synthetic episodes;
  - a practice builder-token cap of 120,000.

Evidence classes (Team SW, `archaeology/P2_round3_sw.md`):
- Only `natural` instances from the practice pool, which is disjoint from `test_dev` and refused if it overlaps, count
  toward L2.
- `practice_judged` (synthetic) never counts.
- `reattempt_outcome` is diagnostic and feeds repair.

Admission thresholds, routing and `L2_MIN_INSTANCES` are unchanged.

## 3. Code

Snapshot `/home/user/swm_ext/p2_snapshots/neo_a2/r2_4a9c707ae729`:
- src tree `4a9c707ae729779d98c8a0f99622a7e0e2fbe833`;
- HEAD a31a0b3 plus this file;
- `swm2/skills` taken from HEAD.

Relative to `neo_a1` it adds Team SW's wiring and the public `bind_args`. Team SW checked that existing builds behave
identically.

## 4. Pilot (mechanics and cost; not evidence)

**Command:** `learn --build swm_flash_1x_practice --pilot --pilot-pool`, run id date `20261210q`, output
`results/p2_dev/neo_ab_practice_pilot/`, cap $1.50.
- It uses the 10 pilot learning tasks, with practice drawn from the full practice pool.
- It starts off-peak at 10:00 UTC or later.
- No test units are run in the pilot.

**Go to the full build only if all of these hold:**
- the build completes 10 of 10 tasks;
- at least 1 natural practice episode ran;
- 0 reserved or `test_dev` tasks were touched (the guards log this);
- every admitted record passes `verify_provenance`;
- the observed cost per learning task is at most $0.12.

If the cost per task is higher, the full build runs with `practice_synthetic` 0 instead. This is recorded as
amendment P1 before the full build runs.

The pilot's skill counts are reported, but they are not a go/no-go criterion.

## 5. Full build and tests

**Full build:** `learn --build swm_flash_1x_practice` over `learn` (100 tasks), cap $8.00.

**Test variants** (ds-flash executor, `test_dev`, 1 repetition), each with the per-variant cap of the main file:
- `swm_flash_1x_practice:all`;
- `swm_flash_1x_practice:kn+map`, which is `all` without skills.

They reuse the main file's shared baseline and its `swm_flash_1x:all` rows.

**Hypotheses** (CI95 by cluster bootstrap over tasks, as in the main file §7):

| | contrast | primary metric |
|---|---|---|
| HP1 (primary of this extension) | `swm_flash_1x_practice:all − swm_flash_1x:all` | success |
| HP2 | `swm_flash_1x_practice:all − none` | success |
| HP3 | `swm_flash_1x_practice:all − swm_flash_1x_practice:kn+map` (skills within the practice build) | success |

**Descriptive:**
- skills at L1, at L2 and trusted;
- natural L2 instances used;
- skill calls and skill actions at test;
- the practice cost split between executor and builder.

## 6. Order, caps and stopping

**Order:**
1. the pilot, at 10:00 UTC or later;
2. the full build, after the main file's two builds are complete or running;
3. the extension's two test variants, after the main file's test phase.

**Caps:** every command books to `p2neo_live_*` and counts against the main file's $25.00 total cap.
- If the cap stops an extension command, the extension is reported as incomplete.
- The main file's plan has priority.
- Estimates (Team SW, `practice_cost.py`, scaled to a ds-flash builder):
  - pilot about $0.5–0.8;
  - full build about $4–7 central;
  - tests $1.76 central.

**Stopping for cause:** as in the main file, plus any guard log showing a reserved or `test_dev` task touched by
practice. In that case the extension stops, and none of its results are reported as evidence.

## Amendment P2 (2026-12-10, about 10:29 UTC; committed before any paid call it covers)

1. **What happened.** The pilot (run id date `20261210q`, snapshot `neo_a2`) ended at 10:20:53 UTC with rc 1
   during its 4th learning task, after 3 complete tasks and $0.1772 (ledger rows of
   `p2neo_live_learn_swm-flash-1x-practice_20261210q*`).
   - Cause: a native-synthesis skill record took the model's JSON `name` while its code defined a differently named
     function. `Validator.gate` → `classify_literals` → `parse_function(code, rec.name)` raised `DialectError`, and
     the sw_port admission ladder, which runs outside the learner engine's tool-error wrapper, let it end the build.
   - The main builds are not affected: their native learner calls admission as a tool, and the engine turns a tool
     exception into an error shown to the learner (`swm2/learner/engine.py`).
   - Practice touched only practice-pool and learning-stream tasks: 0 `test_dev`, 0 reserved, all on the dev list.
   - The failed attempt's logs and rows are kept and reported. Its spend counts against the $25.00 total cap.
2. **Fix** (commit 7147da9; 3 regression tests; skills, map and NEO suites 227 passed):
   - synthesis names the record after the code's top-level function;
   - the gate turns a dialect error into the static gate's "dialect" rejection instead of raising;
   - the practice ladder logs a per-record `ladder_error` event and goes on.
   No admission criterion, evidence class, budget or guard changed.
3. **Code.** The pilot rerun and the full build use snapshot `/home/user/swm_ext/p2_snapshots/neo_a3/r2_5c9586a49701`
   (src tree `5c9586a49701781cd15f38931d966972d874fae8`). Relative to `neo_a2` its `src` differs only by the fix.
4. **Pilot rerun.** From scratch, not resumed (the failed attempt ran other code): run id date `20261210r`, output
   `results/p2_dev/neo_ab_practice_pilot2/`, cap $1.50, the same go/no-go as §4. The failed attempt's output stays in
   `results/p2_dev/neo_ab_practice_pilot/`.
5. Everything else in this file is unchanged.
