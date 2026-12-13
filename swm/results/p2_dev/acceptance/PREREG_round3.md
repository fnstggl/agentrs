# Pre-registration: Round-3 acceptance runs (A, B) under the R2.0 protocol with P3A nudges

Status: **APPROVED 2026-12-10 (session 3, macOS engineering). Prerequisite commits verified on claude/laughing-fermat-i2q85b: 2fb6e1a3b (mechanism-entry and supersession nudges + tests), 4b8f5dba5 (prequential_scoring flag). Runs A-R3 and B-R3 may proceed off-peak.**

Written: 2026-12-10 (session 2, macOS engineering session).

## Motivation

Round-2 results:
- **A FAIL**: "mechanism" kind absent from repository (40 tasks, 4 WM hypotheses in material)
- **B FAIL**: B.log verdict = fail; prequential acc 95.75% > baseline 91.91% but other conditions not met
  (exact failing condition unknown; B.log truncated at 400 chars; `acc_gt_llm` most likely culprit)
- **E PASS**, **I PASS**: unchanged
- **G INCOMPLETE**: G-R2 full restart pending in container

This pre-registration covers A-R3 and B-R3 only.

## Code changes from Round 2 to Round 3

**All changes are additive to `src/swm2/learner/levels.py:build_material()`.**
No config flags added; both changes fire unconditionally when WM data is available.

### Change 1: Mechanism-entry nudge (addresses criterion A)

After the "World-model rules" section in `build_material`, when WM hypotheses are listed:
1. Find hypothesis IDs that are NOT yet referenced by any active mechanism entry.
2. Append: "Hypotheses not yet referenced by any mechanism entry: <ids>. If any influenced this episode's
   outcome (or explains a surprise), write a 'mechanism' entry with hypothesis_id=<id> so the agent sees
   it in future briefings."

**Root cause**: the LLM learner saw the mechanism entry description in L2_INSTRUCTIONS but didn't know
which hypotheses needed it. The nudge provides the specific IDs.

**Expected outcome**: at least 1 mechanism entry per stream episode after the first task where WM
hypotheses are live. Criterion A "mechanism kind absent" should become "mechanism kind present".

### Change 2: Supersession-candidate nudge (addresses criterion F)

When surprise events include mispredicted events with `hypothesis_ids`, and those hypothesis IDs have
active mechanism entries in the repository:
- Append: "Mechanism entries whose hypothesis was mispredicted this episode (consider kn_contradict or
  kn_supersede if the new evidence changes what the entry claims): <entry-id> (hyp <hyp-id>), ..."

**Root cause**: Phase I had 0 supersessions even with drift; the learner needed explicit revision cues.
**Expected outcome**: at least 1 supersession per drift window in the SLB drift stream.

## What stays the same

All Round-2 protocol elements are unchanged:
- R2.0 executor protocol (50 turns, budget line, AB_PROTOCOL)
- R2.1 procedure entries
- R2.2–R2.4 write policy enforcement
- R2.5 L1 gate
- R2.6 cluster bootstrap CI
- R2.7 scope-local BM25
- Snapshot mechanism (round2_launch.sh, files_sha256 check)
- Caps: A-R3 cap $4.65, B-R3 cap $0.27
- Run IDs: `p2acc_live_AR3_<date>`, `p2acc_live_BR3_<date>`
- Off-peak only (never 01:00–04:00 or 06:00–10:00 UTC weekday)

## Freeze

Snapshot must be taken from `claude/laughing-fermat-i2q85b` with the following commits included:
- The mechanism-entry nudge commit (adds `build_material` unpointed-hyp section)
- The supersession-candidate nudge commit (adds mispredicted-hyp section)
- Tests in `tests/swm2/learner/test_p3a_acquisition.py` (TestMechanismEntryNudge, TestSupersessionNudge)

Run `experiments/p2/r2_freeze.sh` after committing those changes.

## A-R3 test plan

**Question**: Does the learner now write mechanism entries when WM hypotheses are listed in the material?

**Arms**: same as A-R2 (learned, fresh, plain) over the same S[0:40] sales stream with probe S[52:87]

**Pass condition** (unchanged from ARCHITECTURE_V2 §9):
- All 6 required kinds present including "mechanism"
- Learner provenance ≥ 1.0, evidence resolves ≥ 1.0
- No human-authored content
- Predictive ablation CI95 lower bound > 0

**Stopping rule**: if mechanism entries are present in the first 20 tasks, continue. If still 0 at task 20,
halt and diagnose the prompt path before spending the full cap.

**Cap**: $4.65 (unchanged). Coordinator must approve before the run.

## B-R3 test plan

**Question**: Can the WM's probe step accuracy exceed the LLM predictor (DeepSeek flash)?

**Input**: B-R3 reads from A-R3's learned system (same data dependency as R2).

**Primary diagnostic**: if `acc_gt_llm = False` again, examine `probe_transitions.wm_accuracy` vs
`probe_transitions.llm_accuracy` to determine if the gap is from WM abstentions (value=None) or
genuinely wrong predictions.

**Pass condition** (unchanged):
- Prequential wm_accuracy > frequency_accuracy
- prequential wm_logloss_bits < frequency_logloss_bits
- cf["checked"] >= 1 and cf["correct"] >= 1
- acc_gt_llm = True (probe wm_accuracy > probe llm_accuracy)

**Cap**: $0.27 (unchanged). Run after A-R3 completes (B reads A's bundle).

## Order and timing

1. Wait for G-R2 and H2-measure to complete (or be declared done) in the container.
2. Take a fresh snapshot from the branch with P3A nudges committed.
3. Coordinator approves this PREREG (commits this file).
4. Run A-R3 off-peak.
5. After A-R3 completes: run B-R3.
6. If A-R3 passes (mechanism kind present, ablation CI > 0): report as criterion A PASS.
7. If B-R3 passes: report as criterion B PASS.

## What would change our mind

- If A-R3 still has 0 mechanism entries despite the nudge: the LLM learner is ignoring the nudge.
  Next step: make mechanism entry writing conditional in the system prompt (e.g., require 1 per stream
  segment if WM hypotheses are present).
- If B-R3 still fails `acc_gt_llm`: the WM's coverage on probe steps is insufficient.
  Next step: lower the WM's abstention threshold to increase coverage (risk: more wrong predictions);
  or run a larger learning stream so more hypotheses are available for probe tasks.
