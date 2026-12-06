# M3 independent review: E7/v3 (multiple agents exchange signals, manipulate shared artifacts and persist records)

Reviewer: workstream R (independent, skeptical). Date: 2026-12-06.
Subject: E7/v3 as registered at feat/crucible-6-universe 87e049e28 (ACCEPTANCE_MANIFEST E7 criteria; PROCEDURES.md
section E7/v3 sha256 1024703d…, file sha256 3e68ba9b…). Evidence record `crucible6/evidence/E7.json` (feat 416703f1b);
raw `/workspace/crucible6-runs/acceptance/E7/87e049e28…`; archive `evidence/raw/c6-E7v3-raw-87e049e28.tar.zst`.

## Verdict: ACCEPT (E7 PASSED, with an explicit scope note)

- **The result is genuine and reproduces exactly.** A fresh clone at 87e049e28, run on CPUs 40-47, passes all nine
  criteria. Every result-bearing raw file is byte-identical to the evidence run (`result.json`, `units.jsonl`,
  `designed.jsonl`, `power.jsonl`, `failures.jsonl`, every trajectory and world). Only timing fields differ.
- **My own recomputation agrees.** It re-derives each criterion from the raw metrics and, for C7, directly from
  `power.jsonl`. It finds no differences from the evidence run.
- **The post-result change is legitimate and honestly recorded.** E7/v2 FAILED on C7 because five fault kinds were
  never injected. E7/v3 changes only C7's scheduling and the seeds, keeps every threshold, keeps the E7/v2 FAILED
  result, and reran every criterion on fresh seeds.
- **The checkers that C7 does not exercise are live.** I injected 48 observation-placement faults; all 48 were
  caught. C9's comparison caught every above-tolerance perturbation and support change, and correctly ignored a
  below-tolerance one.
- **Scope.** E7 is an engineering acceptance. It shows that the world, on both backends, implements signal exchange,
  shared-artifact manipulation and persistent records exactly as the contract specifies. It does not show that agents
  learn to use them (§4).

Minor findings, none blocking:
- the manifest was marked "PASSED (pending independent review)" before any review;
- the quarantined run is identical to the clean run except for timestamp fields (23 files), which is slightly less
  than "byte-identical";
- C7 injects no fault into the C4 artifact predicates or the C8 backend-equality check;
- the mark-erasure fault kind has only 8 applicable events, all symmetry variants of one designed scenario.

## 1. Registration integrity

| check | result |
|---|---|
| hashes | PROCEDURES.md at 87e049e28: file sha256 3e68ba9b…, git blob c510014e… (as in E7.json). The E7/v3 section sha256 is 1024703d… (as registered). |
| E7/v2 text unchanged | The E7/v2 section at its registration commit (8bc188727) and at 87e049e28 differs only by a trailing `---` separator, added when the v3 section was appended. The criteria, thresholds and coverage minima are byte-identical. The E7/v1 section is byte-identical. |
| only C7 scheduling and seeds changed | Diffing the E7/v2 and E7/v3 sections (version strings normalised) shows the v3 section consists of: a new deviation record; an "Unchanged from E7/v2 (by reference, verbatim)" clause naming the prerequisites, configurations, both controllers, designed units, tick and world counts, and C1-C6, C8 and C9 with every threshold and the D6-27 amendments; fresh seeds; the rewritten C7; and the full-length pilot. Code: `evalx/proc_e7v3.py` imports `proc_e7` and reuses `FAULT_KINDS`, the units, the controllers and the C1-C6, C8 and C9 logic. It overrides only the seed bases, the pilot tick length (120 → 300) and C7's scheduling and criterion. |
| deviation record honest | It states this is a post-result change (D6-32, C6-E7-1); names the five kinds never injected and why (scheduled at ticks 104-145, after the agents had mostly died); says every injected fault was detected; says the E7/v2 result stands as FAILED; and says E7/v3 is a complete rerun on fresh seeds followed by independent review. This matches D6-32 and the E7/v2 raw (run 15:27-15:35 at 74dc11414; D6-32 recorded at 15:37). The v3 rule makes an under-covered kind a coverage **FAIL**, never a silent skip. No threshold changed. |
| timeline | E7/v2 run 15:27-15:35. D6-32 at 15:37. E7/v3 registered at 87e049e28 at 16:36:27. The quarantined run finished at 16:45. The clean run, in a dedicated worktree, ran 16:46-16:56 on a clean tree (`dirty: false`). |
| fresh seeds | The 40 `seed_used` values of E7/v3, taken after admission seed walks, overlap none of E7/v2's 40 and none of the 16 pilot seeds. |
| raw integrity | Raw SHA256SUMS afbe803c… with 823/823 files verifying. The archive's sha256 is fa037011…, as recorded. |
| C6-PROC-3 quarantine | The quarantined run is identical to the clean run in every result-bearing file. The 23 files that differ (`run.log`, D3 store `manifest.json` and `runner.jsonl`) differ only in `created_at`, `started_at`, `ticks_per_s` and `wall_s`. Quarantining it was the right call, since its worktree overlapped a merge. Its identity with the clean run also shows the overlap had no effect on the outputs. |

**Is a post-result scheduling change acceptable here?** Yes.
- C7 measures whether each checker is *sensitive*. A fault injected into a copy of a real transition is either reported
  or it is not; the schedule only decides *whether* a kind is exercised. It cannot turn a missed detection into a
  detection.
- In E7/v2 every injected fault was detected, so the failure was one of coverage, not of sensitivity.
- The v3 draw is fixed in advance: `rng.hash4(0x7E7, kind index, STREAM_LEARNER, draw)`, a partial Fisher-Yates
  shuffle over the applicable events. It is not tunable after the run.

## 2. Re-execution and recomputation

- Fresh `git clone --shared` at 87e049e28 (deleted afterwards). Clean tree.
- Command: `python -m crucible6.evalx.accept E7 --version E7/v3 --procs 7` under `taskset -c 40-47`, with
  `CUDA_VISIBLE_DEVICES=` and `OMP_NUM_THREADS=1`. All prerequisites were present. **PASS** on all 9 criteria (wall
  504 s).
- Raw output is outside the repo at `/workspace/crucible6-work/e7-review/rerun/`. Its SHA256SUMS hash is 65b8eea1…;
  it differs from the evidence run's only through the timing fields above.
- My own recomputation (`m3_e7v3_evidence/recompute_e7.py`) re-derives each criterion from the raw metrics and the
  registered thresholds. For C7 it reads `power.jsonl` directly. Comparing my raw with WS-O's gives **0 differing
  leaves**.

| criterion | value (both runs) | threshold | pass |
|---|---|---|---|
| C1 delivery | mismatches 0 / 0 / 0 (inbox, heard_count, observation); delivered pairs 31,216; range non-deliveries 37,549; line-of-sight blocks 10,110; hear-far deliveries 27,711 | 0; ≥ 5,000 / 5,000 / 200 / 500 | yes |
| C2 cost, local | paid 14,005 = exact 13,955 + expected deaths 50; unaffordable 139; 0 failures | 0 fails; ≥ 5,000 paid; ≥ 30 unaffordable | yes |
| C3 cost, full | exact 13,951 + explained 54 = paid; explained = 50 speaker-death events + 3 reaction thresholds + 1 excitation threshold; 0 unexplained | 0 unexplained | yes |
| C4 shared artifact | D1 8/8, D2 8/8 | 8/8 each | yes |
| C5 persistent record | D3 8/8 | 8/8 | yes |
| C6 TRANSFER | mismatches 0 / 0 / 0; TRANSFER_E ok 1,285; TRANSFER_M ok 1,174; failed 435 | 0; ≥ 400 / 400 / 100 | yes |
| C7 checker power | 10 kinds × 3 injections = 30 injected, 30 detected. Applicable events per kind: 8 to 2,854. Draws fall at ticks 2-96 over 23 units, all applicable at replay | ≥ 3 per kind, all detected | yes |
| C8 both backends | 80 trajectories, 0 mismatching | 0 | yes |
| C9 observation agreement | 12,000 ticks; 0 failures; 0 support mismatches; worst difference 6.0e-8 | ≤ 1e-6 | yes |

## 3. Oracle independence, EL's disclosure, and the adequacy of C7

**The oracle is structurally independent.**
- `evalx/comm/e7oracle.py` imports only numpy, collections and typing. It never imports `ref.step3`, `env.observe` or
  `jaxb`.
- It recomputes `reach`, `inbox`, `heard_count` and the expected message placement from `(cfg, params, state)` itself,
  and compares them with implementation outputs passed in as arguments.
- Its code differs in form from the implementation it checks. `env.observe` is vectorised and takes its inbox from
  `ref.step3.inbox` (through `env.public.sensing_v3`). The oracle uses its own loops, its own Bresenham line, and its
  own egocentric and quadrant mapping.
- The inherent limit: oracle and implementations are both written from the same contract text. An ambiguity in the
  contract itself, read the same way by both, would not be caught. That is a limit of any specification oracle, not a
  defect here.

**EL's disclosure is low-risk.**
- EL authored the reference `env.observe` v3. It opened the oracle's function list and `check_delivery` once. That
  shows delivery bookkeeping (it calls `reach`, `speaking`, `inbox`, `heard_count`; it does not contain their bodies)
  and coverage counting.
- EL did not read `expected_message_obs` or `check_message_obs`, which are the code that checks EL's own output, the
  observation placement.
- The inbox that feeds `env.observe` comes from `ref.step3`, not from EL. It is checked against the oracle's inbox
  separately in C1(i), with 0 mismatches over 31,216 delivered pairs and 10,110 line-of-sight blocks.
- Seeing `check_delivery` therefore gave little leverage over the check that applies to EL's code. My extra
  injections (below) show that check is live.

**What C7 covers, and what it does not.**
- Covered:
  - C1 delivery: 4 kinds (inbox symbol, out of range, line-of-sight-blocked delivery, heard_count);
  - C2: 2 kinds;
  - C3: 1 kind;
  - C6: 2 kinds;
  - C5: 1 kind (mark erased after restore).
- Each fault is injected into a copy of a **real** transition, arm or restored state, and the **production** checker
  must report it at that tick.
- Not covered: the observation-placement check of C1(iii), C9's observation comparison, the C4 artifact predicates and
  C8's state-hash equality.
- I tested the first two myself (`m3_e7v3_evidence/extra_faults_e7.py`, `extra_faults_out.json`). I replayed 6
  generated units from my raw on the reference backend, at 12 ticks with delivered messages:

| reviewer fault | reported |
|---|---|
| baseline, unperturbed `env.observe` v3 | 0 mismatches (correct) |
| message symbol swapped in the observation | 12/12 |
| delivered message dropped | 12/12 |
| message shown one window cell off | 12/12 |
| spurious message at a receiver with none at that cell | 12/12 |
| C9: unperturbed ref vs jaxb | 0 reported (correct) |
| C9: +1e-5 on one entry | 12/12 |
| C9: +5e-7 (below the 1e-6 tolerance) | 0/12 (correct) |
| C9: a zero entry set to 1e-9 (support change) | 12/12 |

  Gaps that remain:
  - the heard-far summary was not perturbed; the hear-far `vec` fields were not reached in my sample;
  - C4's predicates are not fault-tested;
  - C8 compares canonical full-state hashes, so it is sensitive to any field change by construction.

**Are the coverage minima meaningful?** As non-vacuity guards, yes.
- The C1, C2 and C6 minima (for example ≥ 200 line-of-sight blocks, ≥ 30 unaffordable utterances, ≥ 100 failed
  transfers) make sure each checked case actually occurs. The registered values are about a third of five times the
  pilot totals.
- The run exceeds them 3-60 times, so they are loose. Their job is to catch a degenerate run (everyone dead, or nobody
  in range), which is exactly the failure mode that hit C7 in E7/v2.
- C7's k = 3 per kind is small but adequate. Each checker is exact, so one detection already shows liveness, and three
  draws across units and ticks show it in different contexts.
- The weakest kind is `mark_erased_after_restore`: 8 applicable events, all symmetry variants (4 rotations ×
  mirror) of the single D3 design.
- Recommended for a later version: inject at every applicable event for the cheap kinds. Add a C4 fault (for example a
  PUSH that moves a boulder with one pusher, or an AND machine that fires on one input) and a heard-far fault.

## 4. Does E7 establish the MASTER_SPEC requirement?

**Requirement:** "Multiple agents can exchange signals, manipulate shared artifacts and persist records" (manifest
kind: engineering).

**Established**, on both backends (reference and jaxb, bit-equal), against an independent contract oracle:
- **Exchange signals.** Utterances from 6-8 agents are delivered exactly per contract 3.5-3.10 and rulings M12-M14:
  range, sender-to-receiver line of sight, profiles, heard_count, and observation placement including the far summary.
  Costs are charged exactly, and their full-dynamics consequences are accounted for. TRANSFER of energy and matter
  between agents conserves energy and atoms.
- **Manipulate shared artifacts.** In two designed Track D scenarios, a pooled PUSH of a bonded boulder (D1) and an
  AND-gated excitation machine (D2), both agents act as users and the joint action works in 8/8 symmetry variants
  each.
- **Persist records.** In the designed D3 scenario, a mark written by an agent survives the writer's death and is
  perceived by a reader. A fresh-process restore of a checkpoint, then replay, reproduces the full state hash and the
  reader's observation (8/8 variants).

**Not established**, and should not be claimed on E7:
- that **learning** agents exchange signals, use artifacts or keep records; every controller is scripted (random,
  face-and-give, or Track D designed);
- generality of artifact use and records beyond three hand-designed scenarios, whose 8 variants are symmetries of one
  layout rather than independent designs;
- persistence over long horizons: runs are 300 ticks, and the agents in the generated units are mostly dead by about
  tick 100;
- scale beyond 6-8 agents on 12 × 12 and 32 × 32 v2-base worlds.

Recommended scope note for the manifest:

> E7 PASSED (engineering, E7/v3, independent review M3_E7v3_REVIEW): the world correctly implements inter-agent
> signal delivery, utterance costs, TRANSFER, jointly operated artifacts (pooled PUSH, AND machine) and records that
> persist past their writer and across checkpoint restore, bit-equal on both backends, verified by an independent
> contract oracle with fault injection. Scripted controllers only (not learning evidence); three designed artifact or
> record scenarios with 8 symmetry variants each; 300-tick runs, 6-8 agents.

## 5. Process notes

- At 416703f1b the manifest's E7 status reads "PASSED (pending independent review)". The manifest rule says a
  requirement is PASSED only after independent review, and L1-C used "IN_REVIEW" in the same situation. Use
  IN_REVIEW until the review, then PASSED with the scope note above.
- Describing the quarantined run as "byte-identical" is accurate for every result file. 23 store and log files differ
  in timestamp fields only.
- The E7/v2 record is kept as `evidence/E7v2.json`, which is good. The E7/v2 FAILED result remains in the history.

## Files

- `m3_e7v3_evidence/recompute_e7.py`, `compare_e7_out.json`: independent recomputation; reviewer run compared with
  the evidence run (0 differences).
- `m3_e7v3_evidence/extra_faults_e7.py`, `extra_faults_out.json`: reviewer fault injections into the
  observation-placement check (C1(iii)) and into C9.
- Raw output (outside the repo): `/workspace/crucible6-work/e7-review/`, with SHA256SUMS (sha256 c2c63121…). It
  includes the re-run raw (`rerun/E7/87e049e28…`, SHA256SUMS 65b8eea1…).
