# Closure check of REV_PHASE3_FINAL (R1-R10): Phase 3 pre-registration (WS-REV2)

Reviewer: WS-REV2 (the author of REV_PHASE3_FINAL). Date: 2026-12-09, about 21:55-22:20Z. Draft prerequisite 13.
DEVELOPMENT data only; nothing was registered, minted, trained or scored. Not a full re-review: each required item of
REV_PHASE3_FINAL is checked against code, tests, the draft and the registry entry.

**Tree.** `c6/rev-2` = REV_PHASE3_FINAL (e01c8f657) + `origin/feat/crucible-6-universe` 4bced69aa (D6-110 to D6-112;
draft revision 5 58ecf826c; build round 3 451c994bd; STAT round 6 6a037bd72) + `origin/c6/p3b-1` ae82fbd7b (build
round 4, not yet in feat). Both merges were clean. The Phase 3 code, the learner host and the Phase 3 tests in this tree
are identical to ae82fbd7b; the draft is identical to 58ecf826c.

**Not touched.** The sealed root was never opened, created, listed or stat-ed (probes use a stand-in with
`protocol.SEALED_ROOT` replaced before any guard call). No other workstream's worktree or run directory was read.
About 0.7 CPU-h on 34-35,90-91 (mostly the full build test file). Evidence: `docs/reviews/rev_phase3_final_evidence/` (closure logs `*_closure.log`).

## Overall verdict: CLOSED on the code; NOT CLOSED on four text items (R6, R8)

Every code and test condition of R1-R7 is closed, and the cross-test passes in the requested tree. What remains is
text that lags the build's round 4 and the lead's prerequisites. One item is a decision rule: the D6-111
incomplete-run ruling is coded (and hashed into protocol_sha256) but is missing from the registry entry. Once the
four text items below are fixed in draft revision 6 (an hour's editing, no new run), the package is **ready to
register when the admin slots are filled**. I do not need to see it again unless the lead wants a check of the text.

## Per-item table

| item | verdict | evidence |
|---|---|---|
| R1 distributional FASTER / SLOWER; mean-direction error disclosed as not bounded | **CLOSED** | Draft 0, 1.1, 1.4.5 (verdict table "Claim: ... distributions differ, with CAM's mean higher"), 1.8 (O1, O2, O5), 1.10 item 1. Registry: `hypothesis`, `statistics.decision.FASTER` / `SLOWER` ("distributional; not a bounded mean-speed claim"), `limitations[0]` with round 5 (6.0-6.2%) and round 6 (11.10 / 17.88 / 28.68% vs 4.00%). Code: `protocol.CLAIM_TYPE`, `DIRECTIONAL_CLAIM`; `contrast.seed_record` writes `claim_type` on every answered record. Round 6 recounted from `records_p6.json`: 160 / 444 / 715 / 1,147 of 4,000 families (`r6_counts.py`), as cited |
| R2 label dropped; raw per-seed values | **CLOSED** | No `shape_sensitive`, `spread_ratio` or `degenerate_spread` left in `experiments/discovery/phase3/` or `p3_contrast.py`; `protocol.SHAPE_RATIO` gone. `seed_record` carries each arm's six per-seed AUC gains with SD, range, min, max; `test_claim_type_and_raw_seed_values_never_change_a_verdict`. Registry `statistics.decision.per_seed_reporting`; `limitations[1]` |
| R3 cross-test in the merged tree | **CLOSED** | `tests/test_phase3_contrast_cross.py` in ae82fbd7b-on-4bced69aa: **35 passed**. It pins WS-STAT v1 (e43ed56cc), v2 (bcd7673bc) and v3 (801785793) by `git show`, and adds `test_d6_109_rule_with_the_registered_m_star_against_statval_v3` |
| R4 tau descriptive, per seed | **CLOSED** | `contrast.tau_contrast` returns `descriptive: True`, `inference: "none ..."`, per-arm and per-seed `L` / `tau` / `censored`, `rho` or NOT ESTIMABLE; no bootstrap, no verdict. `excess_over_random` follows draft 1.5 (fsum over worlds, random paired by seed). `test_tau_is_descriptive_per_arm_and_per_seed` |
| R5 O2 evidence bound to C; salts checked against the registry | **CLOSED** | `o2_equivalence.provenance()` records commit, porcelain status (a dirty tree is refused unless `--allow-dirty`, which marks it not registration-grade), the `src` / `experiments` tree hashes, protocol_sha256, the schema hash and the filter lists; it re-checks the tree at the end, refuses mixing commits and refuses `--out` inside the pinned trees; `summary.json` gets `registration_grade` and the SHA256SUMS sha256 (`test_o2_equivalence_records_its_provenance_and_stays_outside_the_pinned_trees`). Registry `provenance.o2_equivalence`: order text and six slots. `p3_seal.registered_salt_commitment` reads the entry's three commitment fields (paths checked against the revision-5 entry) and refuses an absent, duplicated or unfilled one; the registered mint checks the public receipt before MINTING and the salt after; `phase3_driver.load_blocks` passes it on every registered load. Registry `sealing.salt_check`. Minor: the script's docstring says committed evidence goes "under docs/", draft 6.7 and the entry say `crucible6/evidence/raw/`; both are outside the pinned trees, so pick one |
| R6 registry completeness | **PARTLY** | Done: `statistics.decision.holm_missing_member` (fixed family size, an INCOMPLETE member counts as p = 1 in both Holm runs; code: `protocol.HOLM_MISSING`, `analyse` and `evaluate_family` over the declared members; `test_an_incomplete_or_missing_family_member_counts_as_p_one_in_holm`), `INCOMPLETE`, `partial_runs`; `confirmation_error` 3.55% [1.32, 7.56] and <= 8.4% (A4); the HOLDS / VIOLATED definitions (CP upper <= 6.0%, "not <= 5%"); `limitations[6]` untuned defaults. **Open:** the D6-111 incomplete-run ruling is not in the entry. `partial_runs` and `INCOMPLETE` say only that a contrast without all 6 seeds is INCOMPLETE; they do not say a run is declared INCOMPLETE by the lead after an unrecoverable error or three counted failed resumes (infrastructure failures excluded), is never resumed or replaced, is accepted as ended by the mint, and is scored descriptively only (no registry record, no first VERIFIED claim). The code does all of that and hashes the rule into protocol_sha256 (`protocol.INCOMPLETE_RUN`, `MAX_FAILED_RESUMES`, `phase3_driver.cmd_mark_incomplete`) |
| R7 controls in the confirmation plan | **CLOSED** | `cmd_sums --role confirm` keeps only training arms (`trains_in_plan`) and lists `controls_not_trained`; `check_checkpoint_manifest` expects runs of training arms only; a control confirmed VERIFIED goes to `control_tripwire` (`scores/INVALID-<type>.json`, outcome INVALID, no verified record). My REV_PHASE3_FINAL probe, re-run: the manifest is now written (runs ppo-s960-conf, ppo-s961-conf). `test_a_control_in_the_confirmation_plan_neither_blocks_the_mint_nor_becomes_a_discovery`. Round 4 adds the confirm-mint preconditions (verified eval receipt; manifest arms exactly the plan's; `test_the_confirm_mint_needs_a_verified_eval_receipt_and_exactly_the_plans_arms`) |
| R8 stale text and constants | **PARTLY** | Done: `protocol.declaration()` has no `SEED_RULE`, `EQUIV_DECADES`, `BOOTSTRAP` or `SHAPE_RATIO` (`test_protocol_declaration_carries_no_withdrawn_rule`); `R2_BOOTSTRAP` is local to the r2 cross-test path; guards and PHASE3_BUILD seed ranges are 50-55 / 60-65; draft 6.2 says the filter is in. **Open (draft revision 5 predates build rounds 3-4 and the lead's prerequisites):** see "Text still to fix" below |
| R9 prerequisites | **CLOSED** (two parts stay as slots) | Free disk 33 GB at 22:10Z (18 GB above the reserve) holds the primary's 11.2 GB; E8 and m3-pilots archive records in `evidence/archives/`; DISCOVERY_PROTOCOL section 14; D6-110, D6-111, D6-112 in the log; REV_PHASE3_BUILD, REV_PHASE3_FINAL, REV_PHASE2_CAM60 and the cam60 section of PHASE2_PILOT in feat (the REV_PHASE2_PILOT wording fixes too). Still slots: lanes, and the re-measured disk with the confirmation-branch plan (see the note under 4.7 below) |
| R10 slots | **CLOSED** | Draft section 10 and 6.7 step 4: registration refused while any `[[SLOT` remains; the minted-commitment fields became procedure text. The entry validates (`validate_entry` []; kind learning; fingerprint 89a7aa81...; 19 distinct slots, all administrative or from the evidence run). The refusal itself is procedural (the lead's check); a registered mint already refuses an unfilled salt-commitment slot |

## Also checked

**Cross-test in the requested tree** (ae82fbd7b merged onto feat 4bced69aa): 35 passed. With `test_phase3_build.py`
in full (every R-item test above included): **85 passed**, 0 failed (17.5 min on 2 CPUs; `pytest_closure_build_cross.log`).
The O2 canary test with the SysV channels: 1 passed.

**Section 6.7 (order).** Sound. C is fixed first (build merged with a full suite, protocol_sha256 and tree hashes
taken at C); the O2 evidence is generated at C and stored outside the pinned trees; salts and the training pool come
next; the registration commit adds only the entry and the evidence on top of C; mints and scorer loads check the
registered salt commitments; confirmation is minted only after its runs end. Three remarks:
* protocol_sha256 at ae82fbd7b is b0be7383...; D6-111 quotes 4dd02b69... for round 3. Round 4 added declared
  constants (`max_failed_resumes`, `incomplete_run`, `confirm_mint`), so C must include round 4 and the slot must be
  filled from C, as 6.7 says;
* the evidence location (docs/ vs evidence/raw/), as under R5;
* training does not check its pool's sha256 against the registered one (a REV_PHASE3_FINAL nice-to-have, still
  open); the run records carry the pool sha256, so the results review can check it.

**Section 7 (checklist).** Its state column is from about 21Z and is now stale: items 1 (cam60 merged), 4 (round 6 in
feat), 5 (the WS-REV2 code fixes: done in rounds 3-4, round 4 still to merge), 7 (disk), 8 (DISCOVERY_PROTOCOL 14),
9 (D6-110/111 recorded), 10 (REV documents merged) and 12 (the incomplete-run ruling) are done. Missing row: merging
build round 4 (ae82fbd7b) into feat before C.

**The registry entry encodes R1, R2 and R5 as ruled; R6 except the incomplete-run ruling.**

## Text still to fix (draft revision 6; no run needed)

1. **Registry `statistics.decision.partial_runs` / `INCOMPLETE`** (R6): add the D6-111 incomplete-run ruling as coded
   (`protocol.INCOMPLETE_RUN`): declared by the lead only, after an unrecoverable error or three counted failed
   resumes from the last kept checkpoint (crashes count; signals and vanished processes do not); never resumed or
   replaced; accepted as ended by the mint; its kept checkpoints scored descriptively only (no registry record, no
   first VERIFIED claim); every contrast of its arm INCOMPLETE, p = 1 in Holm; recorded as a deviation. Draft 6.4 and
   9.1 (v) still say this ruling is needed; replace with the ruling.
2. **Stale build statements** (R8): draft 6.2 and the entry's `sealing.verification_isolation` say SysV IPC is "being
   added": it is in (`SECCOMP_SYSV`, 12 calls; my probe re-run: `msgget` / `shmget` / `semget` EPERM, other channels as
   before). Draft 6.4 says CAM keeps no resume state between 1e6 and 3e6: it now keeps a pruned one every 250k
   (`protocol.CAM_RESUME_EVERY`; `test_cam_resume_states_between_claim_checkpoints_change_nothing_and_bound_a_crash`).
3. **Stale prerequisites** (R8, R9): section 7's states (above), 9.2 "not edited here" (DISCOVERY_PROTOCOL 14 is
   written); add the row "build round 4 merged before C".
4. **Disk plan wording** (R9): 4.7 still calls the confirmation-branch rule "Proposed"; D6-111 adopts it. State it as
   the rule, and note that archiving frees space only as far as CAM checkpoints compress (unmeasured; the E12 / E8 /
   m3-pilots ratios are for other content), so the slot should record either the measured ratio on a primary CAM
   checkpoint or an off-host copy before removal.

## Nice to have (unchanged from REV_PHASE3_FINAL, still open)

* Training refuses a pool whose sha256 differs from the registered `train_world_seeds.content_sha256`.
* Make the `[[SLOT` refusal mechanical (e.g. in `evalx.registry.validate_entry` for entries marked registered).

## Reproduction

From `crucible6/` of `c6/rev-2`, under `taskset -c <lane>` with `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
MKL_DYNAMIC=FALSE PYTHONPATH=src`:

```
python -m pytest -q tests/test_phase3_contrast_cross.py                     # 35 passed
python -m pytest -q tests/test_phase3_build.py tests/test_phase3_contrast_cross.py   # 85 passed
python -I docs/reviews/rev_phase3_final_evidence/confirm_controls_probe.py <scratch>       # R7: manifest written
env -i PATH=/usr/bin:/bin python -I -B docs/reviews/rev_phase3_final_evidence/o2_channel_probe.py $PWD/src <0700 home> <file>
python -I docs/reviews/rev_phase3_final_evidence/r6_counts.py evidence/raw/STAT-P3-R6-20261209
```
