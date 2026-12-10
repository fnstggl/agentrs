# Crucible 6: where the work stopped (2026-12-10, about 08:15Z; D6-115)

The owner asked to push everything and stop. Nothing is running for Crucible 6. This file is the outline of what is
done and what remains; `docs/RESUME.md` and `docs/DECISION_LOG.md` (D6-113 to D6-115) carry the details.

## 1. Gate status (RECOVERY_DIRECTIVE section 22)

| gate | status |
|---|---|
| 0 Recovery | DONE |
| 1 Integration | DONE (engineering) |
| 2 First comparison | MET: Phase 2 pilot, 149 claims, all REJECTED, 0 verified discoveries (D6-111) |
| 3 Confirmatory comparison | Build final, reviewed and tested; salts and training pool made; registration NOT done; nothing trained |
| 4 Causal discovery | NOT STARTED |
| 5 Continual learning | tooling merged (WS-CL); experiments NOT RUN |
| 6 Learned abstraction | skill instrument merged (WS-SK); no learner forms abstractions; NOT MEASURED |
| 7 Functional invention | worlds D-F built and calibrated; learner pilot done: no learner above chance (D6-113); D-F verifier and C6-FAM-1 fix open |
| 8 Persistent Universe | persistence merged (WS-PERSIST); experiments NOT RUN |
| 9 Usable platform | Observatory deployed; resume docs; launch scripts; partial |

## 2. Done in this stretch (2026-12-09/10)

1. **Evidence backups to GitHub** (owner's request): pre-releases c6-acceptance-e12-archive-20261209,
   c6-acceptance-e8-archive-20261209, c6-m3-pilots-archive-20261209; sizes, checksums and downloaded samples verified;
   recorded under `offsite_backup` in `evidence/archives/*/ARCHIVE.json`.
2. **Final code for Phase 3.** Build round 4, draft revision 6 and the closure review merged; two test-only fixes
   (smoke-root isolation; the C6-TEST-2 memory-map guard now runs after every test).
3. **Registration steps at 97d1ec1e2** (D6-114): O2 equivalence evidence registration-grade (12/12 bit-identical);
   salts generated once (public commitments in `evidence/raw/P3-registration-prep-20261210/salts-receipt-public.json`);
   training pool built once (1,024 worlds, overlap 0 with 152 sets; `train-pool-receipt-public.json`); learner seeds
   50-55 and 60-65 re-checked unused.
4. **C6-P3-1 found and fixed.** Deriving the familiar / start-moved sets refused: 8 of 1,024 pool worlds have an agent
   sealed in a pocket, 3 inside the familiar windows. Ruling: familiar = the first 32 MOVABLE pool worlds of each
   type (31, 40, 75 replaced by 121, 147, 191). Independently reviewed (ACCEPT WITH NOTES, all applied: evaluation
   refuses sets that differ from the pools manifest). New final code commit **C = 8c0f632d2**, full suite 2190
   passed, 0 failed, pushed. Protocol hash, sealing and pool code unchanged, so salts and pool are kept.
5. **Disk.** Six more trees archived losslessly (e12v2-review, l4, l2-el-dev, l2-throughput, g7/runs,
   camv/determinism; 163 runs, every file verified); records in `evidence/archives/`. Free disk about 25 GB.
6. **Launch tooling** in `scripts/p3_lead/`: `launch_primary.sh` (lane plan), `p3_queue.sh` (resumable queue, 3
   retries, no new job below 16 GB), `p3_diskguard.sh` (pauses our training below 15 GB free, resumes at 16 GB),
   `p3_register.py` (fills and validates the registry entry), archive and release scripts.

## 3. What remains, in order

### 3.1 Phase 3 registration (about 2 h of compute, then minutes)

1. **Finish the O2 equivalence evidence at C.** It was stopped at the owner's request with 9 of 12 configurations
   done; it resumes and skips finished ones. The worktree `/workspace/agentrs-wt-c6-p3reg` is detached at C and clean:
   ```bash
   cd /workspace/agentrs-wt-c6-p3reg/crucible6 && git log --oneline -1 && git status --porcelain && taskset -c 30-31,86-87 bash -c 'unset XLA_FLAGS; CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE PYTHONPATH=src /workspace/venvs/crucible/bin/python experiments/discovery/phase3/o2_equivalence.py run'
   ```
   Required: summary.json complete, all_bit_equivalent, registration_grade, one_commit, clean at start and end.
2. **Derive the familiar and start-moved sets at C** (same worktree, `phase3_driver.py pools`). Expected: familiar 160,
   skipped_unmovable [31, 40, 75], content c98ffa58..., start-moved e56983ac....
3. **Copy the evidence** to `crucible6/evidence/raw/P3-O2-EQUIV-20261210-8c0f632d2/` in the lead checkout and verify
   its SHA256SUMS there.
4. **Fill and validate the entry:** `scripts/p3_lead/p3_register.py <crucible6 dir> <salts receipt> <pool receipt>
   <o2 evidence dir> <evidence rel dir> "28-39,84-95" "<suite result>"` (dry run), then with `--write`. It refuses
   unless every slot fills, the entry validates, the receipts match the protocol hash and only the two C6-P3-1 files
   changed since the receipts' commit.
5. **Registration commit:** only `docs/EXPERIMENT_REGISTRY.json` and the evidence directory; secrets scan (text and
   decompressed binaries) must print 0; push BEFORE any training.

### 3.2 Phase 3 primary training and scoring (about 1 day of compute)

6. `bash crucible6/scripts/p3_lead/launch_primary.sh <registration commit>`: 6 CAM + 18 fused runs on CPUs 28-39,
   84-95, disk guard on. Expected about 22-23 h; CAM is the critical path.
   **Disk:** peak about 11.2 GB on about 25 GB free ends near the 15 GB reserve; the guard pauses rather than
   crossing it. The owner's removal of `/workspace/crucible6-runs/acceptance/E12.release-staging` (4.1 GB temporary
   upload parts; the safety check would not let the lead remove it) avoids pauses.
7. After every run ends: `phase3_driver.py sums --role primary`, commit and push the checkpoint SHA256SUMS (with the
   launcher copies and logs), then `p3_seal.py mint --role eval --require-pushed`, record the minted commitments and
   push, then `evaluate` and `score` per arm, `contrast`, `confirm-plan`.
8. Confirmation (seeds 60-65) only if a discovery needs it; first archive the primary CAM checkpoints and re-measure
   disk (confirmation-branch rule).
9. Results appended to the registry; independent results review; DECISION_LOG; ACCEPTANCE_MANIFEST. Gate 3 answered
   for A2-intake (FASTER / SLOWER / NO DIFFERENT / inconclusive).

### 3.3 After Phase 3 is registered

10. Merge c6/g7-1 (Gate 7 pilot, e4e34bbb0).
11. C6-FAM-1 fix (death-drop route in E-heatmix and F-chain3, WS-FAM) and a D-F verifier with a grasp-and-die
    control (WS-DX): needed before any VERIFIED Gate 7 claim. Family A v2's sealed-pocket worlds (C6-P3-1 note) go
    to WS-FAM.
12. Architecture work (directive section 23): cheap diagnostics of why every learner fails (exploration, credit
    assignment, objective), probe-first; CAM-ensdis-2 design.
13. Gates 4, 5, 6, 8: open research tracks; the owner was asked whether the finish line is Gates 0-3, 7 and 9 with
    these as optional research (not yet answered).

## 4. Constraints a resuming session must keep

CPUs 0-23 and 56-79 (live CAM) and 48-55, 96-103 (CLR session) are never used; taskset wraps every process; no GPU;
never open the sealed root; never force-push or bare `git stash`; kill or wait only on recorded PIDs; secrets scan
before every push; free disk at least 15 GB; removals the safety check blocks are left to the owner.
