# M3 independent review: E12/v2 (M3 PPO training runs resume reproducibly after SIGKILL)

Reviewer: c6/r11 (independent; I did not write the R2 resume code, the orchestrator or the evidence run). Date:
2026-12-07.

Subject:
* procedure: PROCEDURES.md section E12/v2, registered at f62485b04 (D6-65);
* evidence: evidence/E12v2.json (merged at 4d565e8d0; lead entry D6-66 at 4563a59f3);
* raw: /workspace/crucible6-runs/acceptance/E12/20261207T165952Z-f62485b04;
* archive: pre-release c6-e12v2-evidence-20261207.

## Verdict: ACCEPT WITH SCOPE NOTES

E12/v2 may be recorded as PASS, and E12 as PASSED (scoped), with the scope notes in section 9.

* **C1-C6 reproduce from the raw files.** I wrote my own standard-library recomputation and used no proc_e12v2
  code. Every criterion holds with the recorded values.
* **Every internal kill fired at its planned hook point.** For all 15 internal kills, the raw files carry the
  signature of the planned hook. One exception in substance: B1's mid_update (k=1) fired during XLA compilation of
  the first chunk call, not during update execution as the section defines mid_update (F1, section 8). The other two
  mid_update kills (A0, C2) died mid-chunk.
* **Resume is real, not a restart from scratch.**
  * 29 processes resumed from a checkpoint at u > 0, and 25 of them went on to train.
  * 74 of the 96 checkpoints kept in the interrupted directories were written by a process that was later SIGKILLed.
* **My re-execution reproduces the recorded reference byte for byte.** Unit B1 was re-executed from a fresh worktree,
  with two kills that were not in the plan and one detection control that was not in the plan. Every output is
  byte-identical to the RECORDED B1 reference in all 23 compared files.
* **The comparison is sensitive.** A mutation check shows that a resume restoring any one of 8 carry components
  wrongly changes the compared bytes. Byte equality therefore implies a correct restore of each component.
* **No BLOCKING finding.** One MAJOR finding is a procedure defect, not an evidence defect: the registered kill_spec
  code breaks the section's "mid_update ... k >= 4" (F1). It caused the B1 deviation that D6-66 recorded. It does not
  change any criterion, but any future version must fix it.

## 0. What was re-executed and what was only recomputed

| item | how |
|---|---|
| C1-C6 for all 12 units, both controls, and 3 C6 references | RECOMPUTED from the raw files (recompute_e12v2.py; byte comparison of whole files, own logic) |
| stage of all 31 kills; death times of the internal kills | RECOMPUTED from timing.jsonl, train.log, aside/ and the recorded return codes and walls |
| SHA256SUMS of the raw directory | all 1,092 lines RE-HASHED (not a sample) |
| B1 reference (taskset 52-55) | RE-EXECUTED; equal to the recorded B1 reference |
| B1 interrupted (taskset 48-51, the other B lane), with a mid_update:5:0.5 kill and an external SIGKILL inside a checkpoint-file write | RE-EXECUTED; equal to the recorded B1 reference |
| detection control: one bit flipped in the OLDER committed state_00010.msgpack of the recorded B1 base | RE-EXECUTED; refused, restart from scratch, equal to the recorded reference |
| mutation sensitivity check (8 carry components, an unmutated control, and a compile-logging control) | RE-EXECUTED (review-only instrument, not part of the procedure) |
| archive | release-API digests checked; part02 downloaded and hashed; first 12 MB of part00 decompressed and 12 entries checked against SHA256SUMS |

All executions ran under taskset on CPUs 48-55 (training) or 80-95 (drivers and hashing). Nothing ran on a GPU or
on CPUs 0-23, 40-47, 56-79 or 96-111. Re-execution cost about 1.9 CPU-hours.

## 1. Integrity of what was registered and run

* **Code is unchanged.** `git diff --stat f62485b04 4563a59f3 -- crucible6/src crucible6/scripts` is empty. The
  worktree's tree hashes (src 052680af…, scripts 21072075…) equal the code.src and code.scripts fields of every
  recorded identity.json, and every recorded identity.json has `dirty: false`.
* **The procedure file matches its registration.**
  * PROCEDURES.md sha256 is f5d6db63…; its blob 495058d8 is identical at 3ee01ad0b, f62485b04 and 4563a59f3.
  * The E12/v2 section, from the heading line through the last content line plus its final newline, hashes to
    b544fce7…, the registered value.
* **E12.json is unchanged** since d76f7407f; that is the E12/v1 record.
* **The run used the plan the code produces.** plan.json equals `proc_e12v2.unit_specs + kill_plans + lanes` for
  scale "full", recomputed by me, in both units and lanes.
* **Raw files are separate.** The raw directory holds no symlinks and no file with more than one hard link. ref, int,
  ref2 and the controls share no inode.
* **No failures.** failures.jsonl is empty, and no unit or control stdout contains "Traceback" or "Error".

## 2. Code review against the section

**Are compared files compared whole and byte for byte, with nothing silently excluded?** Yes.
* `proc_e12v2.compared` (proc_e12v2.py:270-271) takes every top-level FILE except train.log, timing.jsonl and
  SHA256SUMS. That is a superset of the section's list, and `compare` (274-282) compares whole files with
  `read_bytes() ==`.
* The only possible silent exclusion is a top-level sub-directory other than aside/. There is none: I listed every
  ref, int, ref2 and control directory.
* Every compared set equals exactly the expected set: the 3 start files, curve, records, 8 state, 8 ckpt, final and
  complete, 23 files.
* Gaps, all closed by my recomputation:
  * the orchestrator never re-verifies the commit records, which C4's "nothing a commit record references is
    missing" needs (F3);
  * its fragment test accepts a prefix of ANY reference row (F5).

**Can a resume load an unverified or uncommitted checkpoint?** Not along any path the evidence or the protocol
produces.
* `read_records` (m3_resume.py:183-230) keeps only the longest prefix of complete record lines whose every file
  matches in size and sha256.
* Files not covered by a kept record, and every .tmp file, are set aside before loading (311-316).
* The curve prefix sha256 and the state header (u, identity sha) are checked before training (319-330).
* Defence-in-depth gap (F6, NOTE): nothing requires a record to LIST state_<u>.msgpack. A well-formed record that
  omits it would let an unverified state file load. A torn write cannot produce such a record.

**Does every refusal happen before any write?** For identity differences, yes, as the section says.
* The identity check (277-287) is the first thing run_training does after a no-op `mkdir(exist_ok=True)`.
* cmd_train writes nothing to --out before calling it.
* 10 of 10 refusal-control directories are whole-tree byte-equal to their base (every file, logs included).
* The lead's wider D6-65 statement "every refusal path raises before any write" is NOT true (F2, MINOR). The
  curve-prefix, state-header and carry-leaf refusals (326, 329, 169-178) come after timing.jsonl is appended (308),
  after refused records' files are set aside and checkpoints.jsonl truncated (310), and after uncovered files are
  set aside (313-316). No control exercises these paths, and they destroy nothing committed.

**Are the kill hooks inert when unset?** Yes.
* `_PLAN` is None when the variable is unset, and `at`, `partial` and `chunk_started` return at their first
  statement (m3_killhook.py:65-88). No thread is started.
* The only trace of the hook is `kill_hook_active` in timing.jsonl, which is not compared.
* tests/test_m3_resume.py::test_the_hooks_are_inert compares the run with a stubbed build and with a set-but-never-
  firing value.
* The evidence itself confirms this. Every interrupted run's final process ran with the hook off, its earlier
  processes ran with it on, and the outputs equal the reference.

**Does identity.json capture what determines the bytes, and leave out the kill variable?** Largely yes.
* `train_identity` (m3_pilot.py:173-198) records every train argument except --out and --deadline. --deadline does
  not change the bytes; the section's "every argument except --out" is slightly inaccurate. It also records HP, the
  learner header, the count-bonus declaration, the pool (n, seeds sha, content sha), the code trees and dirty digest,
  6 package versions and 5 environment variables.
* `runtime_identity` reads exactly those 5 environment variables, so the kill variable cannot enter.
* No compared file in any ref, int, ref2 or control directory contains the bytes "E12V2_KILL" (checked).
* Not captured (F7, NOTE):
  * the CPU model and ISA, which XLA:CPU code generation depends on;
  * other JAX numerics environment variables and configuration;
  * other serialisation libraries;
  * git availability: without git, the code identity falls back to "unknown".

  The section disclaims bit-exactness across machines. But a resume on a different CPU model is silently accepted,
  not refused.

**Could the reference and interrupted runs share state?** I found no channel that could make equality trivial.
* ref and int are separate directories. No code path reads another unit directory. No inode is shared.
* There is no JAX compilation cache in the code (grep of src and scripts). The recorded pool under
  /workspace/crucible6-runs/m3-pilots/pools is a read-only input, pinned by content hash in identity.
* The strongest trivial-equality risk is a deterministic restart from scratch, which equals the reference by
  construction. That did NOT happen (section 4):
  * 25 processes trained onward from a checkpoint at u > 0;
  * 74 of the 96 kept state files in int/ were written by a process that was later killed;
  * per-process chunk events after every resume start at u0 + 10.

**Do the orchestrator's "landed" test and its C1-C6 logic match the section?** Yes, with the gaps already noted.
* "Landed" is `rc == -SIGKILL and not complete.json` after the process ends (proc_e12v2.py:257). That is equivalent
  to the section's definition, because complete.json is absent after death exactly when it was absent at death.
* The C1 conjunction (474-480) is the section's text.
* The kill-stage label is the PLANNED stage; D6-65 item 5 states this. I verified it independently (section 4).
* C5 never checks that the corruption was actually applied (F4). I checked it from aside/ against the base.

## 3. Independent recomputation of C1-C6 (raw files, own code)

Script: m3_e12v2_evidence/recompute_e12v2.py; output: m3_e12v2_evidence/recompute_summary.json.

| criterion | recorded | recomputed |
|---|---|---|
| C1 | 12 runs; 31/31 landed (16 ext, 15 int); mid_update 3, others 2 each; 12 complete; 0 failed | **same**: 12 runs; 31 planned, 31 landed; 16 external, 15 internal; mid_update 3, curve_partial / curve_synced / ckpt_partial / ckpt_renamed / ckpt_committed / resume_loaded 2 each; every run landed; 12/12 complete; 0 failed tasks |
| C2 | 12/12 | **12/12** (state_<final> and final.msgpack byte-equal) |
| C3 | 12/12 | **12/12**; aside/ holds 243 complete abandoned rows and 2 trailing fragments in 10 runs. Every aside curve file is EXACTLY the reference curve's byte range that starts after the committed u named in train.log. This is stricter than the procedure. |
| C4 | 12/12 | **12/12**: 23 of 23 files equal, sets equal and exactly as expected. Every commit record in every ref and int directory re-verified: files present, size and sha256, curve-prefix sha256, record file set {state, ckpt[, final]}, u sequence, and complete.json's identity and final sha. |
| C5 | detect 6/6, refuse 10/10 | **6/6 and 10/10** (details below) |
| C6 | 3/3 | **3/3**: A0 on 32-39, B0 on 52-55, C0 on 80-87, each a different lane from its reference per timing.jsonl; 23/23 files equal |

Additional checks, all clean:
* every process_start affinity in timing.jsonl equals the planned lane: 12 ref, 43 int (31 killed attempts plus 12
  final runs), 3 ref2, and the control base and detection processes;
* every identity.json has the expected seed, devices, cadence and bonus flag, and the expected environment (B:
  XLA_FLAGS null; A/C: the DP flags; OMP 2, cpu, CUDA "");
* every set-aside checkpoint file in aside/ is byte-equal to the reference's file, and every set-aside .tmp is a strict
  byte prefix of it (A3 0.0431, B3 0.7973 of the file, exactly the planned fraction);
* the 12 final.msgpack files are pairwise distinct, and within a run all 8 state and 8 ckpt files are distinct. The
  equality is not that of a degenerate, frozen trainer.

**C5 details.** In each case the corruption was verified as APPLIED by comparing what resume set aside with the
copied base:

| unit | (a) truncate | (b) flip | (c) torn | resume from | equal to ref |
|---|---|---|---|---|---|
| A1 (base records 20, 40) | state_00040 cut to 0.674 | 1 bit at byte 25,516,034 | record cut to 98/355 B | 20 (all 3) | 23/23 (all 3) |
| B1 (base records 10, 20) | state_00020 cut to 0.708 | 1 bit at byte 10,363,205 | record cut to 207/355 B | 10 (all 3) | 23/23 (all 3) |

* For (a) and (b), train.log names "REFUSED" and the failing file; for (c), the torn record is set aside. All 6 exit
  0 with complete.json.
* Refusal controls (d)-(h), for both units:
  * all exit 3 with "REFUSED: identity differs";
  * the differing field is named (seed, count_bonus, devices, train_pool, runtime.env.XLA_FLAGS);
  * the whole directory tree is byte-equal to the base's.

## 4. Stage verification, mid_update, and resumes from u > 0

**Method.**
* Each attempt's process is identified by its process_start in int/timing.jsonl; the count is 31 attempts plus 12
  final runs.
* train.log lines are assigned to processes by time.
* What a dying process left behind comes from the NEXT process's set-aside records, checked against the reference
  bytes.
* **Death times.** I reconstructed them without trusting the stage label. Each run's chain of attempts is anchored
  at its external kill (death = time of the chunk event at which the curve reached the target, plus the recorded
  delay). It is then propagated through the recorded attempt walls.
  * Every implied process start-up time is positive and between 39 and 72 s.
  * For the three mid_update kills, the implied death agrees with the timer's computed firing time:
    * within 0.15 s for A0 and B1;
    * within 0.85 s for C2, where the u=100 checkpoint write sits between the chunk event used as the reference time
      and the start of the next chunk.

**All 15 internal kills carry their stage's signature** (full table: recompute_summary.json, `units.*.attempts`):

| stage | runs | signature found |
|---|---|---|
| mid_update | A0 k=10, C2 k=11, B1 k=1 | k-1 chunk events, no rows of chunk k, death inside the chunk-k window (below) |
| curve_partial | A1 k=9 (0.5546), B2 k=5 (0.8241) | next process set aside exactly (uncommitted rows) + int(frac x chunk-k bytes): 3,466 B and 5,162 B, ending in a fragment that is a prefix of the reference row |
| curve_synced | A2 k=11, B3 k=1 | chunk-k rows complete and fsynced (6,325 B; 6,245 B set aside), no chunk-k event, no checkpoint file. B3 then restarted from u=0 (no commit yet) |
| ckpt_partial | A3 k=3, B3 k=2 | the k-th checkpoint file's .tmp (state_00160, ckpt_00070) set aside at exactly the planned fraction, a byte prefix of the reference file; the earlier, renamed file of the same checkpoint is set aside equal to the reference |
| ckpt_renamed | A4 k=1 (u=120), C0 k=2 (u=40) | both renamed files set aside equal to the reference; no record; resume from the previous checkpoint |
| ckpt_committed | C1 k=1 (u=20), B0 k=1 (u=80 = final) | record present; next process resumed at that u; nothing set aside |
| resume_loaded | B1, C1 | process logged its RESUME point (u=70, u=100) and truncated the curve, but logged no "resumed" event and no chunk |

**External kills (16).** All landed after the process's resume point.
* 13 landed in a chunk computation.
* 3 landed after a checkpoint update's curve rows but before any checkpoint file existed (A2 twice, A4 once), that
  is, during carry serialisation.
* The 5 B external kills landed 0.83-2.71 s after a chunk event. In each case that chunk's commit record had already
  been written (committed u equals the curve rows at death), so the kill landed inside the NEXT chunk, which was not
  the first chunk of its process. That is a genuine single-device mid-update death, after compilation.

**mid_update: 2 of 3 demonstrably landed during a chunk computation.**
* **A0 (k=10, frac 0.3032).** The timer was 3.656 s after the chunk-10 start (fastest chunk 12.06 s). The
  reconstructed death is 3.81 s after the chunk-9 event (no checkpoint at u=90), inside a chunk that takes about
  12.7 s. No rows 81-90 were committed, and the 10 abandoned rows of chunk 9 match the reference.
* **C2 (k=11, frac 0.7543).** The timer was 8.198 s (fastest chunk 10.87 s). The death is 9.05 s after the chunk-10
  event, which includes the u=100 checkpoint write, so at most about 8.2 s into a chunk that takes at least 10.87 s.
  No rows 101-110 were written.
* **B1 (k=1, frac 0.8252).** The death is 4.03 s after the resumed process's "resumed" event (timer 4.126 s, the
  5 s default, because no chunk had completed). That is inside the FIRST chunk call of the process, which includes
  tracing and compilation.
  * How long that first call runs before XLA executes anything:
    * measured directly with JAX_LOG_COMPILES in this review (section 5): 11.35 s on an idle B lane (tracing 2.40 s,
      MLIR conversion 0.83 s, XLA compilation 8.13 s);
    * consistent with first-chunk minus steady-chunk durations: B1 int 45.0 vs ~36 s; my re-execution 36.5 vs
      ~24.8 s; the median over all 12 B processes is 10.8 s.
  * B1's kill therefore landed during XLA compilation, which starts at about 3.2 s. It is a landed SIGKILL (C1's
    definition), but it is NOT a mid_update kill in the section's sense (see F1 and section 8).
  * As a stage it is equivalent to a second resume_loaded kill.

**Resumes from u > 0.**
* 31 interrupted-run processes started at a resume point. 29 of them were at u > 0; the 2 at u = 0 are A2 and B3,
  restarts because nothing was committed yet.
* 25 of the 29 trained at least one chunk onward. The other 4 are B1's resume_loaded and k=1 mid_update, C1's
  resume_loaded, and B0's resume at u=80 = stop, which only wrote complete.json.
* The 6 detection controls add 6 more resumes at u = 10 or 20.
* Attribution of the kept checkpoints by mtime vs. per-process chunk events (writer_process_check.json): 74 of 96
  kept state files in the 12 int/ directories were written by a process that was later SIGKILLed. The run's
  completing process wrote only the remaining 22. The final bytes really are the product of a chain of resumed
  processes.

## 5. Re-execution from a fresh worktree

Worktree: /workspace/agentrs-wt-c6-e12rev at 4563a59f3 (src and scripts trees = f62485b04; clean).
* Command line and environment as in proc_e12v2.command: `taskset -c <lane> /workspace/venvs/crucible/bin/python
  <crucible6>/scripts/m3_pilot.py train --family F2_assay_novice --level L1i-r --arm nochannel --seed 12006
  --updates 80 --chunk 10 --ckpt-every 10 --devices 1 --out <dir>`, with cwd crucible6/.
* The environment held PYTHONPATH=<crucible6>/src:<crucible6>/scripts, JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES="" and
  OMP_NUM_THREADS=2, with XLA_FLAGS unset.
* Driver: m3_e12v2_evidence/reexec_b1.py. Outputs: /workspace/crucible6-runs/e12v2-review/B1/.
* Comparison: m3_e12v2_evidence/compare_reexec.py → reexec_compare.json.

| execution | lane | kills | result vs the RECORDED B1 reference |
|---|---|---|---|
| ref | 52-55 | none | 23/23 compared files byte-identical (identity.json included, so my environment and code identity are the registered ones) |
| int | 48-51 (the OTHER B lane, stricter than the procedure) | (1) `CRUCIBLE6_E12V2_KILL=mid_update:5:0.5`, rc -9; (2) external SIGKILL sent the moment a checkpoint .tmp appeared, rc -9; then 1 clean re-invocation, rc 0 | 23/23 byte-identical; records re-verified |
| ctl-oldflip | 52-55 | detection control of my choosing: copy of the recorded B1 controls/base (records 10, 20), bit 3 of byte 5,504,846 flipped in the OLDER state_00010.msgpack | rc 0; "checkpoint u=10 REFUSED: state_00010.msgpack fails verification"; the refused record AND the later valid one were set aside (with their 4 files and the 712-byte record tail); "no committed checkpoint: restart from the initial state"; 23/23 byte-identical |

* **Kill (1).** It is a proper single-device mid_update. Chunks 1-4 took 36.5 / 24.8 / 25.0 / 24.7 s, so the timer
  was 12.36 s.
  * The process died 12.71 s after the chunk-4 event (the u=40 checkpoint write comes in between).
  * It died before any row of chunk 5, with u=40 committed, in the middle of a chunk of about 25 s.
  * This is the single-device, post-compilation mid_update death that the registered evidence lacks (F1).
* **Kill (2).** It landed inside the write of state_00050.msgpack.tmp, after 2,097,152 of 10,985,002 bytes. The
  next process set it aside; it is a byte prefix of the recorded reference file. It also set aside rows 41-50, the
  exact reference range, and resumed from u=40.
* The control exercises the "a refused record and every later record are set aside" path, which (a)-(c) do not reach.

**Mutation sensitivity check (review instrument; not procedure evidence).**
* Purpose: rule out that the comparison is blind to a broken restore of some carry component.
* Method: m3_e12v2_evidence/mutate_resume.py wraps `m3_resume.carry_from_bytes`. After the correct restore, it
  replaces the leaves of one component with the freshly initialised template's leaves, which is what a resume that
  forgot to restore that component would do.
* Each run starts from a B1 directory rebuilt from the recorded reference as if killed right after its 7th commit
  record (u=70). It runs B1's identical command and is compared with the recorded reference (run_mutations.py on
  48-51 and 52-55).

| mutation (component taken from the template instead of the checkpoint) | leaves replaced / actually different | rc | resumed at u=70 | compared files vs recorded reference |
|---|---|---|---|---|
| none (control) | 0 / 0 | 0 | yes | **all 23 equal** |
| rollout key `['key']` | 1 / 1 | 0 | yes | differ: state_00080, ckpt_00080, final, curve, checkpoints.jsonl, complete.json |
| per-group RNG `['ls']['groups'][*]['rng']` | 2 / 2 | 0 | yes | differ: same 6 files |
| env state `['es']…` | 138 / 58 | 0 | yes | differ: same 6 files |
| recurrent state `['ls']['hidden']` | 2 / 2 | 0 | yes | differ: same 6 files |
| optimiser step counts (`….count`, the LR-schedule position) | 4 / 4 | 0 | yes | differ: same 6 files |
| `n_updates` | 2 / 2 | 0 | yes | differ: state_00080, ckpt_00080, final, checkpoints.jsonl, complete.json (the curve is unchanged: only the stored counter differs) |
| carried observation `['obs']` | 2 / 2 | 0 | yes | differ: same 6 files |
| episode-start flags `['first']` | 1 / 1 | 0 | yes | differ: same 6 files |
| none, with JAX_LOG_COMPILES=1 (diagnostic) | 0 / 0 | 0 | yes | **all 23 equal** |

* **What the table shows.**
  * Every carry component whose restore could go wrong changes the C2 files (state_<final>, final.msgpack).
    All but `n_updates` also change curve.jsonl.
  * A partial or broken restore cannot pass C2-C4. Byte equality is evidence of a correct restore of each
    component, not only of a deterministic restart.
* **The two controls.**
  * The "none" control is byte-identical. This also confirms that the u=70 directory rebuilt from the reference is a
    valid R2 run directory.
  * The control with compile logging is byte-identical as well.
* **Compile time, measured (B, single device, idle lane 52-55).** The first chunk call of a process spends 11.35 s
  before XLA executes anything:
  * tracing of `train`: 2.40 s;
  * MLIR conversion: 0.83 s;
  * XLA compilation: 8.13 s.

  That chunk took 36.1 s in total, against about 24.7 s for a steady chunk. B1's recorded mid_update fired 4.1 s
  into such a call, so it died during XLA compilation. This settles D6-66's "most likely".
* Cost: 10 runs of about 80 s each on 4 CPUs.

## 6. Archive

* **Release.** The release API (`/releases/tags/c6-e12v2-evidence-20261207`) shows a pre-release targeting
  f62485b045ed… with three assets.
  * Their server-side `digest` fields equal REPRODUCIBILITY.md:
    * part00 6e260570…;
    * part01 c2f06930…;
    * part02 b96722a6….
  * The sizes are 1,900,000,000, 1,900,000,000 and 220,523,493 B.
* **part02** was downloaded and hashed locally: sha256 b96722a6…, 220,523,493 B. Both match.
* **part00 head.** I fetched the first 12 MB of part00 by HTTP range and decompressed them with zstd. They hold a tar
  of `20261207T165952Z-f62485b04/`. The first 12 complete entries (run.log, plan.json, A0 logs, A0/ref start files,
  curve, timing, train.log, state_00020) match the raw SHA256SUMS. The 13th entry is cut by the range.
* **Raw SHA256SUMS** hashes to e6864733…, the value in E12v2.json. All 1,092 lines were re-verified by re-hashing
  every file, not a sample: 0 mismatches, no missing or extra files.
* **Not checked.** I did not reassemble the whole archive (sha 856b1ff4…, 1,184 entries); that needs the 3.8 GB of
  part00 and part01.

## 7. Findings

| id | severity | finding | evidence |
|---|---|---|---|
| F1 | **MAJOR** (procedure defect; does not change any criterion) | The registered code breaks the frozen text "mid_update: ... k >= 4". `kill_spec` clamps k to the chunks remaining after the newest commit: `kk = min(max(occ, 1), 4 + ...)`. This gives k = 3, 2, 1 for B after commits at u = 50, 60, 70, and k = 2 for A/C after u = 140. With k < 4, "the fastest chunk so far" is a compile chunk or, at k = 1, the 5 s default, so the timer can fire during compilation. That happened to B1 (k = 1, death 4.0 s into the first chunk call). The unit test that should bound k only tries an empty run directory. m3_killhook's docstring repeats the false promise. | proc_e12v2.py:211-213; m3_killhook.py:7-9, 85; tests/test_evalx_e12v2.py:76-84; m3_e12v2_evidence/kill_spec_clamp.txt; runs.jsonl B1 attempt 3 |
| F2 | MINOR | D6-65's "every refusal path raises before any write" overstates the code. Non-identity refusals (curve prefix, state header, carry leaves) raise after timing.jsonl is appended, after refused or uncovered files are set aside, and after checkpoints.jsonl is truncated. Identity refusals, which are the section's claim, are before any write (10/10 controls, whole tree). | m3_resume.py:308-330, 169-178 |
| F3 | MINOR | The orchestrator does not check C4's "nothing a commit record references is missing" (it compares file sets only), and never verifies the reference's own records. Independently verified: all records in all ref, int, ref2 and control directories verify. | proc_e12v2.py:274-282 |
| F4 | MINOR | C5 detection never checks that the corruption was applied; it relies on the refusal log line. Independently verified from aside/ vs base: truncations 0.674 and 0.708; single-bit flips; torn records 98/355 and 207/355. | proc_e12v2.py:348-372, 467-468 |
| F5 | NOTE | C3's fragment test accepts a prefix of any reference row. It matches the text but is weak. My exact-byte-range check passes for all 12 aside curve files. | proc_e12v2.py:294-297 |
| F6 | NOTE | read_records verifies the files a record LISTS but never requires the record to list state_<u>.msgpack, which is then loaded. A torn write cannot produce such a record; this is defence in depth only. | m3_resume.py:202-214, 327 |
| F7 | NOTE | identity.json does not capture the CPU model or ISA (XLA:CPU code generation), other JAX numerics configuration, or libraries beyond the 6 listed. --deadline is not recorded either; that is harmless, but the section's "every argument except --out" is inexact. Code identity degrades to "unknown" without git. A resume on another CPU model is accepted, not refused (bit-exactness there is disclaimed). | m3_pilot.py:61-68, 173-217; m3_resume.py:415-425 |
| F8 | NOTE | The orchestrator labels kill stages by plan, not by observation (D6-65 item 5). All 15 internal stages and all 16 external landing points were verified here (section 4). Future versions should record the observed stage. | proc_e12v2.py:233-259 |
| F9 | NOTE | Per-run SHA256SUMS is written non-atomically after complete.json. A kill in between leaves it missing, and "already complete" never rewrites it. It is not compared and is cosmetic. | m3_resume.py:389-394 |

No BLOCKING finding. F1 is the only MAJOR finding, and it is about the procedure, not the outcome.

## 8. Ruling on the recorded B1 mid_update deviation (D6-66)

**Does it affect the verdict? No.**
* C1 holds under the strictest reading. Drop B1's kill and the counts are: mid_update 2 (A0, C2, both verified
  mid-chunk deaths) >= 2, internal 14 >= 12, landed 30 >= 24, external 16 >= 8.
* B1 still has 2 landed kills: an external kill and resume_loaded.
* C2-C4 for B1 do not depend on the kill. The run is byte-identical either way.
* The kill was a real SIGKILL before complete.json, so counting it as "landed" is correct.
* Counting it as a "mid_update" kill is not supported. It was effectively a second resume-phase kill.

**Scope note needed.** mid_update evidence comes only from the 4-device data-parallel trainer (A0, C2).
* For the single-device trainer, death during XLA update execution is shown by 5 external kills that landed 0.8-2.7 s
  into a non-first chunk. It is also shown by this review's re-execution (mid_update:5:0.5, died about 12.4 s into a
  25 s chunk, equal to the reference). It is not shown by a planned mid_update hook kill.

**Is the code/text mismatch a defect a future version must fix? Yes.** Any E12/v3, or any reuse of
proc_e12v2.kill_spec, must either:
1. guarantee k >= 4 for mid_update; for example, assign mid_update only to a run's FIRST kill slot, or pick another
   kind when fewer than 4 chunks remain; or
2. state and justify the exception in the frozen text.

It must also:
* add a kill_spec test on a directory with commits (the clamp case);
* correct the m3_killhook docstring;
* record the observed death stage (timing relative to the chunk start and the compile end), not only the plan.

Because the deviation was disclosed before review and could only make C1 easier on a count that is met anyway, I do
not require a re-run.

## 9. Scope notes for the manifest (E12 PASSED, scoped)

E12/v2 establishes the following. M3 PPO training runs (`m3_pilot.py train`; F2 L1i-r recorded pool, no-channel arm,
single-device and 4-device data parallel, with and without the count bonus; 80/160 updates) resume byte-identically
after SIGKILL at external points and at 7 write-protocol stages.

Detected:
* a truncated, a bit-flipped or a torn newest checkpoint;
* in this review, a flipped OLDER checkpoint (a full restart).

Refused, before any write:
* a different seed, bonus, device count, pool, or XLA flag set.

Scope limits, in addition to the section's "Does not establish":
* mid_update hook kills that landed in update execution were 2, both data-parallel. B1's planned mid_update fired
  during the first chunk call (compilation) of a resumed process. Single-device in-update deaths come from external
  kills and from the review's re-execution.
* Resume on a different CPU model is not refused by identity.json (F7). Bit-exactness there is not claimed.
* The orchestrator's stage labels are planned. The landed stages were verified by this review, not by the procedure
  code.

## 10. Files (this commit)

* `crucible6/docs/reviews/M3_E12v2_REVIEW.md`: this review.
* `crucible6/docs/reviews/m3_e12v2_evidence/`:
  * `recompute_e12v2.py`: independent C1-C6 recomputation and stage verification (stdlib only);
  * `recompute_summary.json`: its output;
  * `writer_process_check.py` and `writer_process_check.json`: which process wrote each kept checkpoint;
  * `kill_spec_clamp.txt`: k produced by kill_spec for mid_update per committed u (F1);
  * `reexec_b1.py`: B1 re-execution driver (ref, int with 2 new kills, older-record flip control);
  * `compare_reexec.py` and `reexec_compare.json`: comparison with the recorded B1 reference;
  * `mutate_resume.py`, `run_mutations.py` and `mutations.json`: the sensitivity check;
  * `archive_check.txt`: release digests, part02 hash, part00-head entries, SHA256SUMS re-verification.
* Raw outputs of the re-execution stay outside the repo, under /workspace/crucible6-runs/e12v2-review/. Its
  SHA256SUMS covers 369 files, and the SHA256SUMS file itself has sha256 157092df….
