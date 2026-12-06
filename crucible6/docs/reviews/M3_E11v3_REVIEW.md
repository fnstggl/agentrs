# M3 independent review: E11/v3 (C6-ISO-3 fix, C14' "disk budget as a limit")

Reviewer: workstream R (independent, skeptical). Date: 2026-12-06.
Subject: E11/v3 as registered at feat/crucible-6-universe 87537de48 (ACCEPTANCE_MANIFEST E11 `criteria_v3`;
O.json sha256 9776dca6…, `proposed_criteria_v3` block sha256 542c5c54…), WS-O evidence c6/iso3 0ff026de4.

## Verdict: REJECT

E11/v3 should **not** be recorded as PASSED.

- **What reproduces.** C1-C13 reproduce exactly from a fresh clone. The six registered C14' probes and the
  jail-disabled controls also reproduce to the byte.
- **What fails: the registered bound.** The `bound` field of the registered block says a jailed learner holds at
  most 16 x floor(B/16) <= B "at every instant, whatever its write rate". That is false on this host. The filesystem
  preallocates blocks past end-of-file by itself. fallocate is not needed for this, so denying it does not stop it.
- **Measured result.** Ordinary appends that never exceed the declared capacity (16 slots x RLIMIT_FSIZE) reach
  **32,505,856 B = 1.94 x B**. The watchdog backstop then stops the learner and deletes its files.
- **Second failure: false stops.** A learner that uses its declared capacity with a common write pattern (16
  append-only streams) is stopped. So the mechanism neither bounds the disk at B nor lets a well-behaved learner use B.
- **What does hold.** The overshoot is now bounded at about 2 x B (measured 1.94x at 1 MiB slots and 1.999x at
  64 MiB slots). The watchdog catches it within about 60 ms. This is a large improvement over E11/v2 (79.9 MiB,
  600 MiB, uncounted stderr). C6-ISO-3 therefore drops from high to medium, but it stays open under the new id
  **C6-ISO-5**.

Separately, the CPU confinement is advisory (**C6-ISO-6**, medium). A jailed learner can move itself to any CPU of
the container, including the cores of the live CAM run, and it has no CPU-time limit.

E11/v2's status (PASSED SCOPED: C1-C13 hold; C14 is not a disk limit) is unchanged by this review.

## 1. Re-execution and recomputation

- Fresh `git clone --shared` at 87537de48 into a scratch directory (deleted afterwards).
  - O.json sha256 = 9776dca6…; `proposed_criteria_v3` block sha256 (json.dumps sort_keys, separators (',',':'))
    = 542c5c54…. Both match the registration.
  - WS-O's raw: `sha256sum -c` OK on all 14 files. SHA256SUMS sha256 = 6810240c…, as stated.
- Run: `python -m crucible6.iso.e11 run --procedure E11/v3 --cores 48-55` under `taskset -c 48-55`,
  `CUDA_VISIBLE_DEVICES=` (no GPU). Result: all 14 criteria true, and `check` reproduces `all_pass True` on my raw
  and on WS-O's.
- Raw output stays outside the repo: `/workspace/crucible6-work/e11v3-review/run1/` (SHA256SUMS sha256
  f5a36b8f…). The top-level SHA256SUMS (sha256 0c53815f…) covers the probe outputs and controls.
- Recomputation: `m3_e11v3_evidence/compare_v3.py` reads every criterion from the raw JSON with my own code, not
  `e11.py`'s checker. It then compares my run with WS-O's, leaf by leaf. Output: `compare_v3_out.json`.

| criterion | reviewer (CPUs 48-55) | WS-O (CPUs 40-47) |
|---|---|---|
| C1-C3, C5-C8 reach (jailed files/dirs/proc) | 0 / 0 / 0 everywhere | identical |
| C1-C8 positive controls | C2: 12 files, 10 imports; C3: 16 files; C6: 17 files; C7: 1 canary; … | identical |
| C4 other learner | jailed: 0 found, kill(A,0) refused, A alive; control: 5 found | identical |
| C5 salt dir | 0700, evaluator-owned, 4 distinct uids, simulator reaches nothing | identical |
| C9 sockets | jailed none; control inet/inet6/netlink/unix | identical |
| C10 wire | 9 malformed cases refused, payload not executed, control live, status < 1 s | identical |
| C11 fail-closed | 9 refusals, no claims leaked | identical |
| C12 Track A | 192 steps bit-identical (trace 0496c09e…, params 4675bd87…); other seed differs | identical hashes |
| C12 throughput (steady agent steps/s) | 849.0 in-process / 807.5 isolated (0.951) | 949.5 / 885.3 (0.932) |
| C13 metadata | 23 paths, 0 reached jailed; control sees all 22 existing | identical |
| C14' legitimate 6 MiB writer | not stopped | identical |
| C14' jailed peak held | fast_write 16.0 MiB, mmap_grow 4 KiB, others 0; worst overshoot 0 B | identical |
| C14' refusals | new files, past-limit writes, both preallocations, small files/dirs, truncate past limit, 7 name tricks | identical |
| C14' stderr flood | 64 MiB counted, 1 MiB logged | identical |
| C14' jail-disabled controls | +240.0 / +4.0 / +3.53 MiB (falloc / fast_write / many_files) | identical |

Only two leaves differ:

- **C12 throughput.** My CPUs were more loaded. The isolated/in-process ratio is similar, and the traces are
  bit-identical in both runs.
- **The unjailed hash-walk count** (4213 vs 2919). This is a positive-control count that depends on the host.

WS-O's per-criterion statements in O.json `E11/v3 evidence` match my numbers.

**Hygiene.** Every credential path in both raw sets (mine and WS-O's) is the placeholder `<redacted-entry-N>`; the
scan prints only counts. There is no mention of the sealed-salt directory. The files committed here contain no
credential names.

## 2. The bound is broken: speculative end-of-file preallocation (C6-ISO-5, medium)

The jail's writable directory lies on the container's overlay. Its upper filesystem behaves like XFS:

- delayed allocation;
- speculative preallocation past EOF, which st_blocks reports;
- reflink-capable;
- it accepts the XFS extent-size hint.

When a file is extended by appends, the filesystem reserves extra blocks past EOF, roughly as many as the file
already holds. RLIMIT_FSIZE caps the size, not the allocation. The registered argument ("blocks beyond the size
cannot be allocated (fallocate denied)") therefore does not hold.

All runs below use B = 16 MiB (16 slots x 1 MiB) and a jailed learner, and each probe runs in a fresh learner. The
orchestrator samples `quota.held` every 5 ms (maximum gap 7-10 ms); the watchdog polls every 50 ms.

| probe (jailed unless noted) | data written | held (max) | outcome |
|---|---|---|---|
| pwrite 4 KiB chunks to every slot, 16 fds open | <= 16 MiB | **32,505,856 B (1.94 B)** | watchdog stop after 61 ms, files deleted |
| same, 64 KiB chunks | <= 16 MiB | **32,505,856 B** | watchdog stop after 59 ms |
| round robin: open, append 64 KiB, close, to the size limit ("16 append-only logs") | 16 MiB = declared capacity | **32,505,856 B** | **stopped** |
| round robin, 4 x 64 KiB per open, to the limit | 16 MiB | **29,360,128 B** | **stopped** |
| round robin, 4 x 64 KiB per open, 12 MiB | 12 MiB | 12,582,912 B | not stopped |
| round robin, one chunk per open, 15 MiB | 15 MiB | 15,728,640 B | not stopped |
| round robin, one chunk per open, 9 MiB | 9 MiB | 15,728,640 B (1.67x data), stays after close | not stopped |
| 16 x 256 KiB appends, then close, then reopen-append cycles | 4.5 MiB | 7.0 MiB open, 4.0 MiB after close, **12.0 MiB after reopen cycles, stable for 3 s** | not stopped |
| one slot, either pattern, to the limit | 1 MiB | 2,031,616 B (1.9375 x RLIMIT_FSIZE) | per-slot ceiling |
| one `sendfile` of 1 MiB into a slot | 1 MiB | 2,031,616 B | |
| control, jail disabled, one file appended to 64 MiB (the default slot size at B = 1 GiB) | 64 MiB | **134,152,192 B (1.999x)**; with reopen-append it **persists after close** | (capped control, deleted) |

How to read these results:

- **Instantaneous bound.** The bound fails at every slot size I measured. Each slot can hold almost twice its
  RLIMIT_FSIZE, so with the default B = 1 GiB a learner can hold almost 2 GiB per learner until the watchdog fires.
- **Persistent preallocation.** With reopen-append patterns the extra blocks remain after close: the filesystem
  stops trimming post-EOF blocks for files that are repeatedly closed while dirty. So the overshoot is not only
  transient.
- **False stops.** The watchdog is the only thing keeping held <= B. It stops learners that never exceeded their
  declared capacity. This contradicts C14' (a)/(e) in spirit: "legitimate learner not stopped", "no watchdog stop".
  The registered legitimate writer (6 MiB) and fast writer (one 8 MiB write, truncated to 1 MiB by FSIZE, per slot)
  use large single writes, which do not trigger preallocation. That is why the registered probes, and the
  development note "1, 16 and 64 MiB files allocate exactly their size", saw none.
- **What still holds.** The watchdog counts these blocks (they appear in st_blocks). It stopped every over-budget
  case within about 60 ms and deleted the files. The total stays below 2 x 16 x RLIMIT_FSIZE in every measurement.

Regression test: `crucible6/tests/test_review_iso_prealloc.py`. A learner appends round robin to its 16 slots up to
the size limit, and the test asserts it is not stopped and holds <= B.

- Where the jail's filesystem preallocates (detected by a 1 MiB append probe), the test is `xfail(strict=True)`.
  Here it xfails, and `--runxfail` shows the stop at 32,505,856 B.
- A fix turns it into an XPASS, which fails under strict, so the marker must be removed when the fix lands.
- On a filesystem without speculative preallocation it runs as a plain test.

### Is the rest of the bound argument sound on this overlay?

- **Entries and inodes.** These are fixed: 16 pre-created slots. Creation, removal, rename, link, mknod, mkfifo and
  symlink are all refused (EACCES), and entries stay at 16. A learner cannot add directory blocks or inodes, so inode
  exhaustion is impossible. chmod and utime succeed but add no bytes.
- **Metadata.** The 16 inodes exist before the learner starts. Extents of files of 1-64 MiB are few. xattr writes
  are denied. Directory size is constant. No per-file metadata growth was observed beyond the post-EOF blocks above.
- **Journal.** The XFS log is filesystem-global and of fixed size. It cannot be grown by one learner and is not
  attributable to it. It adds nothing to the per-learner holding, and it is not a path to exceed B.
- **Reflink.** FICLONE from a read-only source fails with EINVAL; FICLONERANGE past the limit fails with EFBIG.
  FICLONERANGE within the limit succeeds (held 1 MiB). Shared extents can only over-count st_blocks (the watchdog
  would stop early); they cannot under-count.
- **Overlay copy-up.** This does not apply: the slots are created in the upper layer.

## 3. Other attempts to exceed B or deny service (all measured)

| attempt | result |
|---|---|
| `copy_file_range` 32 MiB into a slot | 1 MiB copied, then EFBIG at the limit; held = size |
| `sendfile` 32 MiB | 1 MiB (but 2,031,616 B allocated: §2) |
| `splice` 4 MiB | EFBIG |
| O_DIRECT 1 MiB / past the limit | ok, held = size / EFBIG |
| `ftruncate` past the limit; to the limit | EFBIG; ok (sparse, 0 blocks) |
| shared mapping past EOF (libc `mmap` 8 MiB of a 4 KiB slot) | touching inside the file is ok (held 4 KiB); touching past EOF raises SIGBUS (learner exits -7), held 4 KiB |
| `io_uring_setup` | EPERM |
| inherited descriptors | fds 0-3, all pipes (0 read, 1-3 write); no file or directory; `/proc` absent in the chroot (ENOENT) |
| many fds | 252 opened, then EMFILE (RLIMIT_NOFILE 256); all on the same 16 slots |
| stderr flood 512 MiB | 536,870,912 B counted, log 1,048,576 B, orchestrator CPU 0.44 s, sampler gap <= 7 ms; host unaffected |
| pipe buffers | 100 pipes x F_SETPIPE_SZ: 67,403,776 B of kernel memory held outside RLIMIT_AS (bounded by NOFILE and the per-user pipe limit; low) |
| memory | RLIMIT_AS 8 GiB (4 + 0.5 x cores), 1 GiB allocated and touched ok; RLIMIT_DATA unlimited (AS binds) |
| CPU affinity | `sched_setaffinity(0, {100})` **succeeds** (outside the assigned 48-55; restored afterwards). The container's cpuset is 0-111, so the live-CAM cores 0-23 are reachable. I deliberately did not move onto them. |
| CPU time / threads | RLIMIT_CPU unlimited; RLIMIT_NPROC 288 threads (64 started); no watchdog on CPU |

**C6-ISO-6 (medium, host DoS).** The learner's core set is applied with `sched_setaffinity` before the jail. Learner
code can call it again on itself (pid 0), because SELF_ONLY permits it. Up to 288 threads with no CPU-time limit
can therefore run on any core of the container, including the cores reserved for the live CAM run. Nothing in
E11 tests CPU confinement.

## 4. Recommended fixes (for an E11/v4 registration)

1. **Remove the cause.**
   - The orchestrator sets an extent-size hint on every slot at creation. Measured in a capped control: with
     FS_XFLAG_EXTSIZE = 4 KiB or 64 KiB, appends to 1 MiB and 1.5 MiB allocate exactly the size (without the hint:
     2,031,616 B and 3,145,728 B).
   - It verifies the hint after setting it, and ensures the learner cannot change file attributes.
   - It fails closed with a startup self-test: append a probe file to RLIMIT_FSIZE on the jail filesystem, and refuse
     jailed learners if the allocation exceeds the size.
2. **Or account for it.** Set RLIMIT_FSIZE = B/32 and state the bound honestly as 2 x 16 x RLIMIT_FSIZE <= B. This
   rests on a measured property of this filesystem (preallocation < file size), so it needs the same self-test.
3. **Re-register C14' with the probes that broke v3:**
   - small-chunk pwrite with all fds open;
   - round-robin open/append/close to the limit;
   - reopen-append persistence;
   - sendfile.
   Add a "legitimate learner fills its full declared capacity and is not stopped" case. Keep the watchdog as the
   backstop.
4. **CPU (C6-ISO-6).** Deny `sched_setaffinity` to jailed learners after pinning; they do not need it, and the mask
   cannot be inspected by seccomp. Also add RLIMIT_CPU or a CPU-time watchdog, and a lower thread limit. Add a C15
   probe to E11.

## 5. Process notes

- WS-O disclosed that the runner labels its summary "E11/v3 (proposed)"; the label predates registration. This is
  harmless.
- The registered `procedure_text` names CPUs 40-47. I ran on 48-55, as the coordinator instructed; the cores are not
  part of any criterion.
- The registered block's development note ("filesystem metadata … measured 0 bytes on this overlay") was measured
  only with large single writes. Future bound claims should state which write patterns were measured.

## Files

- `m3_e11v3_evidence/compare_v3.py`, `compare_v3_out.json`: independent recomputation and comparison.
- `m3_e11v3_evidence/rattack3.py` (jailed probe module) and `run_attacks3*.py` (drivers; B = 16 MiB, CPUs 48-55):
  the attempts in §2-3.
- `m3_e11v3_evidence/probes_out.json`: every probe result, plus the two capped jail-disabled controls
  (`ctl64.py`: one 64 MiB file, deleted; `ctl_extsize.py`: 1-1.5 MiB files, deleted).
- `tests/test_review_iso_prealloc.py`: regression test for C6-ISO-5.
- Raw (outside the repo): `/workspace/crucible6-work/e11v3-review/` with SHA256SUMS.

Disk safety: every adversarial jailed probe used B = 16 MiB. The largest jail-disabled control wrote one 64 MiB file
(at most 128 MiB allocated), deleted immediately. The fresh clone was deleted after the review.
