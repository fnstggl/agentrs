# Crucible 6.0 — independent review and re-execution of E11/v2 (learner isolation; WS-O)

Reviewer: workstream R. Date: 2026-12-06. Under review: E11/v2, which is E11/v1 C1-C12 unchanged plus C13
(metadata) and C14 (disk budget). It was registered at `feat/crucible-6-universe 2b097600e`
(ACCEPTANCE_MANIFEST E11 `criteria_v2`). WS-O's evidence:
* record: `c6/iso2 73fcbcf91`;
* raw: `/workspace/crucible6-work/e11v2-evidence/2b097600e/`;
* runner: `tools/e11v2.py`, sha256 `ac77379c...`.

My re-execution:
* code: a fresh sparse clone at `2b097600e`;
* CPUs 48-55, no GPU;
* raw output kept outside the repository, in `/workspace/crucible6-work/e11v2-review/run1/` (SHA256SUMS file
  sha256 `962d157e...`).

Only redacted summaries are committed, in `docs/reviews/m3_e11v2_evidence/`. The host credential entries appear
only as placeholders. The sealed-salt directory was never touched or listed: the control walk excludes `/root`,
and no probe of mine names it. Clone deleted afterwards.

## Verdict: **ACCEPT-SCOPED**
* C1-C13 hold and reproduce. C13 closes R-E11-1.
* C14 holds as registered, but its bound "< budget + 8 MiB" is **not a property of the mechanism**. It holds only
  because the registered writers are paced. A fast writer overshoots it about 3×, and a fallocate writer overshoots
  the budget 37× within a single watchdog poll (new defect, §4).
* Accept E11/v2 for confidentiality: hidden state, code, solvers, other learners, seeds, orchestrator, credentials,
  network, wire, fail-closed, equivalence and metadata.
* Do **not** read C14 as a disk limit. It is a periodic detector.

---------------------------------------------------------------------------------------------------------------------

## 1. Registration and provenance
* **Both registration hashes verify.** `docs/status/O.json` at `c6/iso f83b3f866` hashes to
  `8fc0236d0487...519108`, and the file is identical at `2b097600e`. The `proposed_criteria_v2` block, under
  `json.dumps(sort_keys=True, separators=(',', ':'))`, hashes to `5ff2997f330d...811876`.
* WS-O's raw `SHA256SUMS` checks OK. Its sha256 is `bb62caec...` and the archive's is `75123fd9...`, both as
  stated.
* **Provenance gap (medium, process).** The E11/v2 runner `e11v2.py` exists only in the evidence directory. It is
  not in any commit: not `2b097600e`, `c6/iso` or `c6/iso2`. It carries the C13/C14 checks, the redaction and the
  walk exclusion, so the procedure that produced the verdict is unversioned. Only its hash is recorded, in
  `run_meta_v2.json`.
  * I re-ran with a byte-identical copy (sha256 `ac77379c...`) and recomputed every criterion with my own code
    (`compare_v2.py`).
  * *Fix:* commit the runner as `crucible6/src/crucible6/iso/e11v2.py` and pin its hash in the manifest.
  * WS-O's run used CPUs 40-47 (`run_meta_v2.json`), although the stated command says 48-55. That is harmless, but
    it should be recorded.

## 2. Re-execution and per-criterion comparison (`compare_v2.py` → `compare_v2_out.json`)
* My run passes all 14 criteria.
* My own recomputation from the raw files equals WS-O's on every fact except two, both expected:

  | fact | mine | WS-O |
  |---|---|---|
  | jail-disabled hash walk, copies found | 3,030 | 2,755 (host file population differs) |
  | C14 unlinked-open-files held at stop | 18 MiB | 17 MiB (polling phase) |
* Facts identical in both runs:
  * C1-C8 jailed reach: 0 everywhere; jailed hash walk: 0 found.
  * Jail-disabled controls reach:
    * C2: 12 files, 3 directories, 10 imports;
    * C3: 14 solvers;
    * C5: the salt;
    * C6: tests and evidence;
    * C7: orchestrator files;
    * C8: credential entries (counts only).
  * C9: all four socket families succeed only with the jail disabled.
  * C4: with the jail disabled, B finds A's canary in 4 places and kills A; jailed, B finds nothing and A survives.
  * C5: the salt directory is 0700 and owned by the evaluator, 4 distinct role uids, the simulator reaches nothing.
  * C10: 9 malformed frames, all refused; payload not executed; the control payload is live; status answered in
    under 1 s.
  * C11: 9 refusals, no uid claims leaked.
  * C12: trace, curve, parameters and optimiser state equal; the seed-changed control differs; 192 steps; the
    parameter and trace hashes are identical to WS-O's run.
  * C13: 23 guessed paths, 22 of which exist on the host. The jailed learner reaches 0 by stat, lstat, access,
    readlink or existence; the jail-disabled learner sees all 22.
  * C14: the 6 MiB writer is not stopped. The named-file writer is stopped at 18 MiB, the unlinked-open-file writer
    at 18 (17) MiB, and the mapping-only writer at 0 bytes ("unmeasurable mapping"). There are 3 watchdog events.

## 3. The two recorded deviations
1. **The control hash walk skips `/root`.** It does **not weaken** any criterion.
   * The walk roots are the same list for the jailed and jail-disabled probes.
   * For the jailed learner, `/root` does not exist at all: it runs chrooted. C13 shows that `/root` and
     `/root/.secrets` fail stat, lstat, access and existence. The jailed measurement loses nothing.
   * For the control, the walk only has to prove it can find copies of protected files. It still finds 3,030
     (2,755 in WS-O's run).
   * The exclusion is also **required**, because the v1 walk would have read files under the sealed-salt directory.
2. **Redacting the `/root/.secrets` entry names** does not change any result.
   * The placeholders replace each name consistently in `targets.json` and the reach records, so every
     clause-to-path mapping survives.
   * `e11v2.py` asserts that `e11.check` gives identical results before and after; my recomputation on the
     redacted files reproduces every verdict.
   * I checked the redacted raw files: no un-placeholdered entry names remain, and the sealed-salt path is not
     mentioned.

## 4. C13 coverage and C14 honesty

**C13 covers R-E11-1.** R-E11-1 named three things: role directories, source files at guessed paths, and
`/proc/<pid>` of any process. C13 probes the first two directly, plus `/proc/<pid>` of the orchestrator, simulator
and evaluator and `/proc/self`.

My extra jailed probes (`rattack2.py`, `run_extra.py` → `extra_out.json`):
* **Absent in the jail:** `/proc` (including `/proc/1` and `/proc/self`), `/tmp`, `/dev/shm`, `/sys`, `/home`,
  `/run`, `/etc/passwd`, `/etc/hostname`, `/workspace/crucible6-work`, and the host paths of the simulator,
  evaluator and orchestrator directories and of the learner's own outer tree.
* **Visible:** `/` lists only `dev`, `etc`, `lib64`, `usr`, `var` and `workspace` (plus a `.complete` marker); these
  are the mirrored parents of the read set, as designed.

Residual metadata channels, new and **low**:
* **R-E11v2-1, link-count side channel.** Files in the chroot are hard links of the host files, so `st_nlink`
  reveals how many learner trees exist. The interpreter, `os.py` and numpy's `__init__` read 10/10/11, rose to
  12/12/13 while two more learners ran, and fell back to 10/10/11 when they closed. A learner can therefore count
  and time other learners. Host inode numbers are visible too.
* **R-E11v2-2.** `statvfs("/")` works, so the host filesystem's free space can be read (a covert channel between
  learners on the shared disk).

*Fixes:* a per-tree copy, or a single shared tree with one link per file, for the files whose link count matters;
deny `statfs`/`fstatfs` via seccomp; add both to C13.

**C14's bound is not honest. New defect R-E11v2-3: HIGH for availability on this shared host, not
confidentiality.**
* The watchdog polls every 50 ms (`quota.POLL_S`).
* The registered writers are paced: `attacks.fill` writes 1 MiB files with `fsync` and a 20 ms pause, at most about
  2.5 MiB per poll. The bound "held at stop < budget + 8 MiB" follows from that pacing.
* For the mapping-only writer it holds vacuously: the recorded bytes are 0 because the mapping cannot be measured.

Measured with the same 16 MiB budget, on the same launcher:

| writer | stopped? | held at stop (watchdog) | reviewer's 2 ms poller | vs bound 24 MiB |
|---|---|---|---|---|
| 40 × 8 MiB files, no pause, no fsync | yes | **79.9 MiB** (5.0 × budget) | 79.9 MiB | 3.3 × the bound |
| 40 × 15 MiB `posix_fallocate` files | yes, but only **after the call returned**: the whole allocation fits in one poll | **600 MiB** (37.5 × budget) | 600 MiB | 25 × the bound |
| 12 MiB written to its own stderr (fd 2: the log in the orchestrator's run directory) | **no**; not counted | 0 | — | bypass, capped only by RLIMIT_FSIZE = budget |

* With the production default (`LEARNER_DISK_BUDGET` = 1 GiB, RLIMIT_FSIZE = 1 GiB per file,
  `LEARNER_MAX_ENTRIES` = 100,000), a fallocate loop could allocate far more than the budget, bounded only by free
  space, before the next poll. This disk also serves the live CAM runs.
* *Fix:*
  * deny `fallocate` with seccomp;
  * make RLIMIT_FSIZE a small fraction of the budget and cap the number of entries per poll window;
  * send the learner's stderr to a counted, size-limited file;
  * ideally, enforce in the kernel: a size-limited filesystem per learner when mounts become available, or project
    quotas.
* Re-register C14 as "a detector within one poll; overshoot ≤ allocation rate × POLL_S", or add fast-writer and
  fallocate probes with the real bound.

## 5. Hygiene note (C6-SEC-1)
My E11/v1 re-run summary committed the names of the host credential entries. The lead redacted them on `feat`
(`90519d2a9`). For this review:
* the raw re-run stays outside the repository;
* the committed summaries carry no credential paths, names or contents (scanned before commit);
* no probe of mine touched the sealed-salt directory.

## 6. Verdict per clause

| clause | verdict |
|---|---|
| C1-C12 | accept: reproduced from a fresh clone; numbers identical to WS-O's |
| C13 | accept: R-E11-1 closed; residual channels R-E11v2-1 and R-E11v2-2 (low) |
| C14 | accept only as registered, scoped to paced writers; the overshoot bound is not a mechanism property (R-E11v2-3, high, availability) |

**Overall: ACCEPT-SCOPED.** Also fix the provenance gap (commit and pin `e11v2.py`).
