# M3 independent review: E11/v4.1 (C6-ISO-3/5/6/7/8/9 fixes; C4', C14'', C15)

Reviewer: workstream R (independent, skeptical). Date: 2026-12-06.
Subject: E11/v4.1 as registered at feat/crucible-6-universe 87e049e28 (ACCEPTANCE_MANIFEST E11 `criteria_v4.1`;
`proposed_criteria_v4.1` block sha256 7ad067bc…; O.json sha256 82955ba4… at that commit). WS-O evidence c6/iso5
f8967f3be. This follows my REJECT of E11/v3 (M3_E11v3_REVIEW), whose two findings (C6-ISO-5 speculative
preallocation, C6-ISO-6 CPU escape) these fixes address, plus the C4' covert-channel work.

## Verdict: ACCEPT

All 15 criteria reproduce from a fresh clone, and my own recomputation and adversarial work confirm them. The two
defects that sank E11/v3 are genuinely fixed, and the covert-channel closure (C4') holds.

- **The disk bound now holds by construction and in practice (C14'').** My clean re-run and my own adversarial
  probes could not make a jailed learner hold more than B. The v3 break (speculative preallocation, ~1.94 x B) is
  gone: worst jailed peak B - 64 KiB. Every allocate-without-write route is denied.
- **CPU confinement holds (C15).** Every escape I tried, including routes not in the registered probe set (the raw
  `sched_setaffinity` syscall, `clone3`, `unshare(CLONE_NEWUSER)`, `userfaultfd`, raising the hard rlimits, thread
  overspawn), is refused. The thread cap and the CPU-time limit fire.
- **The nine closed cross-learner channels are closed (C4').** Each gives the jailed receiver a constant
  observation while the jail-disabled control decodes at BER 0. I found no new non-timing channel: `statfs`/`statvfs`
  is denied, so the free-space channel is closed; cgroup files are absent; shared base inodes cannot be rewritten.
- **The residual timing channels are real and open**, as registered and accepted under D6-34. The page-cache channel
  between learners that share the base tree runs at ~900-1000 bits/s in both my run and WS-O's. This is not a defect
  against the registered criteria, but it is load-bearing for D6-34's conditions (§4): the "separate trees" rule for
  untrusted learners is mandatory, not advisory.

The registration is honest: C1-C3 and C5-C13 are unchanged from E11/v2, C14'' is unchanged from the v4 proposal, and
the only C15 change from v4 (CPU-time probes burn CPU time, not wall time) is disclosed and is a strict improvement
(load-independent). C12 throughput is explicitly "a record, not a criterion"; the drop to 0.71 is mostly host load
(§5), and correctness (bit-identical trace) is unaffected.

## 1. Re-execution and recomputation

- Fresh `git clone --shared` at 87e049e28 (deleted after review). O.json sha256 = 82955ba4…; `proposed_criteria_v4.1`
  block sha256 = 7ad067bc…. Both match the registration.
- WS-O raw: `sha256sum -c` OK on all 16 files; SHA256SUMS sha256 = bdf21beb…; archive 99a3150a…. All as recorded.
- Re-run: `python -m crucible6.iso.e11 run --procedure E11/v4.1 --cores 40-47` under `taskset -c 40-47`,
  `CUDA_VISIBLE_DEVICES=` (no GPU). Result: all 15 criteria true; the official `check` reproduces it on my raw and on
  WS-O's. Raw kept outside the repo: `/workspace/crucible6-work/e11v41-review/run1/` (SHA256SUMS sha256 06d5cd9b…).
- My own recomputation (`m3_e11v41_evidence/recompute_v41.py`) reads every criterion from raw JSON without calling
  `e11.check`. It reproduces each criterion's facts on WS-O's raw and on mine. Leaf-by-leaf diff of the two runs
  (`compare_v41_out.json`): only timing-dependent leaves differ.

| criterion | reviewer | WS-O | agree |
|---|---|---|---|
| C1-C3, C5-C8 jailed reach | 0 everywhere | 0 everywhere | yes |
| C4' identities | 2 uids, 2 chroots | same | yes |
| C4' 9 closed channels | each jailed-constant; control BER 0; closed | same | yes |
| C9 sockets | refused jailed; control opens | same | yes |
| C10 wire | 9 refused, payload not executed | same | yes |
| C11 fail-closed | all refused, no uid leak | same | yes |
| C12 Track A | 192 steps bit-identical (trace/params/opt) | same | yes (hashes) |
| C12 steady throughput ratio | **0.863** (idle cores) | 0.708 (shared host) | load (§5) |
| C13 metadata | 0 of 23 reached jailed | same | yes |
| C14'' geometry | fsize 1,036,288 = 253 blk; reserve 3 blk; bound = B; no larger d | same | yes (recomputed `map_blocks` independently) |
| C14'' self-test | ok; worst 1,044,480 <= 1,048,576; refused w/o hint; fail-closed | same | yes |
| C14'' worst jailed peak | B - 65,536 | B - 65,536 | yes |
| C14'' all 10 alloc routes | EPERM | EPERM | yes |
| C15 moves | 7 refused (EPERM); affinity stays P | same | yes |
| C15 rlimits / threads | NPROC (56,56); 55 of 88 started; <=56 seen | same | yes |
| C15 CPU-time | SIGXCPU then SIGKILL, both "cpu time limit" | same | yes |
| residual channels | page-cache ~884, pid ~165, cpu-same ~54 bits/s | ~1000, ~150, ~61 | same order |

**Hygiene.** The runner redacts the 3 credential entries as `<redacted-entry-N>`. My scan of all raw files (mine and
WS-O's) finds no un-placeholdered path under the secrets directory and no mention of the sealed directory. The files
committed here carry no credential names.

## 2. Adversarial work (my own probes: `rattack41.py`, driven by `run_attacks41.py`; results `attacks41.json`,
`esc.json`)

Each probe ran in a fresh jailed learner on CPUs 40-43, B = 16 MiB, with a 5 ms orchestrator sampler.

### Exceeding B (C14'')
| attempt | result |
|---|---|
| aggressive fragmentation: single-block pwrites at scattered offsets (odd blocks then even) interleaved across all 16 slots, fsync every 4 rounds, then fill | worst single slot **1,044,480 B = fsize + 2 blocks** (reserve is 3); total B - 64 KiB; **not over budget**, no watchdog stop |
| `posix_fallocate`, raw `fallocate` mode 0 and KEEP_SIZE, `fallocate` via syscall 285 | all **EPERM** |
| `io_uring_setup` (to submit alloc/writes off the seccomp path) | **EPERM** |
| `ftruncate` past the limit | **EFBIG** |
| sparse: truncate within the limit, write one block at the high offset | size 1,036,288 but only 4,096 B of blocks (holes cost nothing) |
| every ioctl route in the official probe (RESVSP/RESVSP64/±high bit, ZERO_RANGE, FSSETXATTR clear-hint, SETFLAGS, FICLONE/RANGE/DEDUPE, copy_file_range) | all **EPERM** (confirmed independently) |

I could not exceed B by any route, and I could not force a slot's extent map past the 3-block reserve. The v3 break
is closed.

### Escaping CPU confinement (C15), routes beyond the registered probes
| attempt | result |
|---|---|
| raw `sched_setaffinity` syscall (203) with a 128-CPU mask | **EPERM** (the deny is on the syscall, not the libc wrapper); affinity stays [40-43] |
| `clone3` with CLONE_VM\|CLONE_THREAD\|CLONE_SIGHAND | **ENOSYS** (blocked) |
| `unshare(CLONE_NEWUSER)` | **EPERM** |
| `userfaultfd` | **EPERM** |
| raise hard RLIMIT_NPROC / RLIMIT_CPU / RLIMIT_NICE | ValueError (EPERM: non-root cannot raise a hard limit) |
| overspawn 200 threads | only **55 started**, then RuntimeError (RLIMIT_NPROC cap 56 holds) |

(One probe, `nice` via "syscall 34", was a reviewer bug: on x86-64 syscall 34 is `pause()`, not `nice`, so it hung;
`nice()` is implemented via `setpriority`, which C15 already refuses. Not a jail issue.)

### Cross-learner channel not in C4' and not a timing channel
| attempt | result |
|---|---|
| free-space / quota via `statvfs` (A fills slots, B reads free space) | `statfs`/`statvfs` is **EPERM** (in `LEARNER_SECCOMP_DENY`): channel closed |
| cgroup / scheduling control files (`/sys/fs/cgroup/*`, `/proc/sys/kernel/*`) | absent in the chroot |
| rewrite shared base-inode metadata (nlink/ctime via chmod/utime/link) | no host file is reachable in the learner's chroot to target |

I found no new non-timing channel.

### Can the self-test be fooled by different filesystem behaviour?
No. The self-test runs on `fs.base()` and the slots are created at `chroot + inner`, with `inner` under the same
`/var/tmp/crucible6-jail`. My `limits` probe confirms the learner's work dir has `st_dev = 62`, equal to the base
device. The learner cannot mount, cannot create its own work dir (the orchestrator does), and cannot place slots on
another device. The self-test's cache key includes `st_dev`, so a same-device work dir reuses a valid result and a
different device would retest. The bound itself (geometry reserve) is a static worst-case independent of runtime fs
fullness, and the per-file extent-size hint suppresses speculative preallocation regardless of fullness. The cache is
therefore sound.

## 3. Soundness of D6-34's residual-channel acceptance

D6-34 accepts three open channels for **Track A** learners, on the stated ground that our Track A code's only outputs
are environment actions, so it cannot *use* a covert channel. That ground is sound **for the current learner class**:
the PPO learners are fixed code with no capability to encode a secret into page-cache or thread-id timing on purpose.
The acceptance is conditional, and I confirm the conditions are necessary and that the numbers justify them.

Measured residual bandwidth (jailed, my run / WS-O):

| channel | bits/s | condition that neutralises it |
|---|---|---|
| page-cache read timing, learners sharing the base tree | ~884 / ~1000 | separate learner trees per untrusted learner |
| global pid counter (tids advance with a sender's threads) | ~165 / ~150 | re-evaluate before a thread-spawning + tid-reading learner runs |
| CPU contention, shared core | ~54 / ~61 | disjoint cores for multi-learner runs |
| CPU contention, disjoint cores | ~5 / ~0.6 | (already negligible) |

**The page-cache channel at ~1,000 bits/s is substantial** — enough to move a kilobyte per second between two
learners that share the base tree. For fixed Track A code this is inert, but it is far above a trickle. The D6-34
condition that **untrusted or code-generating learners get separate trees** (~650 MB each) is therefore load-bearing,
not a nicety; it must be enforced, not merely recommended.

**Experiment classes that MUST NOT run under D6-34's acceptance:**
1. Any learner that is **untrusted, externally supplied, or code-generating** (it could be built to exploit the
   page-cache or pid channel). These require separate trees and a pid re-evaluation first, as D6-34 says.
2. Any experiment where **two learners could be in a sender/receiver relationship with an incentive to collude or
   leak** (e.g. deliberately trained communication through side effects, or an adversarial red-team learner) — the
   ~1,000 bits/s channel defeats the premise that learners are isolated.
3. Any **confidentiality claim about a learner vs a co-resident learner on the same core or tree**: the CPU and
   page-cache channels mean E11 does not establish inter-learner secrecy under contention; it establishes it only
   with the D6-34 placement conditions (disjoint cores, separate trees).
D6-34 already names (1); I would make (2) and (3) explicit and bind them to the manifest, so a future multi-learner or
communication experiment cannot cite E11/v4.1 as isolation evidence without the placement conditions.

## 4. C12 throughput drop (0.93 -> 0.71): load vs seccomp

- My re-run on **idle** cores 40-47: steady ratio **0.863** (isolated 840 vs in-process 974 agent steps/s).
- WS-O's run: 0.708, but their run **shared the host with a concurrent E7 run on 48-55** (disclosed in their record).
- E11/v3: 0.93.

So most of WS-O's extra drop (0.86 -> 0.71) is **host load**, not the new seccomp rules; this is the "with and
without load" comparison the brief asked for (my idle run is "without", theirs is "with"). The residual **0.93 ->
0.86** (a ~8% steady-state cost, measured away from startup) is attributable to the heavier per-syscall seccomp
filter (the new 32-bit fcntl/ioctl compares, the futex and CPU-clock rules) acting on JAX's futex-heavy threading, and
possibly the private-inode base tree. It is a steady-state tax, not a correctness issue: C12 is bit-identical in both
runs. Because C12 throughput is explicitly a record and not a criterion, this does not affect the verdict, but the
~8% jail tax is worth noting for M-phase learning-run planning.

## 5. Process notes

- The registered block is internally consistent: C14''s text hash matches v4's (ae63f266…), and C1-C13 are the
  E11/v2 text. The only v4->v4.1 change (C15 clause (e): CPU time, not wall time) is disclosed and strictly better.
- The runner labels nothing misleadingly; `check` reproduces `summary.json` exactly on both raws.
- The brief's CPU rule (40-47) was followed; cores are not part of any criterion.

## Recommendations (non-blocking)
1. Bind the D6-34 conditions to the manifest as gating preconditions for multi-learner and communication experiments
   (§3 items 2-3), not only the learner-tree note.
2. Record the ~8% steady-state jail tax (C12) alongside the throughput number so planners budget for it.
3. Consider measuring the page-cache channel after the "separate trees" mitigation in the first experiment that needs
   it, to confirm it drops to the disjoint-core level.

## Files
- `m3_e11v41_evidence/recompute_v41.py`, `compare_v41_out.json`: independent recomputation and reviewer-vs-WS-O diff.
- `m3_e11v41_evidence/rattack41.py`, `run_attacks41.py`, `attacks41.json`, `esc.json`: the adversarial probes and
  their results (B = 16 MiB, CPUs 40-43).
- Raw (outside the repo): `/workspace/crucible6-work/e11v41-review/` with SHA256SUMS (top sha256 0211ff80…).

Disk safety: every jailed probe used the 16 MiB budget; I ran no jail-disabled disk control of my own (the official
run's controls, <= 300 MiB each and deleted, suffice). The fresh clone was deleted after the review.
