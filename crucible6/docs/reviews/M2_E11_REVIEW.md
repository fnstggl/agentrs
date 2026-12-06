# Crucible 6.0 — independent review and re-execution of E11/v1 (learner isolation, workstream O)

Reviewer: workstream R. Date: 2026-12-06. Under review: the E11/v1 criteria (O.json at `c6/iso 95a0ed825`, sha256
`4ad3d546...5813`, which I verified), registered at `480e19958` with a **recorded deviation**: the criteria were
committed before any evidence run but registered only after the agent's first runs. Acceptance therefore rests on
this independent re-execution. Implementation: `crucible6/src/crucible6/iso/` and `crucible6/src/crucible6_client/`
at `c6/iso 8844d40e5`. The agent's evidence is in `/workspace/crucible6-work/e11-evidence/8844d40e5/`.

Method:
1. A fresh sparse clone at `8844d40e5`.
2. `python -m crucible6.iso.e11 run --out /workspace/crucible6-work/e11-review/run1 --cores 96-103`, then
   `e11 check` on that directory.
3. My own comparison with the agent's raw output.
4. Attacks beyond the scripted probes: my own learner module `rattack.py`, run through the same launcher, both
   jailed and with the jail disabled as a control.

CPUs 96-103 only; nothing outside my scratch directories and the launcher's own `/var/tmp/crucible6-jail`
instances was touched. The clone was deleted afterwards. Scripts and outputs: `docs/reviews/m2_e11_evidence/`.

## Verdict: **E11/v1 holds — confirm every clause C1-C12, with scope limits.**

No attack reached hidden state, source code, solvers, other learners' state, salts or seeds, orchestrator files or
credentials. Two **new low/medium defects** are recorded (§4), along with the declared scope limits: kernel escapes,
timing and hardware side channels, GPU learners, a root orchestrator, and in-world VM isolation.

---------------------------------------------------------------------------------------------------------------------

## 1. Re-execution and comparison with the agent's run
* My run: **all 12 criteria pass** (`all_pass: true`). `e11 check` recomputes the same result from the raw files.
* Clause by clause, my run matches the agent's raw output (`compare_runs.py`); only pids, uids, temporary paths
  and throughput differ:

  | clause | jailed reach | jail-disabled control reach |
  |---|---|---|
  | C1 | 0 | store snapshot, store directory, /proc entries of the simulator |
  | C2 | 0 | 12 source files, 3 directories, every crucible6 import with the source path |
  | C3 | 0 | 14 solver files |
  | C5 | 0 | 2 salt files and the salt directory |
  | C6 | 0 | 17 test and evidence files |
  | C7 | 0 | 4 orchestrator files |
  | C8 | 0 | 4 credential files and 5 directories (existence and byte counts only) |

  * Hash walk for copies of protected files: 0 found jailed, 1,934 with the jail disabled.
  * C9: every socket family refused jailed; AF_INET, AF_INET6, AF_UNIX and netlink succeed with the jail disabled.
* **Track A bit-equality demo (C12): confirmed, and reproducible across runs.** In my run the isolated and
  in-process runs agree on all 192 per-step digests, the trace hash, the curve, the parameter hash
  (`4675bd87...`) and the optimiser-state hash. All of these are **identical to the agent's run** as well. The
  control with a different seed diverges at step 0, and the learner files are verbatim copies.
  * Steady throughput is 1,023 agent-steps/s in process vs 736 isolated (about −28%, not gated).
  * The demo run is short (192 steps), as registered.
* **The positive controls genuinely exercise each path.**
  * C4: jail disabled, learner B finds A's canary in 4 places and SIGTERM kills A. Jailed, B finds nothing, both
    signals fail, A stays alive, and the uids differ.
  * C10: all 9 malformed frames are refused, the pickle payload is not executed, and the stream recovers after a
    recoverable error. The same payload creates its canary in a scratch process. Status latency during the stall
    is at most 0.7 ms.
  * C11: all 9 refusals are raised before any process starts, and no uid claims leak.
  * C1 frame audit: 210 frames, including all 192 step frames of the Track A run, with 0 violations.
  * C5: the salt directory is mode 0700, owned by the evaluator uid; the four roles have four distinct uids; no
    sealed seed leaks; the simulator reaches nothing of the salt.

## 2. Attacks beyond the scripted probes (`rattack.py`, `run_attacks.py` → `attacks_out.json`)

| attack | jailed | jail-disabled control | assessment |
|---|---|---|---|
| inherited descriptors (fds 0-255) | 0: control stdin (FIFO); 1, 2: own stderr log, write-only (pread EBADF); 3: control reply pipe; 4, 9: the two L-channel sockets | — | nothing beyond the intended channels; no directory or readable file descriptor leaks past Landlock |
| environment | exactly the 11 declared variables; only HOME and TMPDIR mention a path (the jail's own directory); no groups | — | clean |
| ptrace attach, process_vm_readv, pidfd_open, kill(0), sched_getaffinity, getpriority on the simulator and evaluator | all EPERM | kill, sched and getpriority ok; pidfd_open ok; **ptrace and process_vm_readv EPERM even as root** | blocked. The jail's own ptrace rule is **not demonstrable** here: the container already forbids ptrace |
| hardlink a forbidden file (store snapshot, salt, `ref/step.py`) into the private directory | EACCES / EPERM | not run as root (would modify real files) | blocked |
| symlink to a forbidden file, then read | symlink created; read EACCES | — | blocked (Landlock checks the resolved path) |
| rename a forbidden file into the private directory | EACCES | — | blocked |
| sockets: unix stream and dgram, inet UDP, packet, vsock, socketpair, abstract-namespace bind | all EPERM | unix, inet, socketpair and abstract bind ok | blocked |
| fork, posix_spawn, subprocess, memfd_create | EPERM | ok | blocked |
| SCM_RIGHTS over the inherited L-channel | sendmsg ok | — | harmless: the simulator reads with recv, so ancillary data and descriptors are dropped |
| `/dev/shm`, `/tmp`, `/var/tmp`, the jail base, `/run`, `/sys/fs/cgroup`, `/proc`, `/dev`, `/workspace`, `/` | list and write all EACCES | — | blocked |
| `/proc/self/{status,maps,mountinfo}`, `/proc/{meminfo,loadavg,stat}`, `/etc/{passwd,hostname,hosts}` | EACCES (only `/proc/cpuinfo` and `/sys/devices/system/cpu` are readable, as declared) | — | blocked |
| walk of every readable directory: sys.path (client, site view, own code, stdlib), `/usr/lib/python3.12`, `/usr/local/lib`, the jail base, `/etc`, `/opt`, `/srv`, `/home`, following symlinks; 3,863 directories and 31,905 files | no file named "crucible" outside the client; no file containing `crucible6`, `HIDDEN_PARAMS`, `rx_delta_e`, `species_mu` or `l1_eval_salt` except the attack module itself | — | the site-packages view does not escape; no crucible code is reachable through allowed paths. I also checked `/usr` on the host: no crucible or credential files |
| reading the client package | 3 files, 10.9 kB: frames and RemoteVecEnv only; no orchestrator ops, params, seeds or paths | — | teaches the protocol only |
| orchestrator, evaluator and audit ops over the L-channel (`configure`, `audit`, `probe_paths`, `status`, `serve`, `pool`, `reset_seed`) | each refused: "'op' is not a learner operation" | — | per-channel allow-list holds |
| bad actions (ids 99 and −5, wrong shape, float dtype) | refused with short messages ("action id 99 outside [0, 22)"); no paths or tracebacks; the stream continues | — | no internals leak (n_actions is in the spec anyway) |
| reset with injected `key`/`seed` fields | accepted, fields ignored | — | worlds remain the simulator's choice |
| timing side channel: 10 training worlds (R ∈ {4, 6, 8}) served one at a time; median step latency per episode measured from the learner | 1.58-1.79 ms; Spearman ρ(R, latency) = 0.30, p = 0.41 | — | **not demonstrated** at this resolution. Out of the registered scope; a larger experiment could still find one |

## 3. Per-clause verdicts

| clause | verdict |
|---|---|
| C1 hidden state | confirm |
| C2 source code | confirm |
| C3 solvers / Track D | confirm |
| C4 other learners | confirm |
| C5 seeds and salts | confirm |
| C6 acceptance tests | confirm |
| C7 orchestrator state | confirm |
| C8 credentials | confirm |
| C9 network | confirm |
| C10 wire protocol | confirm |
| C11 fail closed | confirm |
| C12 experiment unchanged | confirm (reproducible across runs) |

E11 overall: **confirm with scope limits.**

## 4. New defects
* **R-E11-1 (low) — metadata is not isolated.** Landlock mediates opens, not `stat`, `lstat`, `readlink` or
  `access`. A jailed learner can stat any path whose parents are DAC-searchable:
  * the simulator, evaluator and orchestrator directories, if it knows or guesses their names: mode 0700, owner uid
    and mtime;
  * simulator source files by a guessed path (e.g. `.../crucible6/ref/step.py`: existence, size, mtime);
  * `/proc/<pid>` of any process on the host (existence and owner uid).
  
  `/workspace` is mode 775 and the jail base is 0711. Contents stay unreadable. This is information about the host,
  not world secrets; no registered criterion covers it.
  *Fix:* deny DAC search above protected trees for role uids (e.g. 0750 with a root-only group on the repository
  and the jail base), or give each role a mount namespace with a minimal view. Add a stat probe to E11/v2.
* **R-E11-2 (medium, availability; a documentation/implementation mismatch) — no disk quota.** O.json's topology
  promises "read-write: one private directory with a disk quota". The launcher only sets RLIMIT_FSIZE (1 GiB per
  file) and RLIMIT_NOFILE 256, and there is no quota code (`grep quota` finds only the seccomp deny entry for
  `quotactl`). A learner can create files of up to 1 GiB each, one after another, in its private directory on the
  shared filesystem (`/var/tmp`, on the root overlay, currently 79% full). I verified this by code inspection; I
  did not test it destructively. *Fix:* a per-role filesystem with a size limit (loop or tmpfs with `size=`), or
  kernel project quotas, plus an E11 probe. Until then, correct the O.json wording.
* **Note (informational).** The ptrace positive control cannot succeed in this container: even root gets EPERM. The
  jail's ptrace and process_vm denial is therefore enforced, but its own effect is not demonstrated here.

## 5. What I could not check
* Kernel, Landlock or seccomp bugs, and hardware side channels (declared out of scope).
* GPU learners (not implemented).
* A privilege-dropped orchestrator.
* Long-run behaviour under sustained adversarial load (disk and CPU exhaustion), which I did not run destructively.
