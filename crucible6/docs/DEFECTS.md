# Crucible 6.0 defect register

Format: one entry per defect: id, severity (critical/high/medium/low), status (open/fixed), area, summary, owner,
evidence, fix commit and regression test when fixed.

### C6-REC-1 (medium, open): innovation-needs test regresses on the merged Crucible 5 tree
* area: legacy recovery (crucible/src/crucible/innovation, economy)
* summary: `tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses`
  expects the supply need to reach status `resolved`; on every merged state from the qa merge (`855c1a47a`) onward it
  stays `addressed`. Passes on the econ2 tip alone. Likely a dynamics interaction (D-80 cost model or sandbox
  metering changes shift service capacity timing). To be diagnosed in the WS-A regression baseline.
* owner: WS-A

### C6-REC-2 (high, FIXED): Crucible 5 learner jail can read the Crucible sources (incl. reference solvers)
* area: legacy isolation, `crucible/src/crucible/sandbox/learnerhost.py:326-330`
* summary: the learner jail mounts the repository `src` read-only; reference solvers in `economy/needs.py` are
  readable by an untrusted learner. MASTER_SPEC Part 20 requires an immediate fix.
* owner: WS-O
* fixed: d577b7457 (c6/o-legacy), merged into feat/crucible-5-recovered; record DEF-O-31 in crucible/docs/v5/DEFECTS.md;
  regression tests crucible/tests/test_v5_learner_jail_sources.py (8; 4 fail on the unfixed base). The jail now sees
  a root-owned copy of a self-contained client SDK (+ two control modules), a filtered site-packages view, and the
  host refuses to start if any jail path would expose the package or the repo.

### C6-REC-3 (high, FIXED): research/v5/hosted.HostedLearner jail still exposed the whole source tree
* area: legacy isolation, crucible/src/crucible/research/v5/hosted.py (same pattern as C6-REC-2)
* fixed: d2d8438b9 on feat/crucible-5-recovered (DEF-O-32): shared SDK-only learner jail, one uid per hosted learner

### C6-REC-4 (high, FIXED): experience.remote.evaluate ran the learner unjailed as the evaluator's uid
* area: legacy isolation, crucible/src/crucible/experience/remote.py
* fixed: d2d8438b9 on feat/crucible-5-recovered (DEF-O-33): learner runs in LearnerHost under a separate uid; fails closed
  without the jail; before the fix the learner read the sealed salt and 529 /proc entries, after: none

### C6-L1-1 (critical, open): L1 energy metric gameable by reaction/reverse cycling (review R-L1-1)
* area: evaluation (crucible6/scripts/l1_*.py metric ep_energy_in)
* summary: summing only positive per-tick energy changes rewards cycling A+B <-> C with REACT (+d, -d) while net
  energy falls; an observation-only reflex passes all four L1-A tests and dies in 100% of worlds.
* fix: L1-A2 metric = net chemical energy acquired (signed sum of the agent's own reaction energy), survival gated
  against the WAIT-only baseline, preregistered minimum effects, seed-level variation in the bootstrap. Owner: L1-A2 evaluator.

### C6-L1-2 (critical, open): sealed evaluation set computed in the training process and cached in plaintext (R-L1-3)
* area: evaluation / isolation (l1_run.py, /workspace/crucible6-runs/pools)
* fix: sealed pools are generated only by an evaluator-role procedure from a salt never present in a training
  process, stored under /root/.crucible6_sealed (all processes are root today, so this is procedural until the
  separate-uid design D6-13 is implemented); L1-A2 uses a fresh salt.

### C6-E6-1 (high, open): E6 "structural novelty" was a fingerprint artefact (R-E6-1)
* area: generator (gen) / acceptance E6
* summary: default and out-of-distribution budgets share the same 14 reaction shapes (each side <= 2 units); the
  fingerprint calls 48-61% of same-budget worlds "unseen". Genuine structural novelty needs the typed law-expression
  language of MASTER_SPEC Part 6 (not built). E6 is NOT established; owner: M2 contract (law language) + WS-N.

### C6-K-1..3 (medium, open): run-store bugs (review)
* concurrent `init` at the same timestamp can overwrite a manifest; a corrupt blob is not repaired by re-checkpointing
  the same state; a parent's resume fallback can delete history a fork depends on. Owner: WS-B.

### C6-M-1 (medium, open): jaxb chunk='auto' halves single-device throughput; the cited 2-2.6x results were not committed. Owner: WS-M.

### C6-REACT-1 (medium, open): REACT applies the first matching reaction; pre-empts 17.6% of exothermic reactions counted usable by admission; 70% need two different carried species. To be addressed in contract v2 (reaction choice) — owner: lead/architect.

### C6-ISO-1 (low, FIXED in c6/iso 4c7b06bd0): jailed learner could stat/readlink guessed paths (review R-E11-1)
* fix: each learner runs chrooted into a hard-link tree of exactly its read set (Landlock+seccomp still apply inside); 24 guessed paths tested absent (tests/test_iso_metadata.py). Residual: the learner can stat its own read set; simulator/evaluator not chrooted.
* Landlock in this kernel does not restrict stat/readlink; metadata (owner, mtime, sizes, /proc/<pid> existence) of
  guessed paths is visible, contents are not. Fix options: seccomp filter on stat-family syscalls outside allowed
  roots, or a private mount namespace if available. Owner: WS-O.

### C6-ISO-2 (medium, FIXED in c6/iso 4c7b06bd0): no per-learner disk quota (review R-E11-2)
* fix: orchestrator watchdog (iso/quota.py, 50 ms) counts files and deleted-but-open files, stops the learner above the budget (default 1 GiB / 100k entries), records the stop; tests/test_iso_disk_budget.py. Residual: polling overshoot of one interval; no kernel quota available in this container.
* O.json promised a quota; only a 1 GiB per-file RLIMIT_FSIZE applies on a shared, ~80%-full disk. Fix: a watchdog
  that measures each learner directory and stops the learner above a configured budget (and/or a loop-mounted quota
  file system if permitted). Required before long autonomous runs. Owner: WS-O.

### C6-SEC-1 (low, FIXED forward): names of host credential files published in E11 review evidence
* area: evidence hygiene (docs/reviews/m2_e11_evidence/rerun_summary.json, WS-R c6/r bb1fd3597; E11/v1 raw archive
  /workspace/crucible6-work/e11-evidence/8844d40e5, local only)
* summary: the E11 C8 probe lists the paths it tried under /root/.secrets; the reviewer's re-run summary committed
  the three entry FILE NAMES (no contents) to the public repository. One name was not public before (one is a generic
  credential-file name, one already appears in pre-existing repository code). Reported by WS-O during E11/v2.
* fix: names replaced by `<redacted-entry-N>` on feat (this commit); published history is not rewritten (no
  force-push, MASTER_SPEC). E11/v2 raw evidence uses placeholders from the start (O.json deviation 2). Remaining:
  crucible6.iso.e11 to redact credential paths in every raw output by default; reviewers never commit raw probe
  path lists. Owner: WS-O. The user was told.

### C6-ISO-3 (high, open): learner disk budget is a periodic detector, not a limit (review M3_E11v2_REVIEW §4)
* area: isolation (crucible6/iso/quota.py watchdog, learner seccomp, stderr capture)
* summary: E11/v2 C14 passed as registered, but its "< budget + 8 MiB" bound held only because the registered writers
  pause and fsync. With a 16 MiB budget: a fast writer was stopped at 79.9 MiB; fallocate reserved 600 MiB within
  one 50 ms poll; the learner's stderr log is not counted (12 MiB passed). At the default 1 GiB budget a learner
  could fill the shared disk (which serves live CAM). Owner: WS-O. Fix: deny fallocate in seccomp, RLIMIT_FSIZE <=
  budget, bounded stderr capture, a provable worst-case bound measured with adversarial probes; E11/v3 C14' to be
  registered before evidence. Until fixed: no untrusted / adversarial learner code runs jailed for long; Track A
  learners (our code) only.

### C6-ISO-4 (low, open): learner can count other learner trees (st_nlink) and read host free space (statvfs "/")
* area: isolation (chroot hard-link read sets). Review M3_E11v2_REVIEW §3. Owner: WS-O (mitigation proposal).
* status (WS-O, c6/iso4): statfs/fstatfs denied to learners. statvfs fails with PermissionError in the jail and
  C12 stays bit-identical (separate commit). st_nlink: accepted as a documented residual by the coordinator (it
  reveals only the number of learner trees).

### C6-PROC-1 (medium, open): E11/v2 runner tools/e11v2.py not versioned (only its sha256 in run_meta)
* fix: commit it into crucible6/ (WS-O, with C6-ISO-3 work) and pin its hash in the manifest.

### C6-ISO-5 (medium, open): C14' bound false on this host - filesystem speculative preallocation (review M3_E11v3_REVIEW)
* area: isolation (slot files on the overlay's XFS-like upper filesystem)
* summary: extending appends reserve blocks past EOF without fallocate; at B = 16 MiB small-chunk pwrite with all slot
  fds open held 32,505,856 B (1.94 x B) before the backstop watchdog stopped it (~60 ms); an honest round-robin appender
  within its declared capacity was falsely stopped; reopen-append leaves the reservation after close. C6-ISO-3 is
  REDUCED (no unbounded growth: about 2x) but not closed. Regression test tests/test_review_iso_prealloc.py (strict
  xfail). Owner: WS-O (extent-size hint per slot or RLIMIT_FSIZE = B/32 with an honest 2x bound; fail-closed startup
  self-test; E11/v4 C14'').
* fix (WS-O, c6/iso4, pending review):
  - every slot gets a one-block extent-size hint (no speculative preallocation). A larger hint re-allocates up to
    hint - 1 block past EOF after a trim (measured 2x with a 1 MiB hint).
  - RLIMIT_FSIZE = bs x the largest d with d + m(d) <= B/16/bs, where m bounds the extent-map blocks. So data
    plus map stays <= B for every write pattern. Fragmented slots measured B + 44 KiB with the hint and
    RLIMIT_FSIZE = B/16, hence the reserve.
  - a fail-closed self-test (crucible6.iso.slots) runs on the jail's filesystem before the first jailed learner.
  - development run at B = 16 MiB: worst jailed peak B - 64 KiB over E11/v3's probes, R's probes and WS-O's; the
    full-capacity appender is not stopped.
  - test_review_iso_prealloc.py is flipped (marker removed). Its capacity assertion now reads 16 x RLIMIT_FSIZE
    (B minus 3 blocks per slot), and its cores are the run's own.

### C6-ISO-6 (medium, host risk, open): jailed learner can change its CPU affinity; no CPU-time limit (review M3_E11v3_REVIEW)
* area: isolation (seccomp / rlimits)
* summary: sched_setaffinity(0, {100}) succeeded inside the jail; the container cpuset is 0-111, so live-CAM cores 0-23
  are reachable; no RLIMIT_CPU; up to 288 threads. The reviewer did not move onto reserved cores. Owner: WS-O (deny
  affinity/scheduler changes after pinning, CPU-time budget, thread cap; E11/v4 C15). Until fixed: no jailed learner
  runs outside acceptance probes.
* fix (WS-O, c6/iso4, pending review), for every jailed role (learner, simulator, evaluator, probes):
  - seccomp cpu_lock refuses sched_setaffinity, sched_setscheduler, sched_setparam, sched_setattr and setpriority
    for every pid, after the orchestrator pins the role;
  - RLIMIT_CPU (default 24 h x cores; SIGXCPU, then SIGKILL 10 s later), recorded as a 'cpu time limit' stop;
  - RLIMIT_NPROC of the role's uid = 6 x cores + 32; RLIMIT_NICE = RLIMIT_RTPRIO = 0;
  - the pinning is checked from /proc after start;
  - Cluster, start_learner, start_probe and bundle.in_process refuse cores outside the orchestrator's own
    affinity. test_iso_track_a / test_iso_metadata hard-coded CPUs 96-99 and were pinned there even when the suite
    ran under taskset 40-47 (WS-O's earlier suite runs); fixed.

### C6-ISO-7 (medium, fixed on c6/iso4, pending review): seccomp fcntl/ioctl rules bypassed with high command bits
* area: isolation (jail.py seccomp argument compares). Found by WS-O while fixing C6-ISO-6.
* summary: the deny and no-op rules for fcntl/ioctl commands (F_SETOWN, F_SETSIG, F_SETOWN_EX, F_NOTIFY, FIOSETOWN,
  SIOCSPGRP; the no-op'd lock commands F_SETLK/F_SETLKW/F_OFD_SETLK/F_OFD_SETLKW) compared all 64 bits. The kernel
  uses the low 32 bits of the command, so a command with bit 32 set passed every rule and the kernel ran it.
  Measured on the registered E11/v3 tree (87537de48): F_SETOWN went through. Two jailed learners (distinct uids,
  own chroots) had a channel: learner A took a real read lock on a hard-linked standard-library file, and learner B
  saw it, with A's pid, through F_GETLK. This is a C4-class channel that E11's C4 probes did not try.
* fix: every fcntl/ioctl command rule compares (cmd & 0xffffffff), with libseccomp MASKED_EQ. Afterwards the
  channel shows no lock (test_iso_cpu.py::test_fcntl_commands_with_high_bits_are_refused, plus a two-learner
  check during development).
* consequence: E11.C4 (other learners) was NOT established on the E11/v2 and E11/v3 trees (manifest status corrected,
  db605393c). E11/v4.1 replaces C4 with C4' (covert-channel probes). (Lead and WS-O entries consolidated.)

### C6-ISO-8 (high, fixed on c6/iso4, pending review): allocation without writing through file ioctls and reflinks
* area: isolation (seccomp; disk budget). Found by WS-O while fixing C6-ISO-5.
* summary: FS_IOC_RESVSP64 (fallocate KEEP_SIZE behind an ioctl; RLIMIT_FSIZE does not apply) reserved 8 MiB in a
  1 MiB slot inside the jail on the registered E11/v3 tree. One call can reserve as much as the filesystem has
  free, faster than the watchdog's 50 ms poll: the same class as E11/v2's fallocate (600 MiB in one poll), but the
  fallocate deny did not cover it. Also open: FSSETXATTR/SETFLAGS (the slot owner could clear the extent-size
  hint), and FICLONE/FICLONERANGE/FIDEDUPERANGE/copy_file_range (shared extents, then copy-on-write allocations).
  Not probed at a large size (disk safety).
* fix: these ioctls are denied for every role, compared on the low 32 bits (slots.DENY_IOCTLS equals jail.py
  FS_IOCTL_DENY, which is tested); copy_file_range is denied for learners. E11/v4 C14'' (f)/(g) probes every route.

### C6-PROC-2 (low): isolation tests pinned jailed roles to hard-coded CPUs 96-99 regardless of the caller's taskset
* WS-O's earlier suite runs used CPUs 96-99 (not live-CAM cores, but outside its allowance). Fixed in c6/iso4: the
  launcher refuses to pin roles outside its own CPU set; verified by affinity sampling during the lead's suite run.

### C6-ISO-9 (medium, fixed on c6/iso4 except the residuals, pending review): channels between jailed learners and with the host
* area: isolation (learner-root base tree; seccomp). Found by WS-O while writing E11.C4' (proposed_criteria_v4.1).
* summary: (1) 6,263 of the 6,264 files of the learner-root base were hard links to the host's own interpreter and
  site-packages inodes. Lock state, access time (relatime) and page-cache residency were therefore shared with every
  host process and between learners. (2) mincore (page-cache residency), fadvise DONTNEED (evicting shared pages to
  reset a bit) and sysinfo (host-wide task count, free RAM) were allowed. With the jail disabled, each of these
  decodes 32/32 bits between two learners.
* fix: the base's files are private inodes (reflink clone, or a copy), with access times frozen at January 2038.
  Learners are refused mincore and sysinfo; fadvise64 and madvise COLD/PAGEOUT are no-ops. Jailed, every closed
  channel shows a constant observation (test_iso_channels.py). C12 is unchanged.
* residual (open; measured; E11.C4' records them):
  - page-cache read timing between learners, which still share the base's read-only inodes: BER 0 at 0.5 ms slots,
    >= 2,000 bits/s. Closed by per-learner reflink trees at about 650 MB of disk quota and +0.2 s per learner.
  - the global pid counter: about 200-250 bits/s. Needs a pid namespace, which is unavailable here.
  - CPU contention on a shared core: 55-207 bits/s. Disjoint physical cores: about 2 bits/s.

### C6-FAM-1 (medium, open; found by WS-G7, D6-107): passive "death-drop" route to the primary outcome in E-heatmix and F-chain3
* area: Families E/F world dynamics and the D-F admission rule (D4: no primary under WAIT-only or a sitter)
* summary: an agent that grasps a reactant and dies standing in the other reactant's cell completes the mixing step
  without any deliberate release, so the primary outcome fires passively. The admission rule misses it because
  WAIT-only and the sitter never grasp.
* evidence (WS-G7 evaluator-side probe, c6/g7-1 experiments/discovery/gate7/probe_passive.py, results/probe-passive-*.json):
  * E-heatmix, 3,072 world-episodes per condition: random with construction blocked 0.0088 [0.0058, 0.0128], 26 of
    27 firings attributed to a death drop, 10 of 32 worlds; with construction and GRASP blocked 0 [0, 0.0012];
  * F-chain3: 5/3,072 with construction blocked, all attributed; 0 with GRASP blocked;
  * the other D-F types: 0 under every condition (D-vessel needs construction).
* consequences until fixed:
  * every E-heatmix and F-chain3 primary rate is reported beside the construction-blocked and GRASP-blocked rates;
  * no D-F verifier is calibrated without a grasp-and-die control.
* fix: a world change, or an extended admission rule (a random-construction-blocked or grasp-and-die control).
  Assigned to a WS-FAM round after the Gate 7 pilot reports. Owner: lead to assign.

### C6-TEST-2 (medium, open; fix in the next merge batch): XLA JIT aborts when a long-lived process exhausts vm.max_map_count
* area: every long-lived JAX process (pytest-xdist workers; multi-unit experiment processes)
* summary: each distinct XLA CPU compilation maps about 6 memory regions (measured: 600 distinct jits, 271 -> 3,919 maps).
  vm.max_map_count is 65,530 on this host and cannot be changed in the container. After roughly 10^4 distinct
  compilations the process aborts in `backend_compile_and_load` (LLVM "unable to allocate section memory" / "Failed to
  materialize symbols").
* observed:
  * the D6-104 suite (worker gw5 at 89%; the module passes alone 3/3);
  * WS-DX R1 power shards (D6-102);
  * likely the D6-99 test_wm_v5_acceptance failure.
* fix:
  * `jax.clear_caches()` releases the maps (3,919 -> 337) while the functions stay callable;
  * tests/conftest.py clears the caches when /proc/self/maps exceeds 30,000 lines, after every TEST since D6-113
    (it was after every module: test_phase2_pilot.py alone adds about 47,500 maps, its largest test about 8,600, so a
    worker could cross the limit inside that module; seen in the suite at de8aa5583, worker gw1, in
    test_wm_dreamer_score_runs_d3_and_in_context_d1_d2, a module that passes alone 21/21);
  * experiment processes that loop over many units check the map count between units, or use one process per unit.
  Owner: lead.

### C6-TEST-1 (low, open; test_learn_pop part: root cause found and fixed, see the last bullet; EL's fix ab48e321a holds alone and in small parallel groups, but the test still failed once under the full suite at -n 14 on 16 cores - interaction remains): two tests are load-sensitive under pytest-xdist (pass alone, fail intermittently with -n 7 on 8 cores)
* tests/test_iso_e11.py::test_criterion[E11.C15] (CPU-time/thread timing; owner WS-O) and
  tests/test_learn_pop.py::test_independent_learners_learn_factorised_task_and_train_mask_freezes (learning threshold;
  likely XLA thread-count-dependent float results; owner WS-EL). Fix: serial xdist group or fixed XLA threads and
  load-independent assertions. Evidence procedures must not depend on machine load.
* 2026-12-07 (D6-57): test_independent_learners_learn_factorised_task_and_train_mask_freezes failed in all three
  full-suite runs today (pytest -n 7, CPUs 40-47) and passes alone; make it load-independent before the next learner merge.
* 2026-12-07: tests/test_learn_pop.py::test_fused_trainer_equals_python_loop asserts exact equality of fused-trainer and
  Python-loop learner states and fails (alone, at every commit tried) when run with
  XLA_FLAGS=--xla_cpu_multi_thread_eigen=false; it passes with default XLA flags. Run the suite with default XLA flags;
  the assertion should compare within a float tolerance (owner WS-EL, low).
* status of the C15 part (WS-O, c6/iso4, pending review): C15's CPU-time probes now burn CPU time (getrusage) with a
  900 s wall bound instead of spinning for a wall time, and C4' closed channels use a per-bit handshake. The full
  suite under pytest -n 7 on CPUs 40-47 passed (706 passed). In development, C15 and C4' also passed with 8 busy
  loops on those cores.
* root cause of the test_learn_pop part (EL, 2026-12-07): not load or thread count but a global-state leak.
  tests/test_contract_basics.py::test_hash_and_order_identical_on_numpy_and_jax calls
  jax.config.update("jax_enable_x64", True) and never restores it. Any later test in the same xdist worker runs the
  F32 trainer in x64 mode. Reproduced deterministically by running the two tests in one process (slot 1 reaches 0.712
  instead of 0.99, the same value as in the failing full-suite runs).
* Fix in the EL-owned file: the learning check runs in a fresh interpreter, with the default JAX config.
  * A first attempt pinned x64 off with a fixture inside the shared worker. It broke another test's x64-built caches,
    so it was dropped.
  * Suggested for the owner of test_contract_basics.py: restore the flag (try/finally, or the
    jax.experimental.enable_x64 context) so no other test inherits it.
* CORRECTION (EL, same day): commit c12f10f79 said here that training runs never enable x64. That is wrong.
  * crucible6.jaxb enables x64 when it is imported, and the functional env imports it. So every M3 training and
    evaluation run with the jax env has run with x64 on, consistently.
  * x64 is not broken for the learner. On this toy, 100 updates over 4 seeds x 2 configs: in x32, seeds 2 and 3 stall
    one symbol head at 0.75; in x64, seed 0 stalls slot 1 (0.71 / 0.50) and seed 1 stalls slot 0's action head
    (0.72). The other runs reach >= 0.93 on every head. The toy has local optima, and x64 only changes which random
    trajectory a given seed follows (sampled values differ).
  * So the test is trajectory-specific: x32, seed 0, fresh interpreter. A seed-robust version would need a
    different toy or more updates. Owner: WS-EL; low priority.
* D6-85: test_iso_channels::test_closed_channel[sysinfo] (and the aggregate test_identities_and_residuals_are_recorded)
  failed once under load average ~22: the jail-disabled CONTROL did not decode (bit error 0.156); the jailed side stayed
  constant. Passed 11/11 when re-run alone. Same class as [atime]: the controls' power depends on host load.

* D6-86: test_formal_store::test_reviewer_reproduction_capped_request_returns_at_the_cap failed once in the full suite:
  the request meant to exceed the 0.3 s CPU cap finished and was ACCEPTed at 0.347 s total (borderline, bounded); 10/10 on
  three solo re-runs. Fix (WS-H): make the capped request reliably exceed the cap (larger statement or smaller cap).
* D6-89: test_iso_e11::test_criterion[E11.C4] failed via the same sysinfo CONTROL channel (bit error 0.1875) at load average ~105; jailed side constant; passed alone.
### C6-E7-1 (medium, open): E7/v2 C7 fault injection scheduled at inapplicable ticks (procedure defect)
* area: evalx.proc_e7 checker-power phase. Faults are scheduled at a hash-chosen tick over the whole 300-tick unit and
  injected at the first applicable tick within a scan window; at full scale 5 of 10 kinds were scheduled at ticks
  104-145, after most random-controller agents had died (~130 ticks), and were never injected ("not applicable within
  the scanned ticks"). Pilot scale (120 ticks) hid it. Every injected fault was detected. E7/v2 FAILED on C7.
  Fix (E7/v3, registered before the rerun): choose each injection uniformly (by hash) among the APPLICABLE
  (unit, tick) events recorded by the run, so every kind is injected; require >= k injections per kind. Owner: WS-N.

### C6-PROC-3 (medium, FIXED by process rule D6-35): an evidence run shared its worktree with a concurrent merge
* The first E7/v3 registered run (87e049e28) ran in the lead's integration worktree; the lead merged c6/cd4 into that
  worktree 2 min 12 s after the start, while the run was in its jaxb/observation phase. Run quarantined, not evidence;
  re-run from a dedicated detached worktree. Rule: evidence runs only in dedicated worktrees.

### C6-FORM-1 (medium, FIXED in c6/h bd41487b1, merged; review of the fix pending in R2's E8/v2 pre-registration review): formal kernel defects found by independent review M4_FORMAL_REVIEW (R2-F1, F2, F3, F11)
* R2-F1: through the in-process object API, verify / Registry.submit ACCEPT false statements given str/tuple subclasses
  with permissive equality or a Foundation mutated after hashing; an honest text submission citing such an entry then
  proves |- x = y. (No false ACCEPT via the text channel or FormalEnv.) R2-F2: >4,300-digit thm./h. indices raise
  ValueError (verdict depends on PYTHONINTMAXSTRDIGITS). R2-F3: NaN budget caps disable every cap; malformed budgets /
  registries raise instead of a verdict. R2-F11: parse_theorem is quadratic in uncapped $e/$d lines (DoS). Strict-xfail
  regression tests: tests/test_review_formal_kernel.py (8). Candidate patch in docs/reviews/m4_formal_evidence/.
  Owner: WS-H. Must be fixed before any E8 evidence run.
### C6-FORM-2 (medium, FIXED in c6/h: Registry.anchor + loads(expected=anchor); RegistryError only; renaming-aware dedup): registry metadata (submitter, scope) not tamper-evident (R2-F4) - matters for L9 credit
### C6-FORM-3 (medium for L9, open): triviality by kernel steps on concrete statements counts padded instances as
  non-trivial (R2-F8: |- f^20(x) = f^20(x) at beta 400); the trivial prover missed a 199-step proof at beta 200 (R2-F7,
  1 of 12,888). L9 must define triviality on normalised statements before registration. Owners: WS-N with WS-H.

### C6-COMM-1 (medium, open): two communication-evaluation weaknesses found by the M3 pilots (EL)
* (a) the L3 (c') criterion "trained CIC > initial-network CIC" is met trivially by weight drift: no-channel networks
  that never received a message show CIC 0.8-2.6e-6 bits, the same order as channel-trained networks (~1.5e-6), vs
  ~1.6e-9 at init. Any L3 criterion must compare channel-trained CIC against the no-channel-trained (C5) networks'
  CIC, with an absolute minimum. (b) evalx.comm's MI permutation null shuffles the meaning variable per message while
  messages within a world are correlated: p-values are anti-conservative (p < 0.05 seen in no-channel runs). The null
  must permute at the world (cluster) level. Owner: WS-N (evalx.comm) with WS-EL (L3 entry).

### C6-COMM-2 (medium, FIXED c6/el5 for future evaluations; affects reported numbers, see below): message content reached no-channel (C5) networks at evaluation
* `scripts/m3_pilot.py` evaluated every run's "C0" with INTACT delivery, including no-channel arms trained with
  receivers always silent (`deliver="ablated"`). Their message-input weights never receive a gradient (inputs always
  zero) and keep their random initialisation, so delivered messages perturb a C5 network's actions at evaluation.
  Evidence: no-channel networks have CIC 0.2e-6 to 1.4e-4 bits, not 0 (sections 3 and 6 of EL_M3_pilots.md), and the
  G4 L1i-r no-channel seed 1 has C1 / C2 / C3 differing from C0 in 1 / 2 / 2 of 256 world-episodes. With identical
  observations the per-tick keys give identical actions, so these differences are input-driven, not RNG coupling.
* Affected read-outs: Y_C5 in the L1i readiness report (section 6) and the no-channel C0 values in sections 3, 6, 7
  and 9 (G4). Every affected policy was near random, so the size is at the level of single events. The silence
  condition C1 of the same evaluations is the correct C5 outcome; section 9 reports both.
* Fix: `evaluate_run` evaluates a no-channel run's primary "C0" with silence (its training delivery) and keeps intact
  delivery only as the diagnostic "C0_intact". Every evaluation now also records the pool's seeds and content sha256.
  Owner: WS-EL.

### C6-TEST-2 (low, FIXED c6/iso8 1f8ed371c: tests skip with a reason below 8 CPUs): CPU-confinement tests need >= 8 cores in the caller's affinity set
* tests/test_iso_cpu.py::test_cpu_confinement_and_its_positive_control and test_iso_e11 C15 fail on a 4-core run
  (no target CPU outside the pinned subset) and pass on 8 cores. They should skip with a reason below 8 cores. Owner: WS-O.

### C6-ISO-10 (high, open): formal verifier availability - a learner can freeze it (R-E11v5-1)
* 100,000 tiny submits without reading replies block the verifier's single main thread in sendall; status and other
  channels time out; per-channel queues are unbounded (RSS 39 -> 450 MB); no recovery after the learner closes. Owner: WS-O (E11/v6).
* fix (WS-O, c6/iso9, pending review; proposed E11/v6 C19):
  - bounded inbound queues (backpressure) and per-channel outboxes drained by writer threads; a channel over 4 MiB
    of unread replies is dropped;
  - status is answered by the control thread;
  - the orchestrator closes a closed learner's channel ends.
  Under the review's 100,000-frame flood: status within 0.004 s, honest submits within 0.007 s, RSS +0.
  Scope: one verifier per learner unless share_verifier=True.
### C6-ISO-11 (medium, open): registry unbounded; post-cap reload uncapped (R-E11v5-2). Owner: WS-O / WS-H.
* fix (WS-O, c6/iso9, pending review; proposed E11/v6 C21):
  - per-channel and per-run registry budgets (entries and bytes), and an append-only registry.log;
  - parse and verify under the cap, then the ACCEPTed append with SIGPROF blocked, so a capped request never
    reloads (0.31 s of CPU against a 0.3 s cap, 0 reloads);
  - a capped rebuild only for an interrupted FormalEnv step, failing closed past its cap.
### C6-SCI-1 (medium, FIXED c6/n7 539b8caca, merged): one claim aborts the science freeze for all learners (R-E11v5-3)
* valid-CRC claim with ~900 nested NOTs raises RecursionError out of ClaimLedger.add. Owner: WS-N. Blocks the E9 evidence run.
* guard at the evaluator boundary (WS-O, c6/iso9; proposed E11/v6 C20): claims over 256 words or past 4,096 per
  author are refused at intake, and a decoder failure refuses only that claim, so the freeze proceeds. WS-N's own fix
  (c6/n7) is merged; the outer bounds remain.
### C6-ISO-12 (medium, open): C18 covers exact copies of only 5/32 hidden keys (R-E11v5-4). Owner: WS-O (E11/v6 C18').
* fix (WS-O, c6/iso9, pending review; proposed E11/v6 C18'):
  - a reset differential over all 32 keys (only profile_species_mask, declared, changes the reset observation);
  - encoded-form patterns (raw, f32, i64, observation scalings and log2 channels), whole arrays >= 64 bytes;
  - hits classified against a learner on an unrelated world, and per-key coverage reported (13 keys have scan
    patterns; 19 scalars or short arrays are covered by the differential only).
### C6-DISK-1 (medium, partly FIXED): jail learner-root trees never pruned (~20 GB). WS-O pruned 310 entries (+10.9 GiB free);
  automatic policy (remove on learner exit, LRU cap, orphan sweep) in progress.
* policy (WS-O, c6/iso9, pending review; proposed E11/v6 C22): fs.sweep runs at Cluster start (rate-limited) and
  before a new base is built.
  - It removes per-run trees no live process uses once past a 10-minute grace.
  - It caps learner-root bases at 2 GiB, least recently used first.
  - It removes small shared trees after a day.
  - Each Cluster holds a descriptor on its run directory, and a learner's chroot is removed when it closes (as before).

### C6-SCI-2 (high for learning use, FIXED in the tester c6/n8; E9/v4 pending to lift E9's scope): science tester verdicts are decided by constructed cases; natural cases can disagree
* (M4_E9_REVIEW) For E9/v3's statistical claims >99% of tested cases were tester-constructed (uniform random matter/heat
  3x3 neighbourhoods run under the real law); natural cases were 0-7 per claim (attempt budget too small for rare
  preconditions). In the reviewer's independent natural sample (12 fresh layouts per law) verdicts inverted in 2 of 4
  worlds (e.g. world 16: a_true SUPPORTED but natural hit rate 0.041 vs claimed 0.92). Also: the Track D designer
  calibrates with the tester's own generators (partly circular); the 3x3 unseen filter lets a learner hide
  counterexamples by visiting them. Required BEFORE the tester scores learner science (L2/L9): a minimum natural n per
  claim with a much larger attempt budget, natural and constructed verdicts reported separately, disagreement treated as a
  finding. Owner: WS-N.

### C6-SCI-3 (HIGH since D6-55, open; owner WS-N, ruling by the lead)
* D6-61: the candidate fix T5c (N19.5) was REJECTED by independent review (docs/reviews/M4_N19_5_T5C_REVIEW.md): first-case
  episode scoring tests the initial state or onset ticks rather than the case-level rate on real banks (F1), and within-layout
  dependence breaks size (F2). The adoption is withdrawn. Scope extended (F7): per-learner reliability, ECE and Brier over
  natural hits are not evidence. Successor requirements are in D6-61.: natural-case verdicts treat clustered cases as independent
* area: science tester, natural headline (ruling N19). The tester pools natural cases over its 12 layouts and tests the
  pooled rate as if cases were independent binomial draws. Cases cluster by layout: in E9/v4 development world 78 (block
  9,400,000 + i) one tester layout with persistent states holds 473 of 797 cases at q 0.06, while the other 11 layouts run
  at 0.94-1.0, so the pooled rate is 0.44 and a claim true on 23 of the designer's 24 layouts is REFUTED. The effective
  sample size is far below the case count, and one anomalous layout can decide a verdict.
* consequence: E9/v4's out-of-sample design probability that C2 passes is 0.28 at W = 16 (in-sample 0.988); pilot 6 is
  held. Beyond E9, learner claims judged by N19 natural headlines are exposed to the same failure.
* next: WS-N checks whether the pipeline's admission filters explain the harness/pilot discrepancy (C0), measures the
  design probability with the full pipeline on a fresh block (C), and drafts a cluster-aware natural headline (layout cap,
  layout-level test or effective-sample-size correction) for a lead ruling amending N19. Designer changes that follow are
  decided on a further fresh development block.
* status 2026-12-09 (D6-103):
  * The D3 sub-item is CLOSED in a narrow scope after WS-STAT's empirical size validation (docs/STAT_C6SCI3.md) and
    WS-REV's independent re-review (docs/reviews/REV_C6SCI3.md). Scope: DISC_D3 v1 (sha 4d9d1e05) with its
    levels.VERIFIER sha, Family A v1, W = 32, S = 5, per-claim size, models M1/M2. S = 3 holds only with the binding
    control's per-seed rates reported and alike.
  * It stays OPEN for the tester natural mode (N19.6), D1/D2, DISC_D3 v2/v3, Family A v2, W = 64 and multiplicity
    (WS-STAT round 2).

* status 2026-12-09 (D6-107): CLOSED for the Phase 3 scope after WS-STAT round 2 (docs/STAT_C6SCI3_A2.md) and
  WS-REV's review (docs/reviews/REV_C6SCI3_A2.md, merged next). Scope: DISC_D3 v3 (sha 0c94adfd...), Family A v2,
  W = 64, S = 5, E in {1, 4}, models M1/M2/R1, per-claim size, per-type fresh-seed confirmation, in-process
  verification path.
  * Conditions:
    * (a) extension records committed: done at c6/stat-1 a91d7084f (merged next);
    * (b) the Phase 3 registration cites REV_C6SCI3_A2.md section 7 verbatim;
    * (c) repeat on the O2 separate-process path if it is not bit-equivalent.
  * W = 32 / S = 3 is NOT validated (FH cell UNRESOLVED for 4 of 5 types).

### C6-ISO-13 (medium, FIXED in E11/v7 C22'' private directory; reviewed ACCEPT): C22' sees only leaks from cooperating creators (R-E11v6-1)
* A root-owned entry made directly by a run process (not via per_run_dir), the same from a double-forked descendant, and an
  entry owned by a uid claimed by an unjournaled descendant are classified foreign. No current crucible6.iso creator
  bypasses per_run_dir. Fix: a private jail base per evidence run (CRUCIBLE6_JAIL_DIR) so the window rule is exact. Owner: WS-O.
### C6-ISO-14 (low-medium, FIXED in E11/v7 C19'(b); reviewed ACCEPT): C19(b) memory bound passes without measuring (R-E11v6-2)
* the verifier reads /proc/self/status inside its chroot (no /proc): rss_kb = -1 everywhere, -1 - (-1) = 0 < 64 MiB. The
  property holds by the reviewer's external measurement (+2.5 MB). Fix: the orchestrator reads /proc/<pid>/status. Owner: WS-O.
### C6-ISO-15 (low, latent, FIXED D6-70, merge 43c79bffd): MEASURE noise is keyed by the hidden world seed (R-E11v6-3)
* with measure_noise > 0, MEASURE on a ROCK cell returns raw noise drawn from params["seed"], leaking the hidden seed.
  noise is 0 in every family today. Fix: key the noise by a run secret (ref + jaxb, bit-equal). Gating precondition until
  fixed. Owner: WS-CD (ref) + WS-M (jaxb).
* FIXED (WS-ISO, c6/iso-mnoise a2ea74fd0, D6-70): the draw is keyed by an orchestrator-held run noise key
  (`ref.step4.derive_noise_key`), never params["seed"]; fail closed without a key; ref == jaxb; measure_noise 0
  bit-identical. Lead probe: on 3 M4 families at noise 2, changing only params["seed"] moved readings before the fix
  and leaves them identical after it. Residuals: C6-ISO-16, C6-ISO-17.

### C6-ISO-16 (low, latent, open): the MEASURE-noise key is 32 bits and the draw is not a cryptographic PRF (D6-70)
* A learner with offline compute could recover the run's noise key from about 32 / log2(2n + 1) readings of a known
  quantity and then cancel the noise. It learns nothing about params, the world seed or the run secret (sha256 is
  one-way), so this is not a hidden-state leak; it defeats only the irreducibility of the noise.
* Below trace level 3, replay with a wrong key is caught only if a hash lands right after a noisy MEASURE.
* Fix before any experiment whose claim depends on irreducible measurement noise: widen the keyed PRF (contract
  change) and record a commitment sha256(tag || secret || label) in the run meta. Owner: WS-ISO.

### C6-ISO-17 (minor, open): MEASURE-noise key plumbing and stale texts (D6-70, WS-ISO residuals)
* env.VecEnv and iso/host.py take no key, and ref/trackd4.py (Track D relay) has none: noisy worlds fail closed there.
  When plumbed, the key must not enter any learner-readable artifact (observations, learner-side checkpoints or
  carry files).
* The C18' MEASURE differential is not in iso/e11.py (test_iso_measure_noise.py has its step-level counterpart); add
  it before the next E11 version.
* docs/status/M.json, docs/status/CD.json and the reviewer's measure_diff_v6.py still describe the seed-keyed draw (the
  script raises at noise 2 because it supplies no key). Owner: WS-ISO.



### C6-P3-1 (major for Phase 3 registration, FIXED by the lead, D6-114): the start-moved set could not be built from the registered training pool
* area: `discovery/start_moved.py`, `experiments/discovery/phase3/phase3_driver.py` (familiar_indices, `pools`, secondary_sets)
* found: `phase3_driver.py pools` at 97d1ec1e2 on the registered 1,024-world training pool raised StartMoveError
  ("agent 1: no other free cell reachable from (5, 6)"); no output was written. The smoke pools (2-16 worlds) never
  contained such a world.
* cause: 8 of the 1,024 pool worlds (0.8%; intake 3, catalysis 2, ignition 2, mixing 1) have one agent sealed in a
  pocket with no other free reachable cell. Three of them (pool indices 31, 40, 75) fell in the familiar windows (the
  first 32 worlds of each type). The builder refuses such a world by design (never leaves an agent in place).
* fix: `start_moved.movable` (every agent has at least n_agents candidate cells, so a move can never fail whatever the
  draws); the familiar set is the first 32 MOVABLE worlds of each type, so familiar and start-moved stay the same
  worlds; skipped worlds are listed in the pools manifest. In the registered pool: 31, 40, 75 replaced by 121, 147,
  191. The rule depends on layout only. protocol_sha256, the sealing and pool code are unchanged. Evaluation
  (`secondary_sets`) refuses unless its sets equal the ones `pools` recorded (indices, both content hashes).
  Tests: test_familiar_set_takes_only_movable_worlds_and_start_moved_never_fails,
  test_evaluation_refuses_familiar_sets_that_differ_from_the_pools_manifest. Reviewed: ACCEPT WITH NOTES (D6-114).
* note for WS-FAM: Family A v2 admits worlds where an agent cannot leave its start pocket (0.8% of the pool). Training
  and the sealed blocks are unaffected by this fix; whether admission should exclude them is a family question.

### C6-ISO-18 (minor, open): the Track A bundle's schema stub lacks A_WAIT (D6-81)
* iso/bundle.py STUBS["crucible6.schema"] does not provide A_WAIT, which PopLearner(action_blind=True) uses, so an
  action-blind learner cannot be built in any jailed learner role.
* Scoring is unaffected: WS-N's jailed-predictor server sets that public action id from the evaluator's schema.
  Track A training runs in-process (procedural isolation), so nothing current is blocked.
* Fix before any jailed training of an action-blind learner: add the public constant to the stub and re-run the E11
  bundle tests. Owner: WS-O / WS-EL.

### C6-GEN-1 (minor, open): L2 admission does not establish that the gated chain is reachable from the episode start (D6-84)
* S2 checks that the target's reactants, its catalyst and the gated reaction's co-reactants are present (near-free),
  not that there is enough of them.
* The D2 witness is handed a kit, so it shows only that the gate can be opened, not that an agent starting from
  state0 can gather, load, heat and harvest within its 300 energy.
* WS-CD's diagnostic (scripts/l2_diag.py Q1) on 32 development worlds: 31 are reachable from the real start (median
  123 energy needed). val 6 cannot supply the matter: its target consumes 2 units of a species, the gated reaction
  needs 1 more, and the world has one 1-unit deposit and no source. One training world is feasible only at exactly
  300 energy.
* It did not cause the first L2 gate failure, which occurred in every world (D6-84).
* Fix before any new L2 world pool: admit with a from-state0 gather-and-heat witness (as l2_diag Q1) with an energy
  margin, or filter the pools with it and record the filter. Owner: WS-CD.

### C6-PROC-4 (minor, open): the L4-T scorer manifest does not record argv or the registry path (review R-L4T F5, D6-89)
* score-20261208/manifest.json records registry_entry_sha256 (f92491f1..., matching only the e82c2a5f9 entry) but not the
  command line or the --registry path used. The record is consistent; future scorers record argv and the registry path.
* Related lesson (F2): commit target SHA256SUMS before minting a sealed set, not only the source hashes.

### C6-E12-1 (MAJOR for any future E12 version, open; owner WS-EL): proc_e12v2.kill_spec breaks the registered "mid_update ... k >= 4" (review R-E12v2 F1, D6-67)
* kill_spec clamps k to the chunks that remain after the newest commit (evalx/proc_e12v2.py:213):
  * B: k = 3, 2, 1 after commits at u = 50, 60, 70;
  * A/C: k = 2 after u = 140.
* B1's evidence kill (k = 1) therefore fired during XLA compilation of the resumed process's first chunk call, not
  during update execution.
* The m3_killhook docstring (lines 7-9) makes the same false promise. tests/test_evalx_e12v2.py tests kill_spec only on
  an empty run directory, so the clamp is never exercised.
* E12/v2's verdict is unaffected: C1 holds without that kill (D6-67).
* Fix before any future E12 version:
  * enforce k >= 4 (for example, change the kind when fewer than 4 chunks remain), or state the exception in the
    frozen text;
  * add a kill_spec test on a directory that already has commits;
  * fix the docstring;
  * record the observed stage, not only the planned one (F8).

### C6-E12-2 (minor, open; owner WS-EL): E12/v2 orchestrator and R2 gaps (review R-E12v2 F2-F9, D6-67)
* F2: only identity refusals happen before any write.
  * The curve-prefix, state-header and carry-leaf refusals come after a timing.jsonl write and after set-aside or
    truncation (scripts/m3_resume.py:308-330).
  * D6-65's "every refusal path raises before any write" was overstated (corrected in D6-67). E12.C5's refusal
    controls (d)-(h) are all identity refusals, so they are unaffected.
* F3: the orchestrator does not itself check C4's "nothing a commit record references is missing".
* F4: C5 does not check that the corruption was actually applied.
* The reviewer verified F3 and F4 independently for E12/v2.
* Notes:
  * F5: the fragment test accepts a prefix of any reference row.
  * F6: a commit record is not required to list its state file.
  * F7: identity.json omits CPU model / ISA and --deadline. A resume on another CPU model is accepted, not refused;
    that is outside E12/v2's scope.
  * F8: the record's stage labels are planned, not observed.
  * F9: the per-run SHA256SUMS is written non-atomically.
