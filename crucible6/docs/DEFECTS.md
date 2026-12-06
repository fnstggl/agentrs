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

### C6-ISO-6 (medium, host risk, open): jailed learner can change its CPU affinity; no CPU-time limit (review M3_E11v3_REVIEW)
* area: isolation (seccomp / rlimits)
* summary: sched_setaffinity(0, {100}) succeeded inside the jail; the container cpuset is 0-111, so live-CAM cores 0-23
  are reachable; no RLIMIT_CPU; up to 288 threads. The reviewer did not move onto reserved cores. Owner: WS-O (deny
  affinity/scheduler changes after pinning, CPU-time budget, thread cap; E11/v4 C15). Until fixed: no jailed learner
  runs outside acceptance probes.

