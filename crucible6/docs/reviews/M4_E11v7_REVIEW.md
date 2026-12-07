# M4 independent review: E11/v7 (C22'' private jail directory; C19'(b) orchestrator-read RSS)

Reviewer: workstream R (independent, skeptical). Date: 2026-12-07.

Subject: E11/v7 as registered at feat 8c5fe0699 (`proposed_criteria_v7` block c674c68b…, O.json 7c301365…). It
addresses review M4_E11v6's two scope findings:
- R-E11v6-1 → C6-ISO-13, through C22'';
- R-E11v6-2 → C6-ISO-14, through C19'(b).

WS-O evidence: c6/iso15 f01cedbee, `evidence/E11v7.json`, raw `/workspace/crucible6-work/e11v7-evidence/8c5fe0699/`
(SHA256SUMS fb7da405…, 22/22 verify; archive 624f3533…, as recorded).

## Verdict: ACCEPT

E11/v7 reproduces from a fresh clone: 22/22 on CPUs 104-111, 04:31-04:42 UTC, with other jail suites held off. My
own recomputation agrees with WS-O on every fact of C19' and C22''; only timing and noise values differ.

Both v6.1 scope findings are resolved:

- **C19'(b) is now a real measurement.**
  - The orchestrator reads `/proc/<pid>/status` for the right process: the pid is the verifier's self-reported pid,
    the uid is the verifier's role uid, the command line is the verifier's, it has 8 threads and no child processes.
  - Every one of the 9 readings is positive in both runs.
  - The 96 MiB positive control is seen growing by 98,560 kB.
  - My ~100 Hz sampling (2,043 reads, 0 failed) through a tiny no-read flood plus 64 × 1 MiB frames on a second
    channel peaks at +5,428 kB; the kernel's high-water mark (VmHWM) rose +6,324 kB. So no spike between the
    registered readings comes near the 64 MiB bound. The 9-point method under-reads the true peak by about 3 MB here.
    Reading VmHWM at the end would make it exact.
- **C22'' is exact inside the run's private jail directory.**
  - My three leaks that C22' missed are now positive-control plants, and each is found and counted: root-owned
    direct by the run; root-owned direct by a double-forked descendant; owned by a uid an unjournaled descendant
    claims.
  - In my own harness, which reproduces a v7 run's measurement, a run with no leak inside the directory leaves 0
    leftovers.
  - The private directory (1.95 GB, mostly rebuilt learner-root bases) is removed at the end.

What C22'' does **not** see, demonstrated (none of it is counted):

| leak by a process of the run | C22'' | on disk afterwards |
|---|---|---|
| S1: root-owned per-run entry written to the **shared** jail directory by path | listed as a finding (not counted, by design) | yes |
| S2: entry there owned by a uid that a detached descendant claimed after dropping the run's environment | not seen (declared residual) | yes |
| S5: an entry there without a per-run prefix | not seen | yes |
| S3: a directory elsewhere under `/var/tmp` | not seen (outside C22''s scope) | yes |
| S6: a detached descendant that recreates the private directory after `measure_v7` removed it | not seen | yes, until a later run clears it as stale (no owner marker) |
| S7: a uid claim kept by a detached descendant after the run | not seen | yes (claim file) |
| S4: leftovers in the private directory named like caches (`code-…`, `root-…`) | not counted (cache recognition is by prefix) | no: removed with the directory |

Every one of these needs a creator that deliberately bypasses `fs.base()`, hard-codes a path or detaches past the
run's end. No creator in `crucible6.iso` does that, and the honest runner cannot do it by accident through the jail
API. C22'' measures exactly what it should for the runner's own code, and the private directory makes the
measurement immune to concurrent sessions, which was the purpose of v6.1 and v7. I record the outside-the-directory
cases as a scope note rather than a defect.

Recommended wording:

> E11 PASSED at v7 (review M4_E11v7_REVIEW): C1-C22 hold, with C19'(b) measured by the orchestrator and C22'' exact
> within the run's private jail directory. A creator that deliberately writes outside that directory (the shared jail
> directory by path, elsewhere under /var/tmp) or detaches past the run's end is outside C22''; root-owned per-run
> entries in the shared directory are listed as findings.

## 1. Is everything else unchanged from v6.1?

- **Criteria.**
  - The v7 block lists only E11.C19' and E11.C22''.
  - Clause by clause against v6/v6.1 C19: (a), (c), (d) and (e) are **word for word**; only (b) and its positive
    control change.
  - C22' is replaced by C22''.
  - The earlier blocks are unchanged at 8c5fe0699 (v6 39c5c97c…, v6.1 c4297648…).
- **Code in `crucible6.iso`**, from 3b492124f to 8c5fe0699: only the declared mechanism.
  - `fs.py`: SHARED_BASE, use_base, host-wide UID_CLAIMS, PRIVATE_ENV, proc_rss_kb, the journal's directory field.
  - `hygiene.py`: PrivateBase, leftovers, _Descendant, measure_v7.
  - `e11.py`: the v7 procedure, the orchestrator RSS readings, rss_control, check_c19v7, check_c22v7.
- **Undeclared, outside `crucible6.iso`.** `evalx/science/{tester,sources,scoring}.py` changed in this range
  (0c7155dcd, "natural coverage", C6-SCI-2 / D6-45, the response to my E9 review). It adds the `natural` and
  `learning` modes, per-source verdicts and disagreement findings. E11's C17 and C20 exercise the tester in mode
  `e9`, whose search is unchanged, and both pass in my run and WS-O's. The v7 block should still name this change,
  since C17 and C20 now run against changed tester code.

## 2. Re-execution and recomputation

- Fresh `git clone --shared` at 8c5fe0699 (clean; deleted afterwards).
- `python -m crucible6.iso.e11 run --procedure E11/v7 --cores 104-111` under `taskset -c 104-111`, no GPU.
- Result: **22/22**. `check` reproduces `all_pass True` on my raw and on WS-O's.
- Own recomputation: `m4_e11v7_evidence/recompute_v7.py`, my v6.1 recompute with C19'(b) and C22'' read from the raw
  directly.

| fact | reviewer | WS-O |
|---|---|---|
| C19'(b) readings (kB) | 38,604; 39,500; 40,396 ×5; 42,012 ×2, all positive | 38,468; 39,364 ×6; 41,976 ×2 |
| growth | 3,408 kB (bound 65,536) | 3,508 kB |
| control | +98,560 kB (≥ 65,536) | +98,560 kB |
| C22'' leftovers | none; journal 448 records, 107 created, 65 uids | same |
| run entries in the shared directory / root-owned findings | none / none | none / none |
| positive control | 5 of 5 plants found, 0 extra, cleaned, claim released | same |
| concurrency control | alive, outside the tree, 3 entries in the shared directory, listed by the window rule, none counted | same |
| private directory | removed (1,950,640,670 B) | removed (1,950,640,654 B) |

Every other criterion matches WS-O, apart from timing and residual-channel noise.

## 3. Adversarial work

All on CPUs 104-111, after the evidence run, with other jail suites held off (I reported my start and stop to the
coordinator).

### C19'(b) (`c19b_probe_v7.py` → `c19b_probe.json`)

- **A different pid?** No. The read pid is the verifier: its self-reported `status` pid, its `/proc` uid equal to its
  role uid, the verifier command line, 8 threads (main, control, two per channel), and no child processes where
  memory could live outside the read.
- **RSS sampled between spikes?** At ~100 Hz through the attack: maximum growth 5,428 kB, VmHWM growth 6,324 kB.
  The bounded inbound queues (8 per channel), the 4 MiB outbox drop and the immediate REJECT of large non-canonical
  texts keep any transient far below 64 MiB.
- Recommendation: also read VmHWM at the end, so the measured value is the peak, not a sample.

### C22'' (`c22pp_leaks_v7.py` → `c22pp_leaks.json`)

- The harness reproduces e11._run's v7 order: PrivateBase, then Journal, then a shared-directory listing, then a real
  Cluster opened and closed, then the leaks, then `hygiene.measure_v7`. It checks the disk independently after the
  measurement.
- The results are in the verdict table.
- `measure_v7` itself passed with my leaks present: 0 run leftovers, 0 run entries in the shared directory, the 5
  plants found, the private directory removed, and S1 listed among `shared_root_owned_in_window`.
- Every leak, the descendants' claims and the recreated private directory were removed afterwards (`cleaned: true`).

Optional hardening, none needed for the verdict:
- count root-owned per-run entries that appear in the shared directory during the window, since evidence runs hold
  other jail users off;
- list top-level `/var/tmp` changes in the window as findings;
- after the measurement, check that no live process carries the run's journal or private-directory environment,
  which would catch S6-style lingerers.

## Files

- `m4_e11v7_evidence/recompute_v7.py`, `compare_v7_out.json`: independent recomputation, reviewer vs WS-O.
- `m4_e11v7_evidence/c19b_probe_v7.py` (with `rattack7.py`), `c19b_probe.json`: the C19'(b) probe.
- `m4_e11v7_evidence/c22pp_leaks_v7.py`, `c22pp_leaks.json`: the C22'' leak harness (every leak removed afterwards).
- Raw output (outside the repo): `/workspace/crucible6-work/e11v7-review/`, with SHA256SUMS (sha256 91312b54…).
