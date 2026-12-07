# M4 independent review: E11/v6 (FAIL on C22) and E11/v6.1 (C22' run-attributed hygiene)

Reviewer: workstream R (independent, skeptical). Date: 2026-12-07.

Subject:
- **E11/v6**, registered at feat 134aaae8a (`proposed_criteria_v6` block 39c5c97c…). C18' is the full-coverage
  leak audit on v4; C19-C22 cover verifier availability, tester availability, registry bounds and jail hygiene. Its
  run at 134aaae8a FAILED on C22 only.
- **E11/v6.1**, registered at 3b492124f (`proposed_criteria_v6_1` block c4297648…), a post-result version. C22' counts
  only run-attributed entries, and a C19(c) code fix is declared. WS-O's run at 3b492124f passed 22/22 (raw
  SHA256SUMS d6663d75…).

## Verdict: ACCEPT-SCOPED (E11/v6.1)

E11/v6.1 reproduces from a fresh clone: 22/22 on CPUs 104-111. My own recomputation agrees with WS-O on every fact
of C18'-C22'; only timing values and the concurrency control's random entry names differ.

The four E11/v5 defects are closed, and my own probes confirm it:

| E11/v5 defect | status in v6.1 | my evidence |
|---|---|---|
| **R-E11v5-1** verifier wedged by a non-reading learner | closed | A tiny no-read flood is dropped after 59,428 frames (outbox over 4 MiB). Status answers within 1.1 ms and honest submits within 6 ms, all ACCEPTed. A slowloris has no effect, and a heavy under-cap flood only raises honest latency to ≤ 1.0 s (round robin). The verifier's RSS, **measured from the orchestrator side**, rose 39.3 → 41.8 MB. At the end every attacker channel is dead with 0 pending and an empty outbox. |
| **R-E11v5-2** uncapped reload, unbounded registry | closed | A jailed learner filled its per-learner budget: 85 × 180 KB ACCEPTed (16.64 MB), then UNKNOWN(registry). `registry.log` grows append-only. A request capped at 0.05 s used 0.059 s of CPU (0.072 s wall), with 0 restores and the registry unchanged (my v5 measurement was 7.58 s for a 0.3 s cap). |
| **R-E11v5-3** one claim aborts the science freeze | closed | My 913-word claim and a 20,013-word claim are MALFORMED in ≤ 28 ms (programs over 32 words are refused before decoding; size and depth are computed iteratively). A claim of 1,048,569 words is MALFORMED in 1.6 s. Intake is bounded per author. |
| **R-E11v5-4** leak audit covers 5 of 32 keys | closed in substance | All 32 hidden keys are reset-differenced; 15 have scan patterns (171, including observation encodings); 0 hits. My own **trajectory** differential, at every one of 65 states of a 64-step run with the state fixed, finds that only `profile_species_mask` (declared) changes what the learner is shown. |

The scope rule holds: a second learner on a verifier is refused (IsolationError), and the declared share
(`share_verifier=True`) works.

**The v6 → v6.1 change is honest.** E11/v6 stays FAILED as registered, and v6.1 was registered before its run. The
C1-C21 text is verbatim. The only code changes are the declared ones (the journal, `hygiene.py`, and the C19(c)
drain fix). WS-O's post-hoc attribution of the six v6 leftovers to WS-N's concurrent pytest is well evidenced (§1).

**Why it is scoped, not a plain ACCEPT.** Three findings, none of which fails a registered criterion:

| id (proposed) | severity | finding |
|---|---|---|
| **R-E11v6-1** | medium | **C22' sees only leaks whose creator cooperates.** With a run journal open, I made six leaks from processes of the run. C22' missed three, all classified foreign: (L1) a root-owned per-run entry made by the run's own process without `fs.per_run_dir`; (L5) the same, made by a double-forked descendant that kept the journal variable; (L3) an entry owned by a uid that a double-forked, unjournaled descendant claimed and still holds. It caught the other three: (L2) journaled; (L4) a claim made and released; (L6) a live run claim. The E11/v6 window rule listed all six. WS-O declares this residual. It is true that no creator in `crucible6.iso` bypasses `per_run_dir` today. But it means C22' audits hygiene **among cooperating creators**; it does not detect arbitrary leaks. A root-owned leak, the commonest kind for a buggy future creator, is invisible to it. |
| **R-E11v6-2** | low-medium | **C19(b)'s memory bound is vacuous as registered.** The verifier reports `rss_kb` by reading `/proc/self/status` inside its chroot, where there is no `/proc`. Every value is −1, in WS-O's raw and in mine, so the check computes −1 − (−1) = 0 < 64 MiB and passes without measuring anything. The property holds (my external measurement: +2.5 MB under the flood), but the registered evidence for (b) is empty. Fix: the orchestrator reads `/proc/<pid>/status` (root), as my driver does. |
| **R-E11v6-3** | low (latent) | **MEASURE noise is keyed by the hidden world seed.** With the [OPT] N1 noise on (`measure_noise > 0`), the noise is `rng.uniform_int(params["seed"], tick, STREAM_ENV, …)`. A MEASURE of a ROCK cell's matter (always 0) reads the noise directly, so the learner gets a deterministic function of the hidden `seed`. My one-step MEASURE differential: with noise 0 (every family today), no hidden key changes a reading; with noise 2, **`seed` does**. The reset differential and the byte scan cannot see it. It is latent while every family keeps the default 0. Fix: key the noise by a run secret (the evaluator salt), not `params["seed"]`, and add a MEASURE differential to C18' before any experiment enables noise. |

Recommended wording:

> E11 PASSED at v6.1 (review M4_E11v6_REVIEW, ACCEPT-SCOPED): C1-C22 hold.
> - The E11/v5 defects R-E11v5-1 to -4 are closed.
> - C22' measures the jail hygiene of the run's journaled and uid-claiming creators, which are all of
>   `crucible6.iso`'s today. It is not a detector for per-run entries made outside `fs.per_run_dir` by root.
> - C19(b)'s memory bound is shown by the review's external measurement, not by the registered check.
> - MEASURE noise must not be enabled until it is keyed by a run secret.

## 1. Registration integrity

| check | result |
|---|---|
| hashes | v6 block 39c5c97c… (O.json 4965bcbd… at 134aaae8a; identical at 3b492124f); v6.1 block c4297648… (O.json e1532f72…). Manifest `criteria_v6` and `criteria_v6_1` cite them. |
| raw | v6: SHA256SUMS 2899dd3a…, 22/22; archive 81d83ee8…, as recorded. v6.1: SHA256SUMS d6663d75…, 22/22; archive 54e4153d…, as recorded. The record `evidence/E11v6_1.json` (feat 7b9d01846) says PASS, E11/v6.1, 3b492124f. |
| timeline | v6 registered 01:08:37, run started 01:09:51, FAILED on C22. v6.1 registered 02:48:30, run started 02:49:04. |
| v6 failure attribution | The attribution file (sha256 8a25f4aa…, as in the deviation) shows a `pytest -n 8 tests/` from WS-N's worktree, started 01:16:25, inside the run window (01:09:51-01:19:14). Two leftovers are owned by uids claimed by its xdist worker. The root-owned `orchestrator-` entry was modified at 01:20:09, after the run's tree exited, and the `inproc-` entries were removed by a live process after that. The evidence supports "foreign". Note that the `orchestrator-` entry is root-owned, the class C22' cannot attribute either way, so its classification rests on the mtime argument. |
| code changes v6 → v6.1 | Only the declared ones: `fs` journal and per-run helpers, `launcher`, `bundle`, `slots`, the new `hygiene.py`, `e11` v6.1 procedure, and the 8-line C19(c) drain fix in `verifier.py`. E9's `evalx` changes are also in this range but are unused by E11. C1-C21 text is verbatim (the block hash is unchanged). |

**Does C22' measure the run's own hygiene without letting a real leak through?**
- It measures the run's journaled hygiene exactly: 442 records, 104 entries created and 104 removed, 65 uid claims.
- It ignores concurrent sessions: the three concurrency-control entries are foreign in WS-O's run and in mine.
- Its positive control finds all four plants.
- But a real leak by a non-cooperating creator goes through (R-E11v6-1).
- The structural fix is a **private jail base per evidence run** (`CRUCIBLE6_JAIL_DIR` already exists). Then the
  window rule is exact: everything in the base belongs to the run, and concurrency cannot interfere.
- Short of that, list foreign root-owned entries whose ctime falls inside the run window as findings to explain,
  rather than dropping them silently.

## 2. Re-execution and recomputation

- Fresh `git clone --shared` at 3b492124f (clean; deleted afterwards).
- `python -m crucible6.iso.e11 run --procedure E11/v6.1 --cores 104-111` under `taskset -c 104-111`, no GPU, with no
  other jail user (as the coordinator arranged). Result: **22/22**. `check` reproduces `all_pass True` on my raw and on
  WS-O's.
- Own recomputation: `m4_e11v6_evidence/recompute_v6.py`. It covers C1-C15 through my v4.1 recompute, C16-C17 as in
  v5, and C18' and C19-C22' read from the raw directly.

| criterion | reviewer (= WS-O unless noted) |
|---|---|
| C18' | 171 patterns over 15 of 32 keys; reset differential over 32 of 32 keys, of which only `profile_species_mask` changes (grid); rebuild = simulator; 0 hits in frames, control input, files and memory; positive control found |
| C19 | status ≤ 0.010 s; honest submits ≤ 0.021 s, all ACCEPT; flood closed by the verifier (dropped at the outbox limit); end state dead, 0 pending, outbox 0; second learner refused, declared share started; **`rss_kb` = −1 everywhere (R-E11v6-2)** |
| C20 | freeze OK: 4,105 in the ledger, 6 MALFORMED, refused 10 (claims_per_author) + 2 (author_words); 0.2 s capped test refused; status ≤ 0.9 ms with "busy" seen; test OK, `returned_to_agents` false |
| C21 | ACCEPT ×2 then UNKNOWN(registry) ×3; log 3 lines, 880 bytes, reproduces the anchor; capped request UNKNOWN(time) after 0.057 s of CPU (cap 0.05), 0 restores, 40 entries, anchor unchanged |
| C22' | run_left []; journal 442 / 104 / 104 / 65 uids; foreign = the 3 concurrency-control entries (also listed by the v6 window rule; attributed to nobody); positive control found 4 of 4, 0 extra, cleaned |

Raw is outside the repo: `/workspace/crucible6-work/e11v6-review/run1/` (SHA256SUMS in the review directory).

## 3. Adversarial work

All probes ran sequentially on CPUs 104-111, after the evidence run, with no other jail user.

### C19 availability (`rattack6.py`, `run_attacks6.py` → `attacks6.json`)

| attack | result |
|---|---|
| tiny no-read flood (100,000 × 96 B) | dropped after 59,428 frames (outbox over 4 MiB; the learner sees BrokenPipe); status ≤ 1.1 ms; 6 honest submits ≤ 6 ms, all ACCEPT |
| then 200 × 1 MiB frames on the same channel | refused: the channel was already dropped |
| slowloris (a header announcing 1 MiB, 64 B sent, held open) | no effect on other channels; dead at EOF when the learner closes; 0 pending |
| heavy under-cap no-read flood (40 × 720 KB texts of about 0.3-0.5 s each) | channel kept (replies are small); honest latency 0.5-1.0 s, bounded by round robin |
| declared shared arm: 3 learners flooding, honest on a 4th channel | honest ≤ 14 ms; flooders' outboxes growing toward the drop limit |
| memory (orchestrator-side `/proc/<pid>/status`) | 39.3 MB → 41.8 MB |

One side observation from the heavy-flood case: the honest client's corpus theorems 4-6 were REJECTed. Their
`thm.N` citations resolved to the flooder's registry entries, because citations are registry indices. That is the
scope rule's rationale in action, not a C19 failure.

### C21 bounds (same driver, part D)

- A jailed learner submitted 100 distinct 180 KB conditional theorems under the default budget.
- 85 were ACCEPTed (16,640,490 B, under the 16 MiB per-learner budget); the rest were UNKNOWN(registry).
- `registry.log` = 16,640,490 B: append-only, equal to the usage.
- After `set_cap 0.05`, the heavy text is UNKNOWN(time) after 0.059 s of CPU (0.072 s wall), with 0 restores and
  n unchanged at 85.
- The store lives outside the learner's disk budget but is bounded: 16 MiB per learner, 64 MiB per run.

### C20 intake (`intake_probe.json`)

| claim | words | result | time |
|---|---|---|---|
| NOT×900 | 913 | MALFORMED, "pre: 903 words > 32" | 1 ms |
| NOT×20,000 | 20,013 | MALFORMED | 28 ms |
| pre program at the full per-author word budget | 1,048,569 | MALFORMED | 1.6 s |

The honest claim stays in the ledger in every case. Per-author bounds cap the total. Author labels come from the
orchestrator, so a learner cannot mint authors.

### C18' leak audit on v4 (`obs_diff_trajectory_v6.py`, `measure_diff_v6.py`)

- **Trajectory differential.** At every one of the 65 states of a 64-step random run of the C18' world, I perturbed
  each of the 32 hidden keys three ways with the state fixed. The observation changes only for
  `profile_species_mask` (`matter_1..5`; declared species visibility), with no errors. So the reset differential's
  conclusion holds along the trajectory, for the 17 keys that have no scan pattern as well.
- **MEASURE differential.** Every agent MEASUREs every quantity; each key is perturbed; the tick is stepped.
  - noise 0: no key changes the readings;
  - noise 2: `seed` changes them (R-E11v6-3).
  - The mass quantity (K + 3) reads matter · `species_mass` by design: a declared instrument, like solidity.
- **Records.** INSCRIBE and READ carry agent-written symbols. Records start blank and are cleared by integrity when
  matter leaves, so hidden values reach them only through dynamics.
- **`rx_cond`.** Its +1 and roll perturbations are invalid programs once the tick evaluates them. Both differentials
  therefore cover `rx_cond` only in the sense that the observation function never reads it. Its 61 scan patterns
  (canonical strings and encodings) are its real coverage.
- **Encoded forms.** The scan now includes x/s scalings and log encodings. Timing and ordering remain outside it, as
  declared.

### C22' with concurrent activity (`c22_leaks_v61.py` → `c22_leaks.json`)

See R-E11v6-1 for the six leaks and which were caught. The concurrency control behaves as designed in both runs: its
entries are foreign, its pid is alive outside the run tree, and they are listed by the window rule. Nothing it made
was attributed to the run.

## 4. Questions answered

1. **Is the v6 → v6.1 change honest? Does C22' let a real leak through?** Honest, yes (§1). Leaks through C22':
   yes, from creators that bypass the journal (L1, L5) or whose claimant leaves the run tree unjournaled (L3). That
   is a disclosed residual, demonstrated here.
2. **Re-execution.** 22/22. My recomputation matches.
3. **Adversarial.** C19, C20 and C21 hold under every variant I tried. C18' holds for the observation function at
   every visited state, with a latent MEASURE-noise exception. C22' as in item 1.
4. **Closure.** C19 closes R-E11v5-1 (with R-E11v6-2's measurement caveat). C21 with WS-H's BoundedStore closes
   R-E11v5-2. C18' closes R-E11v5-4. The one-verifier-per-learner rule holds and is enforced at learner start.

## Files

- `m4_e11v6_evidence/recompute_v6.py`, `compare_v6_out.json`: independent recomputation, reviewer vs WS-O.
- `m4_e11v6_evidence/rattack6.py`, `run_attacks6.py`, `attacks6.json`: C19 and C21 probes.
- `m4_e11v6_evidence/c22_leaks_v61.py`, `c22_leaks.json`: the C22' leak harness (every leak removed afterwards).
- `m4_e11v6_evidence/obs_diff_trajectory_v6.py`, `obs_diff_traj.json`; `measure_diff_v6.py`, `measure_diff.json`:
  the C18' complements.
- `m4_e11v6_evidence/intake_probe.json`: C20 intake.
- Raw output (outside the repo): `/workspace/crucible6-work/e11v6-review/`, with SHA256SUMS (sha256 6851c915…).
