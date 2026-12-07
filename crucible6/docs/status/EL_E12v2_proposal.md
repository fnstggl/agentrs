# E12/v2 proposal: M3 PPO training runs resume reproducibly after SIGKILL (workstream EL, 2026-12-07)

**Status: PROPOSAL.**
* Nothing has been run for evidence.
* The lead registers the procedure before any evidence run. An independent review follows the evidence.
* Only the exploratory determinism probe of section 2 has been run, pinned, about 0.9 CPU-hours.

E12 states: "experiments resume reproducibly after process or machine interruption". E12/v1 (PROCEDURES.md section
E12) covers kernel-recorded world experiments with a stand-in learner. It explicitly does not cover the PPO training
loop (review R-K-4). E12/v2 covers M3 PPO training runs (`scripts/m3_pilot.py train`).

## 1. What exists today, and why it is not enough

`m3_pilot train --resume <dir>` is a **diagnostic continuation of a FINISHED run**. Its limits:
* It loads `final.msgpack`, which holds the per-group parameters, optimiser state, per-group RNG and n_updates, with
  the hidden state zeroed.
* It then starts a NEW carry: the environment is reset, the rollout key becomes `PRNGKey(seed + 7919 * start)`, and
  the count-bonus counts are reset.
* So the continued trajectory differs from an uninterrupted one by design, and there is nothing to resume a run that
  was killed mid-way.
* The run directory is also not crash-safe:
  * checkpoints are written in place, so a kill leaves a truncated file;
  * `curve.jsonl` and `train.log` are opened in append mode, so re-running the same command duplicates rows;
  * `meta.json` is rewritten at the end;
  * there is no commit record.

E12/v2 therefore needs a **prerequisite implementation (R2, "crash resume")**, specified in section 3, before any
evidence run. The legacy `--resume` stays as a separately named diagnostic feature and is not covered.

## 2. Determinism of the trainer on XLA CPU (measured)

**Probe.**
* Script: `scripts/e12v2_determinism_probe.py`, F2 L1i-r, the no-channel arm, m3_pilot.HP, 64 worlds, seed 0,
  4 updates.
* Hashes taken:
  * the full trainer carry: env state, observations, first flags, rollout key, count-bonus counts, and the learner
    groups (params, optimiser state, per-group RNG, n_updates) with the recurrent state;
  * `PL.save(state)`, which is what m3_pilot writes as `ckpt_*.msgpack`;
  * every per-update metric (the curve rows).
* Variants:
  * U: uninterrupted, chunks of 2;
  * S: 2 updates, then the full carry to host bytes and back (np.save / np.load), then 2 more;
  * R: one chunk of 4.
* Separate processes test run-to-run determinism. Different taskset widths test the thread count.
* jax / jaxlib 0.12.1; Intel Xeon Gold 6330.
* Raw outputs: `/workspace/crucible6-runs/e12v2-probe/` (SHA256SUMS).

| process | trainer | CPUs (taskset) | variants | carry | ckpt state | metrics |
|---|---|---|---|---|---|---|
| sd-a | single device | 4 (24-27) | U, S, R | 5175833249a700d8 (all 3) | c2710fac4bd5b13b | cc58caa6e19784a0 |
| sd-b | single device | 4 (28-31) | U | 5175833249a700d8 | c2710fac4bd5b13b | cc58caa6e19784a0 |
| sd-2cpu | single device | 2 (36-37) | U | 5175833249a700d8 | c2710fac4bd5b13b | cc58caa6e19784a0 |
| sd-cb | single device + count bonus | 4 (32-35) | U, S | 48ca19134df9a084 (both) | ed41f1c847d56d5a | f5ba37a0528b29f2 |
| dp-a | 4-device data parallel | 8 (80-87) | U, S, R | 0c4112390d924990 (all 3) | 68faf69e1c72c990 | 8012c08acdae4076 |
| dp-b | 4-device data parallel | 8 (88-95) | U | 0c4112390d924990 | 68faf69e1c72c990 | 8012c08acdae4076 |
| dp-flags | 4-device DP with Step 1's XLA flags (eigen multi-thread, intra-op 2, OMP 2) | 8 (80-87) | U, S | 0c4112390d924990 (both) | 68faf69e1c72c990 | 8012c08acdae4076 |

The combination "data parallel + count bonus" (unit type C) was not probed. E12.C6 covers it.

**Finding: the trainer is bit-deterministic** in every comparison made:
* run to run, in separate processes;
* across thread counts for the single-device trainer (2 vs 4 CPUs);
* across XLA thread flags for the data-parallel trainer;
* across chunking (2 + 2 vs 4);
* across a full-carry host round trip in the middle.

No source of non-determinism was observed, so E12/v2 uses **byte equality, with no tolerance**.

Where non-determinism could in principle enter, and how the procedure handles each source:
* **XLA CPU reductions and multithreading.** Observed independent of thread count here, but not proven in general.
  Reference and interrupted runs use the same command, XLA_FLAGS, OMP_NUM_THREADS and CPU-set width.
* **Cross-device psum order** in the data-parallel trainer. Observed fixed. Same control as above.
* **Machine, CPU model, jax / XLA version.** Code generation may differ. Not tested (section 7).
* **Host side.** Curve rows are `json.dumps(float(x))` of float32 metrics; checkpoints are msgpack of numpy arrays
  plus a sort_keys JSON header. Both are deterministic given equal arrays (the ckpt-state and metrics hashes above).
  Wall-clock fields (train.log timestamps, meta `started`, `wall_s`) are not deterministic. They are moved out of
  the compared files (section 3).

The probe is short: 4 updates. The evidence run re-establishes the premise over the full unit length with a
second, independent uninterrupted reference per unit type (E12.C6). If that fails, E12/v2 fails; there is no
fall-back to a tolerance inside v2.

## 3. Prerequisite R2: crash resume in m3_pilot train (to be built and unit-tested before registration)

* **Identity.** `identity.json` is written once, atomically, at the first start. It holds the sha256 of:
  * family, level, arm, signal, seed, planned_updates, chunk, ckpt_every;
  * HP, SYM_ENT, silence_bias, the count-bonus declaration;
  * devices, worlds_per_device, N_WORLDS;
  * the training pool's CONTENT sha256 (as in EL_M3_pools.json);
  * the PopLearner header;
  * the git tree hashes of crucible6/src and crucible6/scripts.

  Every re-invocation with the same `--out` recomputes the identity. It refuses, with a non-zero exit, a stated
  reason, and no write, if anything differs.
* **Checkpoint = the full trainer carry**, except the constant pool tensors `es["pool_p"]` and `es["pool_s"]`. Those
  are rebuilt from the recorded pool, and their sha256 is in the identity.
  * For the data-parallel trainer, every device's carry is stored. On save, the learner groups of all replicas must
    be identical.
  * The file is `state_{u:05d}.msgpack`. It carries a header with u, the identity sha256, and the sha256 of the
    curve prefix (rows 1..u).
  * `ckpt_{u:05d}.msgpack` (PL.save, the existing format) is kept beside it for evaluation, and `final.msgpack` at
    the end.
* **Write protocol per chunk** (chunk divides ckpt_every):
  1. The chunk is computed.
  2. Its curve rows are appended to `curve.jsonl` and fsynced.
  3. If u is a checkpoint update: each file is written to `*.tmp`, fsynced, renamed, and the directory fsynced.
  4. Then a commit record `{u, files: {name: sha256, bytes}, curve_prefix_sha256}` is appended to
     `checkpoints.jsonl` and fsynced.

  A checkpoint EXISTS only when its commit record is complete and every listed file matches its sha256. After the
  final update, `final.msgpack` is committed the same way, followed by `complete.json` (identity sha256 and final
  u).
* **Resume = re-invoke the identical command.**
  1. Verify the identity.
  2. Scan `checkpoints.jsonl` from the end. A torn last line counts as uncommitted.
  3. Take the newest record whose files all verify. Every record that fails is logged as REFUSED (never loaded), and
     its files are set aside as `*.refused-<n>`.
  4. Restore the carry (pool tensors rebuilt and hash-checked).
  5. Truncate `curve.jsonl` to u rows after checking the prefix sha256. Rows beyond u, the abandoned tail, are set
     aside as `curve.abandoned-<n>.jsonl`.
  6. Continue with the same chunk schedule.

  With no committed checkpoint, the run starts from scratch. Init is deterministic, so this is the reference's start.
  With `complete.json` present, the command exits 0 without writing.
* **Logs and timings.** `train.log`, with timestamps, resume and refusal records, is not compared.
  `meta.json` keeps identity fields only. Wall-clock fields go to `timing.jsonl`, which is not compared.
* **Kill hooks for E12 only.** An environment variable `CRUCIBLE6_E12V2_KILL=<stage>:<k>[:<frac>]` makes the
  process SIGKILL itself at the k-th occurrence of a stage (section 4). The hook is inert when the variable is
  unset, and the evidence record notes that it is set only in interrupted executions.
* **Unit tests:**
  * identity refusal (seed, arm, count bonus, devices, pool);
  * torn record;
  * truncated and bit-flipped files refused, with fall-back;
  * curve truncation;
  * round trip of the full carry equals uninterrupted, single-device and data-parallel (as in the probe);
  * every kill stage leaves a directory that resumes to the reference (tiny config, 3-4 updates).

## 4. Procedure E12/v2 (draft for PROCEDURES.md)

**Units.** 12 runs on the recorded F2 L1i-r training pool (1,024 worlds), m3_pilot.HP, 64 worlds, no-channel arm,
team_intake. Learner seeds 12,000 + i, disjoint from every M3 pilot seed; pilots use 19,000 + i.

| type | trainer | CPUs | count bonus | runs | updates | chunk | checkpoint every | checkpoints per run |
|---|---|---|---|---|---|---|---|---|
| A | 4-device data parallel (Step 1's XLA flags, OMP 2) | 8 | no | 5 | 160 | 10 | 20 | 8 (incl. final) |
| B | single device | 4 | no | 4 | 80 | 10 | 10 | 8 |
| C | 4-device data parallel | 8 | yes (frozen D6-53 bonus) | 3 | 160 | 10 | 20 | 8 |

**Executions per run.** Every process runs the IDENTICAL command and environment, on a CPU set of the same width.
1. **Reference:** uninterrupted, into its own directory.
2. **Interrupted:** the identical command into a second directory, SIGKILLed per the kill plan, then re-invoked
   until `complete.json` exists.
3. **Compare.**

**Kill plans**, fixed and recorded before the run, from `rng.hash4` on the run seed as in E12/v1.
* Each run gets 2 kills (one external and one internal, in hash-chosen order). About half the runs get a third, of
  hash-chosen kind.
* Positions are hash-chosen fractions of the run REMAINING at each attempt.
* **External kills.** The orchestrator polls `curve.jsonl`. When the row count reaches the target update, it waits
  a further hash-chosen 0-3,000 ms and sends SIGKILL. A chunk takes about 12-25 s, so this is an arbitrary point of
  the process's work: mostly mid-update, sometimes mid-write.
* **Internal kills.** The process kills itself at the k-th occurrence of one stage:
  * `mid_update`: a timer thread fires a hash-chosen fraction into the k-th chunk computation;
  * `curve_partial`: a hash-chosen fraction of the chunk's curve bytes written, before fsync;
  * `curve_synced`: curve rows fsynced, before the checkpoint write;
  * `ckpt_partial`: a hash-chosen fraction of a state / ckpt tmp file written, before fsync and rename (mid-checkpoint
    write);
  * `ckpt_renamed`: files renamed into place, before the commit record (the checkpoint is written but its
    metadata is not flushed);
  * `ckpt_committed`: right after the commit record;
  * `resume_loaded`: in a resumed process, after the checkpoint is restored and the curve truncated, before the
    first new chunk.

  Internal kinds are assigned round-robin over all runs' internal slots in that fixed order, so that every kind has
  at least 2 planned kills.
* **Landed kill:** a SIGKILL delivered while `complete.json` did not yet exist.

**Criteria (all must hold).**
* **E12.C1 (completion and coverage).**
  * 12 runs, every run with at least 1 landed kill.
  * At least 24 landed kills in total: at least 8 external, at least 12 internal, and at least 2 landed internal
    kills of each of the 7 kinds.
  * No unit raises.
  * Every interrupted run reaches `complete.json`.
* **E12.C2 (final state).** For 12 of 12 runs, the final full-carry state file and `final.msgpack` are byte-identical
  to the reference's. These hold the parameters, optimiser state (including the optax step count, hence the LR
  schedule position), per-group RNG, n_updates, recurrent state, env state, rollout key and counts.
* **E12.C3 (curve).** For 12 of 12 runs, `curve.jsonl` is byte-identical to the reference's. Abandoned tails are set
  aside and counted, and each abandoned row is byte-identical to the reference's row at the same update.
* **E12.C4 (checkpoint files).** For 12 of 12 runs:
  * every committed `state_*`, `ckpt_*`, `init.msgpack` and `checkpoints.jsonl` is byte-identical to the
    reference's;
  * `identity.json` and `meta.json` are identical;
  * no file referenced by a commit record is missing.
* **E12.C5 (negative controls).** Each control is run on copies of interrupted directories (paused after at least 2
  committed checkpoints): 2 copies per control, one type A and one type B.
  * The detection controls must be detected, refused (never loaded, recorded in train.log), set aside, and
    resolved by falling back to the newest verified checkpoint. The run must then complete with C2-C4 equal to the
    reference:
    * (a) the newest committed state file truncated to a hash-chosen fraction;
    * (b) one hash-chosen byte flipped in it (same size);
    * (c) the last commit record torn.
  * The refusal controls must exit non-zero with the stated reason before any write; the directory is unchanged
    (tree hash before = after):
    * (d) the same `--out` with a different `--seed`;
    * (e) with `--count-bonus` toggled;
    * (f) with `--devices` 4 to 1;
    * (g) a different training pool (`--n-train-worlds 512`).
* **E12.C6 (determinism premise).** For one run per type (3), a second uninterrupted reference, in a separate
  process on a different CPU set of the same width, is byte-identical to the first in every compared file.

**Does not establish:**
* recovery from machine or power loss (fsync ordering is exercised, but there is no real power cut);
* resume on another machine, CPU model, jax / jaxlib / XLA version, or with different XLA thread flags or CPU-set
  width for the data-parallel trainer (only the single-device trainer was probed across widths);
* runs much longer than the units (thousands of updates); the mechanism is the same, but bit-exactness over
  2,500 updates is not shown;
* the channel and shared arms, the predictive learner (PL.predict) and v4 worlds;
* evaluation (`m3_pilot eval` is re-run, not resumed);
* the legacy diagnostic `--resume` (fresh environment by design);
* storage corruption other than the three injected kinds; concurrent writers; GPU;
* anything about learning.

## 5. Cost (CPUs 24-39 / 80-95)

* **Timing basis.**
  * Data parallel with Step 1's flags: about 1.2-1.6 s per update on 8 CPUs (Step 1 train logs).
  * Single device: about 2.5 s per update on 4 CPUs (probe).
  * Process start, pool load and compile: about 60 s.
* **Per run.**
  * A or C: reference about 4 min x 8 CPUs, about 0.55 CPU-h. Interrupted: about 160 updates, plus about 25
    recomputed, plus about 3.5 restarts, about 7 min x 8 CPUs, about 0.95 CPU-h.
  * B: reference about 0.29 CPU-h; interrupted about 0.52 CPU-h.

| item | CPU-hours |
|---|---|
| A (5 runs) | about 7.5 |
| C (3 runs) | about 4.7 |
| B (4 runs) | about 3.2 |
| E12.C6 extra references | about 1.4 |
| E12.C5 controls (6 fall-back completions, about 0.4 each; 8 refusals, negligible) | about 2.6 |
| **evidence run total** | **about 19-20, about 45-60 min wall on 32 CPUs** |
| quick and pilot runs before registration (pilot seeds; instrument checks only, as for E12/v1) | about 2 |

* **Implementation before registration:**
  * R2 crash resume and its unit tests: about 2 h;
  * the orchestrator (`proc_e12v2`: kill plans, external killer, comparisons, record): about 2-3 h;
  * the full suite before each push.
* **Ownership question for the lead:** E12/v1's runner lives in `crucible6/evalx` (WS-N), behind
  `python -m crucible6.evalx.accept`. My proposal is:
  * I write `crucible6/evalx/proc_e12v2.py` on c6/el5;
  * WS-N or the lead wires `accept E12` to v2 and adds the section to PROCEDURES.md;
  * or you name a different split.

## 6. Order of work, if approved

1. R2 and its unit tests, with the full suite, pushed.
2. The orchestrator.
3. Quick runs (3-4 updates) and a pilot (4 runs on pilot seeds, about 9 kills), as instrument checks.
4. The lead registers E12/v2 in PROCEDURES.md / ACCEPTANCE_MANIFEST against the file's sha256.
5. The evidence run on a clean commit.
6. Independent review.
