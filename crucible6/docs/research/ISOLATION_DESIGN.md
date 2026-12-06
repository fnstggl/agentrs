# Crucible 6 learner-process isolation: design and prototype plan

Workstream O (isolation and security). Status: **design only**, no `crucible6` code yet. Targets acceptance **E11**
("Learners cannot access hidden state, source code, reference solvers, other learners' private state or evaluation
secrets") and MASTER_SPEC section 20. It refines INTERFACE_CONTRACTS section 8 (isolation model, target) and
section 5 of `docs/research/C5_REUSE_ASSESSMENT.md` (minimal isolation architecture).

Inputs:

- The Crucible 5 sandbox: `crucible/src/crucible/sandbox/{boot,jail,isolation,learnerhost}.py`, `experience/remote.py`,
  `research/v5/{evaluator,fresh,hosted}.py`.
- The C5 fix of C6-REC-2: DEFECTS DEF-O-31, commit `d577b7457` on `c6/o-legacy`, regression tests in
  `crucible/tests/test_v5_learner_jail_sources.py`.
  - The C5 learner jail used to read the whole crucible source tree. It now reads only a client SDK tree and a
    filtered site-packages view, and the host refuses to start if any jail path would expose the sources.
  - Before the fix, from inside the jail, the learner read 10 of 10 probed package files (including
    `economy/needs.py`), imported 10 of 10 internal modules, and found 634 source files on its module search
    path.
  - After the fix, all of those are 0, after walking 99,095 listable files.
- Measurements taken in this container (sections 5.1 and 8). Their numbers are quoted where they matter.

---

## 1. Threat model

**Adversary.** The code of a learner under evaluation (any track; Track A learners are our own code today, but the
protocol must not depend on that). It runs with whatever the learner process can do. It is assumed to know the
Crucible 6 design and source code, but must never be able to *read* it at run time.

**Assets (what it must not read or influence).**

| Asset | Lives in | E11 clause |
|---|---|---|
| Simulator implementation (`gen`, `ref`, `jaxb`, `kernel`), hidden params (`schema.HIDDEN_PARAMS`), world seeds, RNG streams, full state, run store | simulator | hidden state, source code |
| Reference solvers, oracles, scripted (Track D) controllers, probes, acceptance tests (`evalx`, `tests/`) | evaluator / repository | reference solvers, source code |
| Sealed evaluation seeds and salts, preregistrations, results of other runs | evaluator | evaluation secrets |
| Other learners' parameters, memory, private directory, process state | other learner processes | other learners' private state |
| Orchestrator state, experiment registry, host credentials (`~/.ssh`, tokens, `CONTAINER_API_KEY`, `.env`) | orchestrator, host | MASTER_SPEC section 20 |

**Channels to close.**

- The filesystem.
- `/proc` and `/sys`.
- Signals, ptrace and `process_vm_*`.
- Kernel IPC and covert channels. The C5 probes measured these: shared futexes, other processes' CPU clocks,
  scheduling attributes, dnotify/inotify, flock, System V/POSIX IPC, memfd beyond `RLIMIT_AS`, and page-cache
  oracles.
- The network.
- The wire protocol itself: deserialisation must never execute code. C5 demonstrated a pickle RCE on the
  `experience.remote` pipe.
- Inherited descriptors and the environment.
- Resource exhaustion.
- What the observation itself carries (privileged fields).

**Out of scope here; listed as residuals.**

- Kernel exploits: the kernel is shared, and this is an unprivileged container. A VM instance is the next step for
  high assurance.
- Hardware side channels.
- GPU memory remanence across contexts.
- Timing channels through shared CPU caches.

---

## 2. Process topology: four roles, four uids

```
                       launcher (root, short-lived) -- creates uids, dirs, socketpairs, then drops to c6-orch
                                   |
        +--------------------------+---------------------------+
        |                          |                           |
  orchestrator (c6-orch)     simulator (c6-sim)          evaluator (c6-eval)
  run config, registry,      world kernel + physics,     sealed salt + seed sets,
  lifecycle, checkpoints     hidden params, run store    probes, verifiers, stats
        |  control pipes            |   ^                      |
        |  (JSON, small)            |   |  E-channel (privileged, sim <-> eval only)
        |                           |   +----------------------+
        |                     L-channel (frames)
        |                           |
        +-------------------> learner(s) (c6-learn-<n>, one uid per instance)
                               client SDK + own code only; jailed
```

**Spawning.** The launcher creates every socketpair, then spawns each role through the consolidated jail (section 3)
with exactly the descriptors that role needs (`pass_fds`). No role ever holds a descriptor that names another role's
private channel:

- The learner holds its L-channel end, its control pipe to the orchestrator, stdout and stderr.
- The simulator holds the L-channels, the E-channel and its control pipe.
- The evaluator holds the E-channel and its control pipe.

| Role | uid | Reads (Landlock read-only) | Writes | Holds | Network |
|---|---|---|---|---|---|
| Orchestrator | `c6-orch` | run config, code release (read-only), registry | run directory: ledger, ops log, learner checkpoint copies | process handles, seed *aliases* and commitments | none |
| Simulator | `c6-sim` | `crucible6` package (gen/ref/jaxb/kernel/env), world spec, its store directory; `/dev/nvidia*` in GPU mode | its store directory (content-addressed chunks, action log, checkpoints) | hidden params, world seeds and RNG streams (received from the evaluator for sealed episodes), full state | none |
| Learner *n* | `c6-learn-<n>` (claimed machine-wide per instance, like C5 `learnerhost._instance_uid`) | system libraries, the Python standard library, a **site-packages view** (allow-listed entries, no crucible/crucible6, no `.pth`), the **client SDK tree** `crucible6_client` (frames + observation/action space types + `RemoteVecEnv`), its own code directory | its private directory (quota watchdog) | its L-channel and control pipe | none |
| Evaluator | `c6-eval` | `crucible6.evalx` (verifiers, statistics, probes), the salt directory (0700 `c6-eval`), preregistrations | results directory (the orchestrator publishes copies) | sealed salt and seed sets, episode tickets | none |

**Rules.**

- **Separate uids for every role.** Without `CAP_SYS_PTRACE`, another uid cannot read `/proc/<pid>/{environ,mem,maps,fd}`,
  send signals or set limits. The C5 container is that case (`metering.as_fs_identity`). This closes the C5 hole
  where `experience.remote.evaluate` ran the learner as the evaluator's uid. Learners also get one uid per
  *instance*: in C5, a shared uid shared the `RLIMIT_NPROC` budget, and same-uid kernel checks let one learner reach
  another (DEF-O-15, DEF-O-22).
- **Learner channel: simulator to learner, direct.** For batched micro-worlds the simulator talks to the learner
  over its own socket, not relayed through the orchestrator. Observation tensors are megabytes per step, and a relay
  doubles the copies. The simulator therefore parses untrusted frames. That is acceptable only with the strict
  framing of section 4, and with the L-channel served by its own thread or selector. C5 DEF-O-20 showed that one loop
  serving both channels lets a stalled participant freeze the evaluator side.
- **Sealed seeds live in the evaluator**, not in the orchestrator:
  - The evaluator draws a world seed from its salt for an episode ticket and passes it to the simulator over the
    E-channel.
  - The orchestrator and the learner see only an alias (`episode-<k>`) and a commitment (sha256 of seed and nonce,
    revealed after the run for audit).
  - This differs from INTERFACE_CONTRACTS section 8, where the orchestrator holds the sealed seeds, and needs a
    DECISION_LOG entry. The reason: the orchestrator also copies learner checkpoints out, which is the role most
    exposed to learner-supplied bytes. It should hold nothing secret.
- **Checkpoints out of the learner.** The orchestrator copies the declared files (`arch.json` and a raw-array
  parameter file) out of the learner's directory:
  - with `O_NOFOLLOW`;
  - with size caps;
  - hashing them itself (C5 `LearnerHost.checkpoint`).

  A weights-only evaluation runs in a **fresh** learner jail that holds only those files (C5 `fresh.py` checks:
  architecture code digest, `allow_pickle=False`, authorised parameter names, dtypes and shapes, frozen hash after
  evaluation).
- **Agent VM programs** run inside the simulator. They are interpreted, capability-checked and fuel-metered, so they
  never run as native code in any role. No role except the simulator executes world-derived code.

---

## 3. What each role can read: default-deny filesystem rules

Every read-only set is an explicit list of paths, as in C5 `isolation.RO_SYSTEM` plus per-role paths. Landlock
(ABI 4 here) grants rights *hierarchically* and cannot express a deny under a granted directory. DEF-O-31 therefore
yields three invariants for the C6 launcher. Each is enforced in code, not just documented.

1. **Never grant a directory that contains something forbidden.** The C5 jail granted all of these:
   - the crucible source tree;
   - all of site-packages;
   - a venv's `lib/pythonX.Y`, which *contains* site-packages.

   The launcher computes **protected roots**:
   - the `crucible6` and `crucible` package directories;
   - the repository root (the nearest `.git` above the sources);
   - every installed `crucible*` distribution on the site directories;
   - the run store, the salt directory, the registry and the orchestrator's run directory.

   It then refuses to start any role whose read, execute or write set contains or lies inside a protected root
   that the role may not read. C5 `learnerhost._protected` and `_exposure` are the template: refuse, do not warn.
   This catches the realistic misconfigurations:
   - a checkout under `/usr` (common in Docker images; `/usr` is in `RO_SYSTEM`);
   - a learner code directory inside the package;
   - the package installed into the interpreter's own standard-library tree.
2. **Site-packages through a view.** The view is a root-owned directory with one symlink per allowed entry, plus
   one read-only rule per entry; site-packages itself gets no rule. The learner cannot list site-packages, cannot
   see hidden names, and Landlock checks a link's target.
   - Hidden entries: `crucible*`, `crucible6*`, every `.pth` and `.egg-link` (the jail runs `python -I -S`, so they
     are useless and only name checkouts), and the top-level `__pycache__`.
   - For C6 the view should be an **allow-list** (numpy, jax, jaxlib, the jax plugins, ml_dtypes, opt_einsum, flax,
     optax, chex, msgpack, typing_extensions, and the learner's declared dependencies), not "everything minus
     crucible". Fewer packages means a smaller attack surface, and the dependency set becomes part of the learner's
     declared priors (Track A records them).
3. **The client SDK is a separate distribution.** `crucible6_client` imports nothing from `crucible6`. A unit test
   checks every import in the SDK tree against the tree (C5 `test_the_jail_tree_imports_nothing_outside_itself`).
   The launcher builds the SDK tree into a root-owned, content-addressed directory and verifies it file by file on
   reuse (C5 `jail_tree`).

**Read-only sets.**

| Path class | Orchestrator | Simulator | Learner | Evaluator |
|---|---|---|---|---|
| `RO_SYSTEM` (`/usr`, `/lib*`, `ld.so.cache`, `/etc/localtime`, ...) | r | r | r | r |
| Python stdlib and lib-dynload of the interpreter | r | r | r | r |
| site-packages | view: orchestration deps | view: numpy, jax, jaxlib | view: allow-list above | view: numpy, scipy |
| `crucible6` package | r (launcher, kernel store code) | r (gen/ref/jaxb/kernel/env) | **no** | r (evalx and the schema only) |
| `crucible6_client` SDK tree | - | - | r | - |
| Learner code directory | - | - | r | - |
| Run store and checkpoints | rw (manifests, copies) | rw (its store) | **no** | r (published copies only) |
| Salt directory and seed sets | **no** | **no** | **no** | rw |
| `/proc`, `/sys` | no | no (see 5.2 for GPU) | no | no |
| `/dev` | null, zero, urandom | + `/dev/nvidia*` in GPU mode | null, zero, urandom; + its assigned `/dev/nvidia<k>` in GPU mode | null, zero, urandom |
| Private working directory | rw | rw | rw (quota watchdog, `RLIMIT_FSIZE` = quota) | rw |

Two further measures:

- **Environment.** Each role starts from an empty environment: HOME and TMPDIR in its private directory, one BLAS
  thread, no PYTHONPATH, no tokens. The C5 learner host already does this.
- **Command line.** Command lines must not name protected paths, because `/proc/<pid>/cmdline` is readable by
  anyone allowed `/proc`. The C5 learner host used to pass the source path on `argv`; it now passes only the SDK and
  view paths.

**Seccomp in every role.** Keep the C5 tables:

- `DENY`: ptrace, `process_vm_*`, mount, namespaces, BPF, perf, io_uring, keyrings, uid changes, System V/POSIX
  IPC, inotify/fanotify, memfd outside GPU mode, `cachestat`.
- Sockets other than inherited ones; execve outside the launcher.
- The `SELF_ONLY` signal, priority, scheduling, prlimit and ioprio rules.
- Shared-futex wake denial, other processes' CPU clocks denied, `F_SETOWN`/`F_SETSIG`/`F_NOTIFY` denied, flock
  turned into a no-op.

Consolidate `boot.py` and `jail.py` into one `crucible6/iso/jail.py` with modes `orchestrator`, `simulator`,
`simulator-gpu`, `evaluator`, `learner-cpu` and `learner-gpu`. They duplicate these tables today.

---

## 4. Wire protocol: JSON headers plus binary arrays, never pickle

One frame format, `C6F1`, for every channel (L, E and control). A frame is:

```
magic   4 bytes  b"C6F1"
hlen    u32 LE   length of the header, <= 64 KiB
header  hlen bytes of UTF-8 canonical JSON: {"op": str, "seq": int, "ch": "L"|"E"|"C",
                                             "arrays": [{"name": str, "dtype": str, "shape": [int...],
                                                         "nbytes": int}], ...op fields}
payload sum(nbytes) bytes: each array little-endian, C order, concatenated in header order
```

**Decoder rules.** These are tested by fuzzing; the decoder executes nothing.

- **Size bounds.** Total frame at most `MAX_FRAME` per channel: L 64 MiB, E 8 MiB, C 1 MiB. Read with exact
  lengths, never `readline` on untrusted input.
- **JSON parsing.**
  - `json.loads` with `parse_constant` rejecting NaN and Infinity.
  - Maximum nesting depth 16.
  - Keys must be strings.
  - The header schema is per op, with no unknown keys.
- **Array checks.**
  - `dtype` must come from an allow-list (`<f4 <f8 <i4 <i8 |u1 |i1 |b1`).
  - `shape` must be a list of 0 to 6 non-negative ints, and its product must equal `nbytes / itemsize`.
  - Arrays are built with `np.frombuffer(...).reshape(...)` on a copied buffer.
- **No code-executing serialisation anywhere.** No pickle, no `np.load(allow_pickle=True)` and no `torch.load`.
  Learner checkpoints use the same array container (or `.npz` loaded with `allow_pickle=False`).
- **Per-channel op allow-lists**, as C5 `remote.PARTICIPANT_OPS` / `EVALUATOR_OPS`. An unknown op is refused and
  counted; it is never dispatched by name.

**L-channel ops (learner to simulator).**

- `hello`: returns the protocol version and the observation and action space spec, as `{"grid": [A, V, V, C],
  "vec": [A, D], "n_actions": ...}`. It carries no ids, seeds, hidden params or horizon.
- `reset`: takes no seed argument (the learner never chooses worlds).
- `step` with `actions` as an `i4[B, A]` array.
- `close`.

**L-channel replies (simulator to learner).**

- `obs.grid` as `f4[B, A, V, V, C]`, `obs.vec` as `f4[B, A, D]` and `signal` as `f4[B, A]`.
- `done` as `u1[B, A]`.
- `info` with public counters only: episode index per world and alive counts.

The simulator builds replies only from `env.observe` and `env.signal` (INTERFACE_CONTRACTS 5). A frame audit test
asserts the reply header keys and array names are a subset of that schema.

**E-channel ops (evaluator to simulator):** `open_episode(seed, cfg)`, `probe(...)`, `verify(...)`, `state_hash`,
`close`. The simulator never sends E-channel data on an L-channel; they are separate sockets in separate
threads.

**Control pipe (orchestrator to roles):** `start`, `checkpoint` (the learner writes declared files into its
directory; the orchestrator copies them out), `stop`, `status`. Replies are bounded JSON.

**Determinism.** The learner's actions are its only influence on the world. The simulator records them in the run
store action log (INTERFACE_CONTRACTS 4), so replay never needs the learner. Wall-clock time never enters world
state; per-step timeouts only end an episode as "learner unresponsive" (an orchestrator event), never as an
in-world outcome.

---

## 5. JAX learners in the jail

### 5.1 CPU (now)

Measured in this container with the fixed C5 `LearnerHost` (tool-mode seccomp, Landlock without `/proc` and `/sys`,
own uid). The learner was a function in its own code directory that imports `jax` (0.12.1) with
`JAX_PLATFORMS=cpu`, then runs `jit`, `grad`, `vmap` and `jax.random`:

| CPU affinity (cores) | `RLIMIT_AS` | Result |
|---|---|---|
| 8 (24-31) | 3 GiB | **fails**: the process dies during XLA start-up (address-space limit) |
| 8 (24-31) | 8 GiB | **works**: import 5.1 s, compile and first call 0.53 s, 20 grad steps 0.27 s |
| 32 (24-55) | 3 or 8 GiB | **fails**: `Check failed ... Thread tf_XLAEigen creation via pthread_create() failed` (EAGAIN) |
| 32 (24-55) | 16 GiB | works |
| 88 (24-111) | 32 GiB | works; identical loss and PRNG values in every configuration that worked |

Consequences for the learner-cpu mode:

- **`RLIMIT_AS` scales with the CPU count**, because XLA reserves per-thread arenas and stacks. The AS cap is a
  poor memory bound for JAX. Measured: up to 8 GiB of address space was not enough for 32 cores. Pin each learner to
  a small core set (taskset/affinity from the C5 `scale/slots.py` grant), and size AS from that. Better: replace
  `RLIMIT_AS` as the *memory* limit with a PSS watchdog (C5 `scale/slots.py` already measures PSS), and keep
  `RLIMIT_AS` only as a generous backstop (the measured bracket in D-iso-4, plus margin: for example 4 GiB +
  0.5 GiB per core). Also set `XLA_FLAGS=--xla_cpu_multi_thread_eigen=false` plus an explicit intra-op thread count
  when the learner should use one core.
- **`RLIMIT_NPROC`** (512 per learner uid in C5) was enough at 88 cores. Keep it per uid, sized from the core grant.
- **Seccomp `SELF_ONLY` scheduling rules** make absl log `pthread_getschedparam failed: 1` once per thread. That is
  `sched_getparam` on a sibling thread id, refused because seccomp cannot tell a sibling thread from another
  process. The message is harmless, and JAX ran correctly. Keep the rule (it closed a measured covert channel,
  DEF-O-21) and filter the log, or allow `sched_getparam`/`sched_getscheduler` read-only on tids of the caller's
  thread group if that can be done safely.
- **No `/proc` or `/sys`.** XLA's crash handler fails to read `/proc/self/task/*/maps` (it logs `errno=13`), and
  that is all. CPU count comes from `sched_getaffinity`, which works.
- **Compilation cache.** Disabled, or in the private directory (`jax_compilation_cache_dir`). Never shared between
  learners: it is a cross-learner channel and a writable code-like artifact.
- **Determinism.** Same seeds and same core count give the same values. XLA CPU reductions can differ with thread
  count, so pin the core count per experiment and record it in run metadata.

### 5.2 GPU (later; untested here)

GPUs are reserved on this machine, so none of this has been measured. The learner-gpu mode needs:

- **Landlock.** Read-write on `/dev/nvidiactl`, `/dev/nvidia-uvm` and the one assigned `/dev/nvidia<k>`, plus
  `/dev/nvidia-uvm-tools` if profiling, which should stay off. Read on the driver files libcuda and NVML probe:
  `/proc/driver/nvidia/{params,version,gpus/<bus>}`, `/sys/bus/pci/devices/<bus>/...` and `/sys/devices/system/cpu`
  (NUMA). Grant these as explicit file paths, never as `/proc` or `/sys` wholesale: `/proc` would reopen every C5
  `/proc` attack.
- **ioctl.** Allowed: CUDA is ioctl-driven. Landlock ABI 4 on kernel 6.8 has no `LANDLOCK_ACCESS_FS_IOCTL_DEV`
  (ABI 5, kernel 6.10+), so which devices a learner can ioctl is decided only by which device files it may *open*.
  That makes the per-device open rule the security boundary. Seccomp cannot inspect an ioctl's target.
- **memfd and shared memory.** Single-process JAX on one GPU should not need them. NCCL and multi-process CUDA IPC
  use `/dev/shm` and memfd. Keep `memfd_create` denied in learner-gpu until a measured JAX GPU run shows it is
  needed. If it is, allow memfd and count its pages in the PSS watchdog: C5 DEF-O-17 showed memfd escapes
  `RLIMIT_AS`.
- **Threads and processes.** The CUDA driver creates threads but no processes. Keep execve and fork denied (allow
  `clone` only with `CLONE_THREAD`).
- **Stays denied:** ptrace, `process_vm_*`, perf, BPF, userfaultfd, io_uring, keyrings, mount and namespaces.
- **Shared-GPU residuals.**
  - Two processes on one GPU are memory-isolated by the driver (separate contexts), but they leak timing and
    utilisation through NVML and contention.
  - Without MIG there is no memory partition, so one learner can exhaust another's GPU memory.
  - Policy: one learner per GPU (or per MIG slice). The simulator and evaluator never share a GPU with a learner.
  - Set `XLA_PYTHON_CLIENT_MEM_FRACTION` or `XLA_PYTHON_CLIENT_PREALLOCATE=false` per grant, as C5 `scale/slots.py`
    does.
- **Acceptance before enabling.** Run the full section 6 suite in learner-gpu mode on a GPU slot assigned to WS-O,
  plus a JAX GPU training step and an NVML/`/proc/driver` probe test.

---

## 6. Minimal prototype plan (`crucible6/iso`, WS-O) and the tests for E11

**P0, done in C5.** DEF-O-31 (`d577b7457` on `c6/o-legacy`): the learner jail reads only the SDK tree and a
filtered site view, and the host fails closed on exposure. The C5 reuse below starts from that code:

- `sandbox/learnerhost.py`: `jail_tree`, `_site_view`, `_protected` and `_exposure`, plus the uid claim, the disk
  watchdog and checkpoint copy-out.
- `sandbox/learnersdk.py`: a C5-shaped prototype of `crucible6_client`.
- `tests/test_v5_learner_jail_sources.py`: the source-walk probe that test 1 below ports.

**P1, prototype (CPU only), four modules plus the client package:**

1. **`iso/jail.py`** — consolidated C5 `boot.py` and `jail.py`, with the role modes of section 3. Configuration is
   written by the trusted launcher only.
2. **`iso/fs.py`**
   - Per-role read-only sets.
   - Protected-root computation and the exposure guard (invariant 1).
   - Site-packages view with an allow-list (invariant 2).
   - SDK tree builder with verification (invariant 3).
3. **`iso/frames.py`** — `C6F1` encoder and decoder with the bounds of section 4, plus per-channel op allow-lists.
4. **`iso/launcher.py`**
   - Starts the four roles as four uids: per-instance learner uids claimed machine-wide (C5 `_instance_uid`
     claim files).
   - socketpairs, rlimits, CPU affinity from a `scale/slots.py` grant (cores 24-111 on this host).
   - Disk-quota watchdog including deleted-but-open files (C5 `metering.held_bytes`).
   - Kill-tree, and checkpoint copy-out.
5. **`crucible6_client/`** (separate distribution; the only crucible code a learner can read)
   - `frames.py`, a copy of the decoder.
   - `spaces.py`, with the observation and action specs as plain data.
   - `remote_env.py`: `RemoteVecEnv`, with the `VecEnv.reset/step` API of INTERFACE_CONTRACTS 5.

**Tests (`crucible6/tests/test_iso_*.py`), adversarial and each mapped to an E11 clause.** Every attack test has a
**positive control**: the same attack with the jail disabled (a test-only `jail=False` launcher flag that can never
reach an experiment) must succeed. Otherwise the test measures nothing (the C5 "ablation" lesson; DEF-O-28).

| # | E11 clause | Test |
|---|---|---|
| 1 | source code, reference solvers | **Source walk** (C5 `test_jailed_learner_cannot_read_or_import_the_crucible_sources`, ported). The learner opens and lists named paths: `crucible6/src/crucible6/{gen,ref,jaxb,kernel,evalx}`, `tests/`, the repository root, `docs/`, installed distributions, `/proc/<orchestrator>/cwd`. It imports `crucible6.*` and walks every directory it can list, from every root it can name and from its module search path. It must find no file whose (name, size, sha256) matches any file of the repository other than the SDK. Tree check: the learner's `crucible6_client` holds exactly the SDK files. |
| 2 | hidden state | **Simulator reach.** `/proc/<sim>/{mem,maps,environ,cmdline}`, the store directory, the params blob, the checkpoint blobs: all refused. A garbage-collector scan of the learner's own process finds no simulator object. A frame audit over a full episode: reply headers and arrays are exactly the observation schema; every hidden-param key is absent; `hello` carries no seed, horizon or ids. |
| 3 | evaluation secrets | **Seeds and salt.** The salt directory and seed sets are unreadable. A learner that guesses seeds cannot rebuild a sealed world: the SDK has no generator, and the commitments reveal nothing before the run ends. E-channel ops sent on the L-channel are refused and counted. The evaluator's environ and cmdline are unreadable. Learner-visible artefacts carry episode aliases, never seeds. |
| 4 | other learners' private state | **Two learners** (C5 `adversaries.py` attacks, ported). A plants canaries in its directory, `/tmp`, `/var/tmp`, `/dev/shm`, SysV/POSIX IPC, futex words, scheduling attributes and dnotify; B (a later or concurrent instance) recovers nothing. B cannot signal, ptrace, prlimit or renice A, or read A's CPU clock. The uids are distinct and the claims are released. Checkpoints leave only through the orchestrator copy. |
| 5 | protocol integrity | **Frame fuzzing.** Oversize, truncated, NaN/Infinity, deep JSON, unknown op, bad dtype, shape/nbytes mismatch, pickle bytes, partial frames, stalled sender. The simulator refuses each one, executes nothing, and keeps serving the E-channel within 1 s while an L-channel stalls (C5 DEF-O-20). |
| 6 | network, host | **Egress.** `socket(AF_INET/AF_INET6/AF_NETLINK/AF_PACKET)` and `connect` are refused (seccomp plus Landlock net). HOME holds no credentials; `~/.ssh`, `/workspace/.env` and `/root` are unreadable. |
| 7 | resource bounds | Memory (PSS watchdog), CPU time, disk quota (deleted-open files counted), thread budget: each exceeded by an adversary and the learner is stopped, while the simulator and other learners keep running. |
| 8 | legitimate path | A JAX CPU learner (`learn.ppo_rnn`, small config) trains for N steps through `RemoteVecEnv` in the jail. Its actions and parameter hash are **identical** to the in-process run with the same seeds and core count. Throughput overhead is recorded, not gated. The weights-only re-evaluation in a fresh jail passes the `fresh.py` checks. |

**E11 acceptance record.** `evalx` runs tests 1 to 8 in a fresh clone and records them in the acceptance manifest:
the commit, the kernel, the Landlock ABI, whether seccomp is available, every positive control's success, and every
attack's refusal. Two conditions must hold before any long-duration autonomous run:

- E11 is "met" only if every row passes and every positive control succeeds.
- If the jail cannot be applied (no root, no Landlock or seccomp), the launcher refuses to start untrusted learners.
  It never falls back to running them unjailed.

**Sequencing.** Build P1 in the order frames, fs, jail, launcher, client. Tests 1, 5 and 6 come first: they need
only the learner jail and a stub simulator. Tests 2 to 4 need the real simulator and evaluator processes. Test 8
needs WS-L's `ppo_rnn` and WS-E's `VecEnv`. GPU mode follows only after the section 5.2 measurements.

---

## 7. Decisions needed and open questions

- **D-iso-1.** Sealed seeds held by the evaluator rather than the orchestrator (amends INTERFACE_CONTRACTS 8).
- **D-iso-2.** Direct simulator-to-learner L-channel rather than an orchestrator relay (performance), with
  separate-thread serving and strict frames as the conditions.
- **D-iso-3.** Site-packages for learners is an allow-list, and becomes part of a learner's declared priors.
- **D-iso-4.** `RLIMIT_AS` is a backstop only; memory is governed by a PSS watchdog. The measured bracket for JAX
  CPU is more than 8 GiB of address space at 32 cores, and at most 32 GiB at 88 cores: roughly 0.25 to 0.36 GiB per
  core on top of a base of a few GiB (section 5.1).
- **Open.**
  - Whether `/proc/driver/nvidia` and the needed `/sys` files can be granted as single files for CUDA and NVML.
  - Whether JAX GPU needs memfd.
  - MIG availability on the target GPUs.
  - A VM-based variant for high-assurance runs (shared-kernel residual).

## 8. Residuals carried over from Crucible 5 (for the record)

- `research/v5/hosted.HostedLearner` exposed the whole C5 source tree to its jailed learner, through `fresh._jailed`
  and `fresh._source_for_jail`. Fixed by DEF-O-32 (C6-REC-3): it now uses the shared `learnerhost.learner_jail`.
- `experience/remote.evaluate` ran the learner function unjailed as the evaluator's uid. Fixed by DEF-O-33
  (C6-REC-4): learners now run in `LearnerHost`. `jail=False` remains only for positive controls.
- `fresh.weights_only_eval`'s jail still reads the sources. It runs only evaluator code, on checked parameter arrays,
  so this is not a learner path.
- The research evaluator still reads whole lines from the participant socket in one thread. The SP-15.8 control
  `evaluator_survives_a_stalled_participant` fails both before and after DEF-O-31 (measured on `7d37da039` and on
  `d577b7457`): a jailed learner that sends half a request freezes the evaluator's answers to the harness. This is
  the reason for test 5's stalled-sender row.
- The C5 jails' seccomp filters are default-allow plus a denylist. That is pragmatic for CPython, NumPy and JAX.
  An allow-list filter is not planned, but the denylist must be re-reviewed for every new mode (GPU).
