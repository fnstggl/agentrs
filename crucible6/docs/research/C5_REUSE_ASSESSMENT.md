# Crucible 5 → Crucible 6.0: reuse assessment

Status: read-only architecture review, 2026-12-06. No repository was modified.

- **Code read:** the trial merge of all Crucible 5 work at
  `/tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/combined/crucible/src/crucible`.
  Every `file:line` below refers to this tree. Four files contain merge markers (`economy/work.py`,
  `sandbox/runner.py`, `sandbox/metering.py`, `services/contracts.py`); I ignored the markers.
- **Measurements:** taken in the clean worktree `.../scratchpad/wt-civ/crucible` (branch `c5c/w3b-civ`). Its
  `core/kernel.py` and `core/state.py` differ from the merge only by the `derives` / `_detached` / `declare_meta`
  additions, which are not on the measured paths. Settings: `taskset -c 24-111`, `OMP_NUM_THREADS=4`,
  `CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1`, Python 3.12.16.
- **Scripts:** `.../scratchpad/c6bench/bench_kernel.py`, `bench_meter.py` and `prof_kernel.py`.
- **Environment note:** `/venv/main` currently has no `jax`, `scipy`, `gymnasium` or `pettingzoo`. So
  `experience/gym.py` cannot be imported there, and `domains/science.py:_chi2_sf` (scipy) would fail at the
  first replication report.

---

## 0. Executive summary

Crucible 5 is an **event-sourced, single-threaded command processor for a digital economy**. Each command
(actor, tool, args) is one Python transaction. Handlers emit JSON events, and appliers mutate a
dict-of-dicts state. Its kernel gets several things right that C6 needs:
- atomic transactions with savepoints;
- an explicit external-outcome record that makes replay exact;
- a hash chain over canonical event bytes;
- a regeneration check that re-executes the handlers;
- snapshot, replay and fork.

Three things make it unfit as the C6 physics kernel:
- **About 13 µs and one canonical-JSON hash per event, measured.**
- **Randomness keyed by position in the event log.**
- **No simultaneous-action semantics.**

Its resource accounting cannot be made deterministic: it bills measured host CPU time, and the memo is only an
anchor local to one machine.

The isolation code is high quality and has been hardened against covert channels between worlds, and it is
reusable:
- `sandbox/boot.py` (Landlock, seccomp);
- `sandbox/jail.py`;
- the uid-claiming learner host.

But its process layout is wrong: the learner reads the crucible sources, and `experience.remote.evaluate`
runs the learner unjailed as the same uid.

The science, statistics and evaluator layers are the most portable:
- `lawlang.py` and `research/stats.py` can be reused almost as-is;
- `hstats.py` and `sealed.py` need small changes;
- `science.py` needs to be decoupled from bank, identity and docs.

**Overall recommendation.** Write a new tick-based C6 kernel with a *control-plane log* (low rate:
intents, conflict resolutions, external outcomes, artifacts, checkpoints) and a *physics backend* interface
(a pure step function, with a NumPy reference and a JAX batched implementation). Port the specific C5 pieces
named below rather than the C5 kernel itself.

### Verdict table

| Component | Verdict | One-line reason |
|---|---|---|
| `core/kernel.py` | MINE FOR IDEAS (port pieces) | Keep: the event-sourcing discipline, external-outcome record, `regenerate`, hash chain, fork/replay API. Unfit: ~13 µs/event, RNG keyed by log position, sequential-only actions, pickle snapshots, coupled to the governor, evaluator-only rules and discovery. |
| `core/state.py` | ADAPT | The journal, savepoints and row-level array journaling are good. Replace pickle `dumps`, make the digest incremental (Merkle per chunk), and make state copy-on-write in chunks. |
| `core/canonical.py`, `core/schema.py` | ADAPT / REUSE | Canonical JSON with blake2b is fine for low-rate records. It is too slow per physics event, and ndarrays are hashed only by digest. |
| `storage/*` (SQLite/PG event store) | ADAPT | Batched `append_events` already exists. But the API autoflushes per command, and it needs segment records and CAS chunk blobs. |
| `substrate/columns.py` (`cols.batch`) | ADAPT | One event per cohort update whose array blob REF sits inside the hash chain: the right "batched record" primitive. Generalise it to chunked lattice arrays. |
| `substrate/artifacts.py` | ADAPT (core CAS only) | sha256 REFs, verify-on-read and the lineage-scoped pool are good. Permissions, quotas, bank fees and orgs are economy-specific. |
| `substrate/bus.py` | ADAPT | Typed event registry with schemas and owners. Add schema versions and upcasters. Same-transaction subscribers are optional. |
| `substrate/history.py` | ADAPT | `state_at(t)`, `events_of(entity)` and `mainline_digest` are exactly the provenance and counterfactual queries C6 needs. |
| `substrate/retention.py`, `integrity.py`, `inference_batch.py` | MINE FOR IDEAS | Compaction with snapshot roots; write-ownership tracing as a test tool; "record the merged batched call once". |
| `substrate/ids.py`, `facts.py`, `primitives.py`, `modes.py` | DO NOT REUSE | Registries of people, bank, orgs and "17 domains". |
| `sandbox/metering.py` (billing) | DO NOT REUSE for in-world costs | Host CPU-ns ÷ 350 with a first-measurement memo: not reproducible across machines, the anchor depends on which run happened first, and later runs get up to 3×+1 ms of headroom. Keep `cpu_ns` / `held_bytes` / `dir_usage` as host watchdog telemetry only. |
| `sandbox/boot.py` (Landlock, seccomp), `sandbox/jail.py`, `isolation.py` | REUSE (consolidate) | Hardened against covert channels (CPU clocks, futexes, flock, dnotify, IPC, sched attributes). Landlock ABI 4 and seccomp available here (measured). |
| `sandbox/runner.py`, `bridge.py` | ADAPT / MINE | Worker lifecycle, quotas and kill-tree are reusable for *native* tools. `reserve/fill` with RPC transcripts and size bounds is the external-outcome pattern. Wall-clock job timeouts must not decide world outcomes. |
| `sandbox/learnerhost.py` | ADAPT | Own uid, Landlock jail, disk watchdog, hashed checkpoint copy-out. Defect: the whole crucible source tree is read-only-visible (`:326-330`). No GPU. |
| `experience/` interface, observation, modes | ADAPT | Observation-only by default, cursor-lossless `observe_since`, semi-MDP `cost_s`. Add egocentric tensor observations and a batched/vector API. The tool/JSON action space is economy-shaped. |
| `experience/remote.py` | ADAPT | JSON frames (never pickle), op allow-lists, sealed seed, three processes. Defect: the learner process is same-uid and unjailed. |
| `experience/gym.py`, `store.py`, `reference.py` | ADAPT / REUSE / MINE | Wrappers are fine (the deps are missing here). The hash-chained shard store is reusable. The reference learner is tied to JSON-schema tool actions. |
| `domains/lawlang.py` | REUSE (minor additions) | Safe AST expression language, NumPy-vectorised, bounded (300 nodes / 2000 chars). Add a deterministic cost (= nodes × points) and fixed numerics for cross-backend equality. |
| `domains/science.py` | ADAPT (extract) | Hidden law, apparatus calibration, honest or optimistic datasheets, a generalised χ² replication with calibration covariance, blind challenges. Depends on identity, bank, artifacts and docs, and on scipy. |
| `research/stats.py` | REUSE AS-IS | Pure NumPy and seeded: paired bootstrap, sign-flip permutation (exact for n ≤ 16), Wilson, Holm, IQM, AUC. One policy fix: it silently drops non-finite runs. |
| `research/v5/hstats.py` | REUSE AS-IS | Crossed seed × world design: Welch-Satterthwaite t, pigeonhole bootstrap, null calibration, underpowered verdicts. |
| `research/sealed.py`, `research/v5/evaluator.py`, `fresh.py`, `hosted.py` | ADAPT | Sealed salt with budgets and contamination; evaluator process with JSON channel, tickets and preregistration; weights-only fresh-process checks. Move them to separate uids. |
| `research/v5/levels.py`, `curriculum.py`, `adversarial.py` | MINE FOR IDEAS | Six generalisation levels, the weakness profiler and forgetting/generalisation statistics, the catalogue of adversarial controls. All are bound to the C5 rapid registry and generator. |
| `acceptance/v5/*` | MINE FOR IDEAS | Ablation ("a measurement that survives ablation measures nothing"), re-execution in a fresh clone, imported-module hash binding, hash-chained change ledger. Too git- and process-heavy to port wholesale. |
| `scale/slots.py` | REUSE AS-IS (external ops tool) | Host scheduler and enforcer (CPU pinning, PSS, GPU memory and time, disk, FIFO with backfill). The kernel must not import `scale/governor` (`kernel.py:488-490`). |
| `scale/pool.py`, `scale/approx.py` | ADAPT / MINE | Process-parallel worlds with resume from snapshot; the validation protocol for estimated low-resolution models ("estimates are never written into a world"). |

---

## 1. Measurements

All runs used a trivial module: one endpoint that emits *k* events, one applier that writes one record, and one
periodic process. Discovery was disabled. Source: `bench_kernel.py`.

| What | Result |
|---|---|
| Command with 1 domain event (+1 `cmd` event) | **14,700 commands/s = 68 µs/command**, 29,400 events/s |
| One command emitting 1,000 events | **78,000 events/s = 12.8 µs/event** |
| Periodic process tick (`advance_time`) | 10,500 ticks/s = 95 µs/tick; **5 events/tick, 4 of them kernel bookkeeping** (`proc`, `sched.del`, `sched.add`, `ctr`), see `kernel.py:994-997` |
| Where per-event time goes (cProfile) | `canonical_bytes` → `_norm` recursion + `json.dumps` at commit ≈ 70–80 % of per-event cost. The chain hash alone is ≈ **10 µs/event** (`kernel.py:774-778`, `canonical.py:17-53`). |
| Replay with hash verification | 67,000 events/s. Digest and hash equal to the live world. |
| `regenerate` (re-execute handlers) on 5,000 events | 0.27 s, hash equal |
| Same spec and seed → same RNG draws and hashes | true |
| Snapshot, 10k records | 35 KB; snapshot 4 ms, restore 4 ms, full digest 38 ms, fork 8 ms |
| Snapshot, 100k records | 348 KB; snapshot 64 ms, restore 51 ms, **digest 404 ms**, fork 111 ms |
| Snapshot, one 10M-row float64 array (zeros, so it compresses to 350 KB) | snapshot 316 ms, restore 254 ms, digest 195 ms, **fork 559 ms** (a fork is a full pickle round trip) |
| SQLite store, flush after every command (the `api/local.py` default `autoflush=True`, `:225`, `:314-317`) | 6,600 commands/s (13,200 events/s) |
| SQLite store, flush every 1,000 commands | 11,900 commands/s, i.e. **per-command flushing ≈ halves throughput** |
| Sandbox metering, same program 4× (`bench_meter.py`, 200k-iteration loop) | measured mode bills 10.54 / 10.56 / 10.59 / 10.56 ms (**differs every run**). In "deterministic" memo mode, the in-process anchor of 10.80 ms (30,755 work units) is then billed for runs that measured 10.45–10.87 ms. A new process or machine with an empty memo picks a different anchor. |

**What this means for C6.** Suppose a 1024×1024 lattice records even one event per cell per step through this
kernel. That costs about 1 M × 12.8 µs ≈ **13 s per step**, against a JAX step measured in milliseconds.
Per-entity events must disappear from the authoritative record (see section 4).

---

## 2. Component findings

### 2.1 `core/kernel.py` (+ `state.py`, `canonical.py`, `storage/`): what it does

- **Execution model** (`:1-15`, `:808-874`). Every `World.execute(actor, action)` is one transaction:
  - a `cmd` event;
  - the handler emits events through `Ctx.emit` → `_emit` (`:676-707`), which applies each event immediately
    (`_apply`, `:744-756`);
  - at commit (`:758-794`), counter allocations become a `ctr` event, every event is hashed into the chain
    (`chain_hash(prev, canonical_bytes(body))`), and listeners run.
- **Failure handling.** Failures roll back through the state journal (`state.py:116-126`, `:226-288`). Nested
  `Ctx.call` gets a savepoint (`:353-370`).
- **Time.** Integer seconds kept in `state.meta["clock"]`. It moves only through `advance_time`
  (`:955-975`), which runs due jobs in (time, priority, sequence) order from a heap rebuilt from the `sched`
  table.
- **Randomness.** `Ctx.rng(*keys)` → `rng_for("cmd", main_seq, n, *keys)` → blake2b(seed, keys) →
  PCG64 (`:307-315`, `:600-602`). The keys are the *position in the main-line event log* plus a draw counter.
  `Ctx.call` bumps the counter by `sub._rng_n + 1000` (`:372`).
- **Outcomes the kernel cannot recompute.** `Ctx.external(kind, fn)` and `reserve/fill` (`:393-414`) record
  them in an `ext` event (`:858-859`). `regenerate` (`:1262-1315`) re-executes the recorded commands *through
  the handlers*, injecting the recorded outcomes, and must reproduce identical hashes. This is a real
  determinism check (measured: equal).
- **Snapshot, restore, fork.**
  - `snapshot_blob` = `zlib(pickle(spec, seq, hash, state.dumps()))` (`:1120-1132`, `state.py:291-294`).
  - `from_blob` unpickles (`:1145-1177`).
  - `fork` = snapshot round trip plus `on_fork` hooks (`:1197-1205`).
  - `load` = latest snapshot plus replay (`:1179-1195`).
  - `replay` verifies the chain (`:1211-1251`).
- **Store.** `SQLiteStore.append_events` is one `BEGIN IMMEDIATE … executemany … COMMIT` per flush, with a
  contiguity check (`storage/sqlite.py:89-109`). `World.flush()` is called by the caller.

### 2.1.1 Kernel: fitness for the C6 targets

| C6 target | C5 status |
|---|---|
| Deterministic logical time | **Yes**, integer clock with ordered process heap. But time is "seconds of a semi-MDP" (each action has a duration `cost_s`), not ticks. |
| Explicitly seeded RNG streams | **Partly.** Seeded and keyed, but by *main-line log position* (`main_seq`). Any change in how many events were emitted earlier (an extra log event, one more rejected command) reshuffles every later draw. A counterfactual fork therefore diverges everywhere, not only where the intervention acts. D-21 fixed this only for subscribers (`:709-742`). |
| Simultaneous multi-agent actions with conflict resolution | **No.** Commands apply strictly in arrival order. The agent drivers fake rounds with a seeded permutation and sequential application (`agents/base.py:105-106`, `:197`), so later agents see earlier agents' effects inside a "round". |
| Atomic transitions | **Yes.** The journal plus savepoints. A subscriber failure undoes the triggering event (`:685-707`). |
| Sparse spatial regions | **No.** Dense per-table arrays (`state.arrays`) and dict tables. No chunks or regions, no activation and deactivation. |
| Persistent object identities | **Yes** for principals and counters (`new_id`, recorded by `ctr` events) and for artifacts (sha256). No generic entity table. |
| Causal provenance | **Weak.** Events carry `cmd` (the transaction) and `via` (the subscriber). There is no parent-event or read-set edge. `experience/kernel.py:196-251` reconstructs "cause" after the fact by tracking `sched.add`. |
| World + learner checkpoint | World only. Learner checkpoints are separate (`fresh.py`, `LearnerHost.checkpoint`). `scale/pool.py:1070-1078` writes a pickled `.agents` file next to the snapshot, so the two are not atomic together. |
| Exact snapshot restore | **Yes**, measured. It depends on modules keeping all runtime state rebuildable by `on_load` (convention, checked by `integrity.trace_writes`). |
| Counterfactual fork | **Yes**, but each fork is a full state copy (559 ms for one 10M-row array). |
| Parallel independent worlds | Process pool (`scale/pool.py`). No batched or vmapped worlds. |
| Multiple resolutions | Not in the kernel (`scale/approx.py` estimates outside the world). |
| Deterministic resource accounting | **No** (section 2.3). The kernel is clean of host time itself (no `time.*` calls in `kernel.py`/`state.py`). Host timing enters through recorded `ext` outcomes and then becomes world state. |
| Canonical serialization | Events: yes (sorted-key JSON, float `repr`, NaN refused). Snapshots: **pickle** (not canonical; RCE on untrusted blobs). ndarrays inside events are hashed by digest only (`canonical.py:26-27`). |
| Versioned schemas | Only `KERNEL_VERSION = "crucible-kernel/1"` and per-endpoint `version`. Event payloads are unversioned, with no upcasting. Replay requires today's appliers. |
| Content-addressed artifacts | Yes (`substrate/artifacts.py`). |
| Batched recording, trace levels | Partly: `cols.batch` records one event per cohort with an array blob REF. But every kernel event still costs Python plus canonical JSON. There are no trace levels: everything is always recorded, and analytics filter "noise" types at read time (`analytics/__init__.py:20`). |

### 2.1.2 Kernel: concrete defects

1. **Per-event cost is dominated by canonical JSON hashing at commit.** About 10 µs of the measured 12.8 µs
   is spent there. That is acceptable for a command stream, impossible for physics.
2. **RNG keyed by log position**, see above. This is the main obstacle to clean counterfactuals.
3. **Bookkeeping events.** Four of the five events per periodic tick are bookkeeping, and the `sched` table
   lives in world state, so every reschedule is a journaled write plus an event.
4. **Snapshots are pickle.** They are non-canonical (not content-addressable) and unsafe to load from an
   untrusted store. `digest()` re-serialises the whole state (404 ms for 100k records), with no incremental
   Merkle digest. Forks copy everything.
5. **Coupling.**
   - `World.__init__` imports and registers with `scale.governor` (`:488-490`, `:1334-1336`).
   - Evaluator-only filtering (`core/evaluator_only.py`) and discovery hints (`core/discovery.py`) are wired
     into `execute`/`call`/`observe`.
   - Rate limits, idempotency keys and `principals` (person/service) assume an economy of authenticated
     actors.
6. **Per-command SQLite transactions** in the API path (autoflush) halve throughput. A 2M-event in-memory log
   window is kept per world (`log_retain`, `:451`).

**Verdict: MINE FOR IDEAS, port pieces.** Port these into a new C6 control-plane kernel:
- the handler/applier separation;
- `external`/`reserve`/`fill` and `regenerate`;
- the hash-chained append-only log;
- the journal and savepoint semantics (`state.py`);
- `replay`/`load`/`fork` as API shapes.

Do not port: per-event dict state, log-position RNG, pickle snapshots, governor/evaluator-only/discovery
coupling.

### 2.2 `substrate/`

- **`columns.py`** (`:1-30`, `batch` at `:203`, `ap_batch` at `:372`). Population-scale state lives in dense
  arrays `"<table>.<column>"`.
  - A cohort decision writes `(idx, values)` to a content-addressed array blob and emits **one** `cols.batch`
    event carrying the REF. The SHA-256 is inside the hash-chained payload, so the chain covers every
    individual decision.
  - Supported modes are set/add/max/min, plus integer range checks.
  - Journaling records only the touched rows (`state.py:201-210`, O(cohort)).
  - Write ownership is checked in the applier against the emitter (`:391-395`).
  - **ADAPT.** This is the template for C6 batched records: generalise the REF payload to (region chunk id,
    tick range, delta or full chunk). Drop the package-sibling ownership heuristic (`_package`, `:74-80`) in
    favour of explicit grants.
- **`artifacts.py`** (`:1-36`, `put_array_blob` at `:515`).
  - Good: `sha256:` REFs; bytes kept out of events and snapshots; verify-on-read for bytes from outside the
    world cache; per-world lineage scoping of system blobs (D-78); a refcounted process pool for store-less
    worlds.
  - Economy-specific: readable-by-owner/org/holder rules, per-owner and group quotas, storage fee through
    `bank`.
  - **ADAPT** the core CAS (put/get/verify/lineage/pool, about 300 lines). Replace permissions with C6
    capabilities.
- **`ids.py`.** `p<i>` population rows that become kernel principals on demand. It is bound to `identity` and
  `bank` (`:39-65`). **DO NOT REUSE.** The idea is worth keeping: dense integer rows as the identity, with
  heavyweight records created lazily.
- **`bus.py`.** A global registry of `event_type(name, schema, owner)` with validation in strict worlds, plus
  same-transaction subscribers. **ADAPT:** add `version` and upcasters per type. Keep subscribers out of the
  physics path.
- **`facts.py` / `primitives.py` / `modes.py`.** Registries of "shared kinds" (identity, organisation, money,
  listing…) and the three C5 execution modes. **DO NOT REUSE.** The "one owner module per fact" rule is worth
  restating in C6 docs.
- **`retention.py`.** `pack` (LZMA chunks of small blobs), `collect` (drop superseded blobs never rooted by a
  retained snapshot), `prune_snapshots`, with O(new events) incremental scans. **MINE:** C6 needs the same
  rooted GC for checkpoint chunks.
- **`history.py`** (`state_at` `:125`, `events_of` `:179`, `mainline_digest` `:320`). Historical state at a
  time or sequence number from the nearest snapshot plus verified replay; an entity's events including the
  cohort batches that touched its row; the main-line digest for counterfactual comparison. **ADAPT:** these
  are exactly the provenance and counterfactual queries C6 needs, re-implemented over segments and
  checkpoints.
- **`integrity.py`.** `trace_writes` attributes every state write to a module and flags cross-module and
  handler writes, plus content fingerprints for writes that bypass the API. **MINE** as a test-only tool.
- **`inference_batch.py`.** Groups compatible model calls into one merged forward pass, records it once, and
  states plainly that float results depend on batch composition, so the merged call is recorded and never
  recomputed. **MINE:** this is the rule for any non-bit-exact backend output that feeds the world.

### 2.3 `sandbox/` (runner, metering, bridge, isolation, jail, learnerhost)

- **What the runner does** (`runner.py:1-24`). Agent Python programs run in their own process with:
  - an empty environment and rlimits;
  - an unprivileged uid (per tenant: `TENANT_UID_BASE + hash`, `:119-125`);
  - Landlock (read-only stdlib and approved packages, read-write workdir, no TCP);
  - seccomp (no sockets, exec or ptrace; signals and scheduling only on self);
  - a JSON-lines pipe;
  - parent-side wall timeouts (`job_wall_s = 10.0`, `:76`) and nested time budgets on the monotonic clock
    (`nest_left`, `:104-108`).
- **Parent-side metering** (`metering.py`). CPU from the process CPU clock of the sandboxed pid (`:74-91`),
  VmHWM, threads, workdir bytes, and deleted-but-open files (`held_bytes`, `:198-263`). `work_units = (cpu_ns -
  30 µs - 1.5 ns/byte) / 350` (`:54-56`, `:266-267`).
- **The "deterministic" cost model** (`:20-35`, `Memo.bill` at `:398-466`, `DiskMemo` at `:289-364`) bills the
  *first measurement* of each computation key (lineage, files, job, RPC transcript, outcome). A later
  measurement within `MEMO_TOL = 3.0 ×` anchor + 1 ms is billed at the anchor (`:68-69`).
- **The path into the world.**
  - `bridge.run_in_ctx` records `{result, stdout, cpu_ms, rpcs}` through `reserve/fill` (`bridge.py:132-173`).
  - `services/cloud.py:212-215` turns `cpu_ms` into compute units and emits `cloud.usage` (`:257-258`).
  - Its applier folds `cpu_ms` into the deployment's `cpu_est` moving average (`:763-790`), which later
    pricing and capacity decisions read.
  - Trusted in-process code uses `sys.monitoring` line counts in deterministic mode (`bridge.py:34-74`,
    `:223-246`). Those are deterministic only for a fixed interpreter and library versions.

**Defects for C6 (why measured metering cannot be the world's accounting).**
1. Measured CPU varies on every run (measured 10.54–10.59 ms for one program). This is the `cloud.usage`
   divergence the directive cites.
2. The memo makes billing equal only for the same lineage on the same machine with a shared memo file.
   - A fresh machine, an evicted anchor (`MEMO_SCOPE_MAX = 200k`) or a race between first writers gives other
     numbers.
   - The anchor depends on which run happened to go first.
   - The 3× + 1 ms tolerance lets a program do up to about 3× the billed work on reruns.
   - Billing is keyed by the outcome, so it is not a function of the computation's structure.
3. Wall-clock timeouts (`job_wall_s`, cloud `request_timeout_s = 5.0`, `services/cloud.py:236`) and the
   nested monotonic budget decide whether a job succeeds. Machine load therefore changes in-world outcomes.
4. The cost unit is calibrated to "one CPython line on the build host" (`NS_PER_WORK_UNIT = 350`).
   Changing the host changes the economy.

**Verdict.** `metering.py` billing: **DO NOT REUSE** for anything that enters world state. Its probes
(`cpu_ns`, `hwm_kb`, `threads`, `dir_usage`, `held_bytes`, `as_fs_identity`) are good **host watchdog
telemetry**: keep them, but write their output only to the non-hashed ops log.

**Isolation code** (`boot.py:62-104` Landlock, `:107-296` seccomp; `jail.py`; `isolation.py`). The rules
encode the results of real probes:
- covert channels between worlds through other processes' CPU clocks (`rule_cpu_clocks`, `:225-234`);
- shared futex wakes on file-backed pages (`:211-223`);
- flock / `F_SETLK` on shared stdlib files (no-op'd, `:182`);
- dnotify / `F_SETOWN` / `F_SETSIG`;
- System V / POSIX IPC, inotify and fanotify;
- reads and writes of `ioprio` / `sched` / `getpriority` on other pids (`SELF_ONLY`, `:147`);
- `cachestat` and RWF_NOWAIT page-cache oracles;
- memfd beyond `RLIMIT_AS`.

Measured here: Landlock ABI 4 (net rules available), libseccomp present, root available. The seccomp filters
are default-allow plus a denylist (`seccomp_init(0x7FFF0000)`, `boot.py:249`, `jail.py:287`). That is
pragmatic for CPython/NumPy and needs review for a GPU/JAX process.

**Verdict: REUSE.** Consolidate `boot.py` and `jail.py` into one `c6/jail` module with modes (python-worker,
native-tool, learner, learner-gpu). They duplicate the DENY / SELF_ONLY / futex / fcntl tables today.

- **`learnerhost.py`.**
  - Good: its own claimed uid (`_instance_uid`), jail, rlimits, a disk-quota watchdog including deleted-open
    files (`:379-405`), JSON control pipe, hashed checkpoint copy-out.
  - **Defect:** the read-only path list includes `src = _reachable_copy(_src_root())`, i.e. the entire
    crucible tree (`:151-152`, `:326-330`). That includes reference solvers, generators, graders and
    hidden-parameter code. No GPU support.
  - **ADAPT:** expose only a vendored client SDK (protocol plus observation types) and the learner's own
    code. Add an explicit `/dev/nvidia*` allowance in a GPU mode.
- **`bridge.py`.** `reserve`/`fill` with an RPC transcript that regeneration re-issues, and recorded-outcome
  size bounds (`RECORD_RESULT_MAX`, `RECORD_TREE_MAX`, `:81-85`). **MINE:** the external-outcome event in
  section 3 keeps the transcript and bounds but drops `cpu_ms`.

### 2.4 `experience/` (interface, modes, remote, wrappers, reference learner)

- **Interface** (`env.py:26-44`). `agents / observe / execute / observe_since / tools / advance / reward /
  verify`. `execute` never moves the clock; the driver calls `advance`, which makes it a semi-MDP.
- **`Observation`** (`observation.py:1-60`) is a JSON-native record: exact `numbers`, `arrays`, `text`,
  `artifacts`, `tools`, `events` with `cause`, `entities`, `resources`, `cursor`, `objective`.
- **Modes** (`modes.py:1-21`, `:63-101`). `observation_only` is the default everywhere (reward 0.0, evaluator
  fields hidden through `core.evaluator_only`); `verified_terminal_outcome` and legacy only when named.
- **ExperienceStore** (`store.py:1-24`). Append-only JSONL shards with per-line hashes, a hash-chained
  manifest, CAS side blobs and a single-writer lock: **REUSE** for learner experience logs.
- **`remote.py`.**
  - `host()` spawns the world process with a participant pipe (bounded JSON frames only, `PARTICIPANT_OPS`
    allow-list; pickles refused after a demonstrated RCE, `:20-24`) and a trusted evaluator pipe.
  - `evaluate()` (`:371-433`) runs world, learner and evaluator as three processes with a sealed 62-bit seed
    (`:325-328`).
  - **Defect:** the learner process (`_learn`, `:351-368`) is a plain `multiprocessing` spawn. It runs as the
    same uid with no jail. It inherits the evaluator's environment and can read the whole filesystem,
    including the crucible sources (and hence the generators and graders). It can signal the world process,
    and can read `/proc/<world>/environ` and `cmdline` (Yama scope 1 restricts attach, not READ-mode access).
    The docstring itself defers stronger isolation to the sandbox (`:40-42`).
  - **ADAPT:** always launch the learner through the C6 learner jail. Keep the framing and the allow-lists.
- **`gym.py`.** Gymnasium/PettingZoo wrappers with a slot table for `numbers` plus lossless JSON text.
  **ADAPT:** C6 needs `Box` tensors for egocentric lattice patches and a `VectorEnv` over batched worlds
  (the deps are missing in this venv).
- **`reference.py`.** A ~0.2M-parameter GRU over hashed observation features; actions filled from JSON tool
  schemas; PPO plus a world-model loss. **MINE:** it proves the interface, but its action head is
  economy-tool-shaped.

**Fitness.** The *principles* carry over directly: architecture independence, observation-only default,
evaluator outside the observation, cursor-lossless events, out-of-process evaluation. The *payload shapes*
(MCP tool specs, bank balances, cents) do not. C6 needs:
- typed tensor observations (local lattice window, inventory vector, own-program VM state), plus the JSON
  envelope;
- a fixed action schema (VM program submission or primitive actions);
- `step_batch(actions[B]) → obs[B]` for JAX-batched worlds.

### 2.5 `domains/lawlang.py` and `domains/science.py`

- **`lawlang.py`** (`:144-217`) compiles a Python *expression* by walking its AST. It accepts only numeric
  constants, declared names, + − × ÷ \*\*, single comparisons, `a if c else b`, and 13 whitelisted functions,
  bounded by `MAX_LEN = 2000` and `MAX_NODES = 300`. The result is a NumPy-vectorised closure with guarded
  division, power, log and exp, clipped to ±1e12. It also has nine seeded hidden-law families plus a held-out
  split.
  - **Fit:** excellent as C6's "universal experiment" model language. It is pure, safe, bounded and cheap to
    meter: cost = `n_nodes × n_points` is deterministic and known before evaluation.
  - **Defects for cross-backend equality:**
    - transcendental functions go through NumPy/libm (`np.exp`, `np.sin`; SIMD paths differ by machine), and
      XLA's implementations differ by ulps;
    - `_powop` uses `np.mod(b, 1.0)`.
  - **REUSE** with two additions:
    - a `cost()` method;
    - either evaluate authoritative world laws on the reference backend only (and record the results), or
      define a fixed-point or correctly-rounded subset for laws evaluated inside the JAX physics.
- **`science.py`.** Phenomena with hidden laws. Apparatus with settable sub-ranges, a stated datasheet
  precision (honest, or optimistic through `sd_mult` / `stated_rel`), and a hidden gain, offset and drift.
  Measurements are queued per apparatus capacity and completed by a scheduled process with seeded noise
  (`pr_complete`, `:575-600`). Certified standards drive a weighted-least-squares calibration with covariance
  (`correction`, `:271-307`).
  - **Replication** (`fit_stats`, `:309-347`) is a generalised χ² over the reporter's corrected readings.
    The covariance is diagonal datasheet variance at the model prediction plus the propagated calibration
    covariance. The p-value comes from scipy `gammaincc` (`:86-90`). Blind "standards bureau" challenges
    outside the bookable ranges test extrapolation (`:602-651`). Rival and replication labs act only through
    the tools.
  - **Coupling:** `depends = ("identity", "bank", "artifacts", "docs")` (`:97`); payments through
    `bank.move` and `ident.authorize` (`:394-396`).
  - **Determinism:**
    - values are rounded to 4 decimals before entering events (`:593`), which is good;
    - `np.linalg.inv` / `solve` in replication depend on the BLAS build, and the results are rounded to
      4–6 decimals but could still flip at rounding boundaries.
  - **ADAPT (extract):** a domain-free `experiment` service with phenomenon, apparatus, run, dataset,
    publication and replication. Costs go in C6 resource units, payments through C6 accounting, and the χ²
    survival function is computed without scipy (a regularised incomplete gamma series, about 30 lines).

### 2.6 `research/stats.py` and `research/v5`

- **`stats.py`** (all 280 lines):
  - `mean_ci` (percentile bootstrap, seeded);
  - `proportion_ci` (Wilson, exact at edges);
  - `paired_diff` (bootstrap CI plus sign-flip permutation p, exact enumeration when n ≤ 16, `:78-101`);
  - `unpaired_diff`, `prob_improvement`, `holm`, `auc`, `steps_to_threshold`, `curve_band`, `iqm_ci`;
  - `ratio_ci` (undefined unless the denominator's CI is above 0);
  - `low_n` flags below 5.

  Pure NumPy, deterministic. One policy defect: `_arr` silently drops non-finite values (`:20-22`), so a
  crashed or NaN run vanishes instead of counting as a failure. C6 should make that explicit
  (`on_nonfinite="fail" | "drop" | "worst"`). **REUSE AS-IS.**
- **`v5/hstats.py`** (`crossed_diff` `:57`, `crossed_bootstrap` `:90`, `verdict` `:116`, `null_calibration`
  `:153`). Seeds × worlds crossed design with Welch-Satterthwaite degrees of freedom; "significant" needs
  ≥ 3 seeds per arm and a CI excluding zero, otherwise "underpowered". This fixes the audited 94 %
  false-positive rate of seed-averaged bootstrapping. **REUSE AS-IS.**
- **`sealed.py`** (`create_set` `:175`, `open_set` `:355`, `rotate` `:216`). Seeds are derived from a salt
  outside the repo; budgeted access with an append-only access log; contamination on over-budget; generation
  rotation; aliases instead of seeds in results; a call-stack caller check (`ALLOWED_CALLERS`, `:45`).
  **ADAPT:** put the salt directory under the evaluator uid (mode 0700) so that file permissions, not stack
  inspection, keep learners out.
- **`v5/evaluator.py`** (`:1-37`). A `python -I` evaluator process with an evaluator channel and a
  participant channel (newline JSON); unguessable episode tickets; preregistration hashes required before
  confirmation partitions; view-restricted results.
  - Its own stated residual: "same uid and same filesystem (no uid jail)".
  - **ADAPT:** this becomes the C6 evaluator process under its own uid.
- **`v5/fresh.py`.** Weights-only evaluation in a fresh jailed process. It checks hashes of `arch.json` and
  `params.npz`, loads with `allow_pickle=False`, accepts only declared parameter names, dtypes and shapes,
  confirms the parameter hash is unchanged after evaluation, and that a planted canary file is unreadable.
  **ADAPT** as the C6 checkpoint-evaluation protocol.
- **`v5/levels.py`** (six generalisation levels with measured disjointness), **`v5/curriculum.py`** (weakness
  profiler; forgetting as a paired drop on exact revisits; generalisation as the seen-vs-unseen gap),
  **`v5/adversarial.py`** (10 controls: process_stash, file_stash, config_smuggle, pickle_checkpoint,
  evaluator_reach, calibration_shortcut…). **MINE FOR IDEAS:** all are bound to the C5 rapid registry and
  `compose` generator. The *control catalogue* should become C6's adversarial test suite.

### 2.7 `acceptance/v5`: anti-forgery ideas worth keeping

From `checker.py:1-46`, `evidence.py:1-30` and `ledger.py:1-22`:
1. **Ablation check.** With every implementation function raising, the producing test must not record the
   same metrics.
2. **Re-execution in a fresh clone of HEAD decides status.** Static consistency never does ("a forger with
   write access can make every file consistent").
3. **Bind evidence to code.** Git blob ids of every imported module; foreign-module, patched-function and
   startup-hook detection; an audit hook recording `files_read`.
4. **Metrics must be non-constant and measured;** tests must not skip, mock or swallow (`testscan`).
5. **A hash-chained, append-only change-control ledger** for criteria, with "provably at least as strict"
   checks.
6. **Independent review with its own reproduction** within tolerance.

**MINE FOR IDEAS.** The machinery (~8k lines) is entangled with git history, MASTER_SPEC anchoring and pytest
internals. For C6, items 1, 2 and 3 matter most and can be rebuilt small: a run manifest that pins
code hashes, a re-execution of a sampled segment, and an ablation run per claim.

### 2.8 `scale/slots.py` (compute governor)

**What it does.** A machine-wide FIFO admission queue with EASY backfill. It pins CPUs
(`sched_setaffinity`, re-pinned by a watchdog), caps thread pools through environment variables, kills on PSS
over the RAM grant, caps GPU memory through a torch-allocator `sitecustomize`, and enforces GPU-seconds, disk
growth, inference tokens and the active-world count. A subreaper catches detached grandchildren. Usage is
logged to `usage.jsonl` (`:1-55`).

**Fitness.** It is an *operations* tool, orthogonal to world semantics, and directly useful on this shared
machine (cores 0–23 are reserved for live CAM). Defects for C6:
- the GPU cap is torch-specific (JAX needs `XLA_PYTHON_CLIENT_MEM_FRACTION` / `XLA_PYTHON_CLIENT_PREALLOCATE`
  instead);
- the kernel imports `scale.governor` on every `World` construction.

**Verdict: REUSE AS-IS** as an external launcher, with a JAX memory-cap addition. Never import it from the
C6 kernel.

---

## 3. Proposal (1): deterministic metering for C6

**Principle.** World-visible cost is a pure function of world-visible quantities. Host time, memory and load
are infrastructure facts: they may abort or retry a run, but they never become a world transition.

### 3.1 Units and budgets

- One integer unit, the **op** (`int64`). Every agent and every program has per-tick and per-epoch op budgets
  held in world state. Budgets are replenished deterministically, for example from the agent's in-world energy
  or resource holdings.
- All costs are integers. Prices are integer tables versioned with the world schema (`cost_table_version` in
  the spec), so a cost change is a schema change, not drift.

### 3.2 VM instruction metering (the bounded deterministic agent VM)

- **Design.** A small register or stack VM with integer arithmetic (int32/int64 wraparound defined) and
  optional fixed-point. No host floats in authoritative paths. Memory is bounded, explicit and linear
  (pages). Loops are allowed. Execution is **fuel-metered**: before each instruction, `fuel -= cost[opcode]`;
  at `fuel < 0` the program **traps deterministically** at that instruction.
- **On a trap.** The trap is recorded, effects since the tick start are discarded (journal rollback, as in
  `state.py`), and the fuel spent is charged.
- **Example cost table:**

  | Instruction class | Cost (ops) |
  |---|---|
  | arithmetic, logic, move | 1 |
  | mul | 2 |
  | div, mod | 4 |
  | branch | 1 |
  | load/store | 2, + 1 per 64 B for bulk copy |
  | call/ret | 3 |
  | memory growth | 16 per page at allocation and per tick resident (rent) |
  | message send | 8 + 1 per 16 B |
  | sense (read the local lattice window) | 4 + 1 per cell read |
  | act (enqueue an intent) | 10 + rule-specific |
  | artifact read/write | 20 + 1 per 64 B |
  | experiment request (`lawlang`) | `n_nodes × n_points × 2` + apparatus price |

- **Capabilities.** The VM has no ambient authority. A program receives a capability table of handles (sense
  radius R, actuator set, artifact handles, a message channel to agent X, an experiment apparatus id). Each
  host call checks the handle's rights and is metered from the table above. Capabilities are world state
  (granted, revoked and delegated by events), so permission checks replay exactly.
- **Implementation options, in this order:**
  1. **A pure-Python reference interpreter plus a JAX `lax.while_loop` interpreter** over a padded instruction
     array, so that many agents' programs run in a batch with a per-lane fuel counter. Bitwise equality
     between the two is checkable because all ops are integer.
  2. **WASM with wasmtime fuel** for the reference backend if richer programs are needed. Fuel counts are
     deterministic per instruction, but a JAX twin is then impractical.

  C5's CPython sandbox stays only for *native tools* run by the operator, never for agent programs that
  affect world state.

### 3.3 Physics metering

- **Physics charges.** Costs come from counts the step function computes anyway:
  - number of active chunks × the chunk update cost;
  - number of reactions fired (from integer reaction counters), times their energy cost;
  - transported mass and distance;
  - per-entity metabolism.

  The step function returns these counters as part of its pure output, computed identically in the NumPy and
  JAX backends. They are debited in the same atomic tick transition.
- **Region activation.** It costs ops for whoever triggers it (a sparse-region policy). Simulation-resolution
  changes are priced, so agents cannot force full-resolution simulation for free.

### 3.4 Conflict resolution, the place where metering meets simultaneity

The tick protocol has three phases:
1. **Collect.** Every agent's VM runs against the *same* pre-tick snapshot (read-only), producing intents
   plus fuel use. Order does not matter because nothing is written.
2. **Resolve.** Resolution is documented and deterministic: intents on the same target cell or object are
   ordered by `(priority from world rules, bid in ops if markets exist, hash(tick, agent_id, intent_index,
   world_seed))`.
   - Losers' intents fail with a recorded reason; their fuel is still charged.
   - Conservation laws (mass, energy) are enforced by integer accounting during resolution.
3. **Apply.** One atomic transition per tick; rollback of the whole tick on an invariant failure, which is a
   bug, not a world event.

### 3.5 External nondeterministic outcomes

These include LLM or human text, real data, native-tool output, and anything not computed by the world
itself.

- **One ingress event type**, recorded *before* use:

  ```
  ext.outcome {
    id, source, request_digest, response_ref (sha256 CAS), response_bytes,
    tick_requested, tick_delivered, cost_ops, schema_version
  }
  ```

  - `tick_delivered` is chosen deterministically (request tick + declared latency in ticks), or recorded as
    an input when the run is interactive. Host latency never decides it.
  - `cost_ops` is a deterministic function of request and response sizes (bytes or tokens) and the source's
    tariff, never of the time taken.
- **Replay and regeneration** read `response_ref` from the CAS and never call the source (C5's
  `reserve/fill` + `regenerate`, `kernel.py:393-414`, `:1262-1315`). The request is re-derived and its
  digest compared, so a regenerated run that would ask a *different* question is a detected divergence.
- **Host failures.** Timeouts, OOM and crashes of an external worker are **not** world outcomes.
  - The orchestrator either retries, or records `ext.outcome{status: "unavailable"}` as an *input*, decided by
    the orchestrator and logged once.
  - Wall-clock limits are set well above the fuel-equivalent bound, so a fuel trap always comes first for
    in-world code.
- **Host telemetry.** CPU ns, RSS and wall time of every process go to a separate, non-hashed ops log
  (`ops.jsonl`) with run id and tick range, for capacity planning and anomaly alarms. Reuse the C5 probes:
  `metering.cpu_ns`, `hwm_kb`, `dir_usage`, `held_bytes`.

**Acceptance test for the design.** Run the same spec and seed twice:
- in two fresh processes on two different CPUs (taskset sets with different SMT siblings), and
- under a CPU stress neighbour.

Event-log hashes and checkpoint digests must be byte-identical. Today the first `cloud.usage` event breaks this.

---

## 4. Proposal (2): recording events from a JAX batched backend

### 4.1 Split the record into two logs

1. **Control-plane log** (hash-chained, canonical, low rate). World creation (spec plus code hashes plus
   backend id), agent joins and leaves, capability grants, VM program submissions (CAS ref), per-tick
   **intent batches** (one record per tick per world: CAS ref to an int32 array `[n_intents, k]`),
   conflict-resolution *summaries*, `ext.outcome`, artifact creation, region activation, checkpoint markers,
   and branch (fork) markers.
2. **Physics segments.** One record per world per *K* ticks. This replaces per-cell events entirely.

Physics transitions are a pure function

```
state' , counters, obs = step(state, intents, tick, seed)
```

using a **counter-based RNG** keyed by `(world_seed, stream_id, chunk_id, tick)` (threefry/philox in uint32
ops, implemented identically in NumPy and `jax.numpy`). So no randomness and no deltas need recording at the
default level: the inputs determine everything. Because the RNG is not keyed by log position (the C5
`main_seq` problem), a fork that changes one region perturbs only that region's causal future.

### 4.2 Trace levels (per world, per run, changeable at checkpoint boundaries)

| Level | Recorded per segment of K ticks | Use |
|---|---|---|
| T0 `inputs` | intent-batch refs (already in the control log) + end-of-segment state root | production runs; replay by recomputation |
| T1 `digests` (default) | T0 + per-tick state root (Merkle root over chunk digests, `uint32[K]` or `bytes32[K]`) + per-tick counters (ops charged, reactions, mass totals) as one array blob | cheap divergence localisation, accounting audits |
| T2 `deltas` | T1 + per-tick sparse deltas of changed chunks (CAS blobs, dedup by content) | provenance queries without recomputation, debugging |
| T3 `entities` | T2 + per-entity semantic events derived from the deltas (C5-style events), small worlds only | analysis, teaching, unit tests |

- **One write per segment.** Each segment is a single canonical record:
  `{world, tick0, K, backend, backend_version, trace_level, input_refs, roots_ref, counters_ref, delta_refs,
  prev_segment_hash}`. It is chained, and appended in **one storage transaction per segment**.
  - With vmapped worlds, it is one transaction per batch of B worlds × K ticks.
  - Writes are asynchronous: the device step for segment n+1 overlaps the host write of segment n.
- **No DB transaction per physics event** at any level. At T3, events are derived and batch-written.

### 4.3 Digests on device

- Authoritative state is integer (int32 fixed-point for continuous quantities). Floats are allowed only in
  observations and derived statistics.
- **Per-chunk hash.**
  - Each chunk (e.g. 32×32 cells × C channels) is hashed on device with an integer mixing hash (a
    murmur/xxhash-style uint32 fold in `jax.numpy`, bitcast for any float leaves) into a `uint32[4]`.
  - The host then computes blake2b over the sorted (chunk_id, chunk_hash) list to get the canonical state
    root. A Merkle tree over chunk ids makes updates O(changed chunks).
- **Cross-backend identity.** The same hash function in NumPy gives the reference root, which is bit-equal for
  integer state.

### 4.4 Checkpoints every N ticks (N = m·K, e.g. K = 64, N = 1024)

- **Format.** `state pytree → canonical serialization`:
  - sorted leaf paths;
  - per leaf: dtype, shape, little-endian raw bytes, chunked along the spatial axes;
  - each chunk stored as a CAS blob (`sha256`), so unchanged and empty chunks of a sparse lattice dedupe
    across checkpoints and forks;
  - a manifest (canonical JSON: schema version, tick, chunk refs, state root, control-log head hash,
    RNG-free).

  No pickle. Restore = fetch chunks, verify sha256, assemble, and compare the state root.
- **World + learner checkpoints.** They are taken at the *same tick boundary*. The orchestrator asks the
  learner process for its checkpoint (arch plus params, as in `fresh.py`; optimiser and replay state as
  separate declared files). It copies the files out itself (as in `LearnerHost.checkpoint`), hashes them, and
  writes a **joint manifest** `{world_ckpt_ref, learner_ckpt_ref, tick, control_log_hash}`. That joint
  manifest is the unit for resume and for fork.
- **Fork.** Fork = new world id + parent manifest ref + a new control-log branch. Chunks are shared
  copy-on-write, so forking is O(1) plus the per-chunk cost of later writes (C5: a 559 ms full copy).
- **Retention.** Rooted GC over chunks, as in C5 `retention.collect`: keep every checkpoint referenced by a
  retained manifest or a branch.

### 4.5 Replay equivalence checks

1. **Self-replay.** For each segment, restore checkpoint C_k, re-run the recorded intents on the same backend
   to C_{k+1}, and compare per-tick roots (T1) and the final root. Run it on all segments in CI worlds and on
   a random 5 % of segments of every published run (seeded by the run id). This is the analogue of C5
   `regenerate`, executed per segment.
2. **Cross-backend replay.** The NumPy reference backend steps from the same checkpoint with the same intents.
   Integer state must give bit-equal per-tick roots.
   - Any float-carrying component must be declared in the schema with a tolerance and is excluded from the
     authoritative root.
   - Run it on every segment of small validation worlds plus sampled segments of large ones, plus
     differential fuzzing: random small worlds and random intents, thousands of ticks, both backends.
3. **Localising a mismatch.** On any mismatch, bisect: per-tick roots → first divergent tick → chunk hashes →
   first divergent chunk → cells. Emit a minimal reproducer (checkpoint ref + intents of that tick).
4. **Batched equivalence.** A world run alone and the same world inside a vmapped batch of B must give
   identical roots (lane independence). This catches cross-lane leakage and reductions whose result depends
   on batch shape.
5. **Learner-side determinism** (optional). Given the same checkpoint and observations, the learner's action
   sequence is reproducible only if the learner is deterministic. It is recorded as intents regardless, so
   world replay never depends on it.

---

## 5. Proposal (3): minimal isolation architecture

Four roles, four uids, one launcher. Linux uids plus Landlock plus seccomp are reused from C5.

| Process | uid (example) | Can read | Can write | Holds | Network |
|---|---|---|---|---|---|
| **Launcher / orchestrator** | root → drops to `c6-orch` after spawning | run config, code release (read-only) | run ledger, ops log, checkpoint store (joint manifests, learner checkpoint copies) | process handles; nothing secret | none |
| **Simulator (world kernel + physics + agent VM)** | `c6-world` | C6 kernel and physics code, world spec, its own store dir (CAS chunks, control log), `/dev/nvidia*` if GPU | its store dir | hidden laws and params, world seed, RNG streams, the full state; agent VM programs run *inside* it (interpreted, capability-checked, fuel-metered: no native agent code) | none; two inherited sockets: participant, evaluator |
| **Learner(s)** | `c6-learner-<n>` (claimed per instance, as `learnerhost._instance_uid`) | the learner's own code dir, Python stdlib and site-packages, a **vendored `c6client` SDK only** (protocol plus types, no crucible sources: fixes `learnerhost.py:326-330`), `/dev/nvidia*` in GPU mode | its private dir (quota watchdog from C5) | one inherited participant socket (or a relay pipe through the orchestrator, as `hosted.py`) | none (Landlock net deny ABI ≥ 4 plus seccomp: no new sockets) |
| **Evaluator** | `c6-eval` | verifier and statistics code, sealed-salt dir (0700 `c6-eval`), preregistrations, evaluation configs | results dir (0700 → published copies by orchestrator) | evaluator socket to the simulator (privileged queries: hidden truth, verifier outcomes), episode tickets | none |

**Rules.**
- **Separate uids** make `/proc/<pid>/{environ,mem,maps,fd}` unreadable across roles without
  CAP_SYS_PTRACE. That is the C5 container's case, as `metering.as_fs_identity` notes. They also make kill
  and ptrace impossible across roles, which closes the `remote.evaluate` same-uid hole.
- **Seccomp in every role** reuses the C5 tables: `DENY` (sockets except inherited, exec except
  orchestrator, ptrace, mount, ns, bpf, io_uring, keyrings, SysV/POSIX IPC, inotify/fanotify, memfd),
  `SELF_ONLY` signal and scheduling rules, shared-futex wake denial, other-process CPU-clock denial,
  `F_SETOWN`/`F_SETSIG`/`F_NOTIFY` denial, and flock no-op.
  - *GPU caveat:* the CUDA driver needs `ioctl` on `/dev/nvidia*`, `mmap`, and threads.
  - Validate the denylist against a JAX GPU process before enabling `memfd_create` / `ioctl` restrictions in
    the GPU modes (CUDA's IPC uses memfd/shm on some driver versions).
- **Landlock read-only sets are explicit lists**, as `isolation.RO_SYSTEM` plus per-role paths. No role
  except the simulator can read world code that embeds hidden-law generators. The evaluator reads verifier
  code, not physics internals.
- **Wire protocol.** Bounded newline-JSON or length-prefixed canonical frames, **never pickle**, with op
  allow-lists per channel (C5 `remote.PARTICIPANT_OPS` / `EVALUATOR_OPS`, `evaluator.PARTICIPANT_OPS`).
  Large observations go as raw little-endian tensors with a JSON header (shape, dtype, sha256).
- **Seeds.** Sealed 62-bit seeds are drawn by the evaluator and passed to the simulator over the evaluator
  socket; the learner never sees them (C5 `remote.sealed_seed`, `sealed.py` salt under `c6-eval`).
- **Checkpoints out of the learner.** The orchestrator (not the evaluator) copies files out of the learner
  directory with `O_NOFOLLOW`, size caps and hashing (`LearnerHost.checkpoint`). Weights-only evaluation runs
  in a *fresh* learner-jail instance with only `arch.json` + `params.npz` (`fresh.py` checks, `allow_pickle=False`).
- **Native tools** the world needs (FFmpeg, a browser), if any, run under the C5 `jail.py` native-tool mode
  with their own uid. Agent-supplied native code is not part of C6.
- **Host resource governance.** The launcher wraps each role in `scale/slots.py` grants: CPU pinning to cores
  24–111 on this machine, PSS caps, and GPU memory via the XLA environment caps rather than the torch
  allocator hook.

**What to reuse verbatim vs. rewrite.**
- Verbatim: the seccomp rule builders and tables (`boot.py:107-296`, `jail.py:274-…`), the Landlock helper
  (`boot.py:62-104`), `isolation.available()` / `uid_for` / `_write_cfg` / `RO_SYSTEM` / `_loaders`, the
  learnerhost uid claim, disk watchdog and checkpoint copy-out, the metering probes for watchdogs,
  `remote._send_json` / `_recv_json` framing.
- Rewrite: process topology (one launcher spawning four jailed roles instead of `multiprocessing.spawn`
  children), the learner's read-only list (client SDK only), GPU modes.
- Delete from the trusted path: in-process evaluator-only filtering as a *security* boundary
  (`core/evaluator_only.py`). In C6, evaluator quantities live only in the evaluator process and the
  simulator's evaluator socket.

---

## 6. Suggested porting order

1. `core/canonical.py` and the `state.py` journal → C6 control-plane log with segment records. `storage/sqlite.py`
   append changed to one transaction per segment; CAS from `substrate/artifacts.py` (core only).
2. Counter-based RNG (uint32 threefry/philox) in NumPy and JAX, with bit-equality tests.
3. Physics `step()` reference backend (integer state, chunked lattice) → JAX backend → the equivalence
   harness of section 4.5.
4. Deterministic VM (Python reference, then JAX batched) with the fuel table and capabilities of section 3.2.
5. Experiment service from `lawlang.py` (as-is, plus `cost()`) and the extracted `science.py` core (no
   bank/identity/docs; no scipy).
6. Isolation: consolidated jail module (boot + jail), learner jail with client SDK, evaluator uid, launcher.
7. Evaluator: `stats.py` + `hstats.py` as-is; `sealed.py` + `v5/evaluator.py` + `fresh.py` adapted; the C5
   adversarial control catalogue rebuilt against C6 (process/file stash, config smuggle, evaluator reach,
   pickle checkpoint, seed guessing).
8. Anti-forgery: run manifest with code hashes, re-execution of sampled segments, an ablation run per claim
   (from `acceptance/v5`).
