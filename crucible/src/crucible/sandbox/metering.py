"""Parent-side metering of sandboxed work (DECISION_LOG D-20).

Nothing a sandboxed process reports about itself is trusted for billing, capacity, program cost or adoption: the
process runs agent code, and agent code can rewrite anything in its own address space (counters, monitoring hooks,
the protocol functions; with `ctypes` even raw memory). The parent therefore measures from outside:

* **CPU time** of the whole worker process (every thread, live or exited) through the kernel's per-process CPU
  clock (``clock_gettime`` on ``MAKE_PROCESS_CPUCLOCK(pid, CPUCLOCK_SCHED)``, nanosecond resolution), read by the
  parent before the job is sent, when its result arrives and before the process is killed;
* **wall time** of the job (parent monotonic clock, time spent in brokered world calls excluded);
* **memory high-water** (``VmHWM`` of ``/proc/<pid>/status``), **threads alive** (``/proc/<pid>/task``) and the
  **bytes and entries in the job's working directory** (scanned by the parent during and after the job);
* **background CPU**: CPU the process consumed while it was not serving a job (a thread or code left running after
  the job's result was sent) is detected at the next contact and billed there.

All figures are clamped to be non-negative. The job's recorded outcome (``ctx.reserve/fill`` in
`crucible.sandbox.bridge`, ``ctx.external`` elsewhere) carries them, so replay and regeneration reuse the recorded
measurement exactly and never re-measure.

Deterministic cost model (``params.cost_model = "deterministic"``, ``SandboxConfig.count_lines``). Measured CPU time
jitters by a few per cent between runs, which would make forks and repeated runs of the same world drift apart. The
deterministic model therefore bills *the first parent-side measurement of a computation* for every later identical
computation in the same world lineage (`Memo`): the key is the world lineage (`SandboxConfig.meter_scope`), the
program's files, the job, every brokered world call with its reply, and the outcome. A later measurement may differ
from the remembered one by measurement noise; when it exceeds ``MEMO_TOL`` times the remembered value plus
``MEMO_SLACK_NS`` the fresh (higher) measurement is billed instead and the job is flagged - so remembering never
lets a program do much more work than it is billed for. Programs that behave identically are billed identically
across forks, replays from snapshots taken in the same process and repeated runs. With a machine-level memo file
(`DiskMemo`, ``SandboxConfig.memo_path``; worlds use `default_memo_path()` unless ``params.meter_memo`` is
"process") the anchors are shared by every process of the machine (first writer wins), so a rerun, a resumed run or
a replication of the same world in a NEW process bills exactly the same and the same spec and seed give the same
event hashes; without it, or on another machine with an empty memo, a new process measures afresh (agreement only up
to measurement noise - the honest limit of measuring real work). Worlds that must bill alike although their specs
differ (an experiment's arms that add or remove a module) share a lineage with ``params.meter_lineage``.

Units. ``work_units`` are CPU nanoseconds divided by ``NS_PER_WORK_UNIT`` (calibrated on the reference need solvers:
about one of their executed CPython lines, including the C work it triggers, on the build host - so magnitudes of
realistic service code stay those of the retired executed-line model), after subtracting the protocol work of the job
(``JOB_OVERHEAD_NS`` plus ``PROTO_NS_PER_BYTE`` per byte of the messages exchanged with the parent, all sizes known
to the parent; the per-byte rate is below the cheapest JSON encoding, so a program cannot pad its messages to hide
work). Unlike the retired line count they include work done in C (builtins, numpy), which is real
compute; simple arithmetic loops cost fewer units than lines, C-heavy calls many more.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any

NS_PER_WORK_UNIT = 350.0         # CPU ns per work unit: ~ one executed line of the reference need solvers, build host
JOB_OVERHEAD_NS = 30_000         # fixed protocol overhead of one job (dispatch, output capture), never billed
PROTO_NS_PER_BYTE = 1.5          # protocol allowance per byte of the job's messages, never billed: below the fastest
                                 # CPython JSON rate (long strings, ~2 ns/byte encode or decode; structured data
                                 # 13-21 ns/byte), so no message shape a program chooses carries free work. It was
                                 # 20 ns/byte: padding 20 world calls with 7 MB strings hid 0.15 s of CPU completely
                                 # (wave 3b review, probe v5.sandbox.protocol_allowance_farming)
LOAD_FREE_NS = 3_000_000         # load-time CPU never billed: the import system finding and compiling a small
                                 # program (~2 ms measured). Trusted imports the program names (stdlib modules of
                                 # runner.PRELOAD_STDLIB, approved packages such as numpy, ~65 ms) are preloaded by
                                 # the boot module before the first job and cost nothing; the program's own
                                 # module-level work beyond this allowance is billed (it was free up to 250 ms per
                                 # cold start before: a loop moved to import time ran unbilled)
BACKGROUND_SLACK_NS = 2_000_000  # CPU an idle worker may use between jobs (reading the next request)
MEMO_TOL = 3.0
MEMO_SLACK_NS = 1_000_000
MEMO_MAX = 200_000
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _clockid(pid: int) -> int:
    return ((~int(pid)) << 3) | 2          # MAKE_PROCESS_CPUCLOCK(pid, CPUCLOCK_SCHED)


def cpu_ns(pid: int | None) -> int | None:
    """CPU time (ns) consumed so far by the whole process `pid` (all threads), or None if it cannot be read."""
    if pid is None:
        return None
    try:
        return int(time.clock_gettime_ns(_clockid(pid)))
    except (OSError, ValueError, OverflowError):
        pass
    try:                                   # a process that has exited but is not reaped yet: /proc stat ticks
        with open(f"/proc/{pid}/stat") as fh:
            f = fh.read().rsplit(")", 1)[1].split()
        return int((int(f[11]) + int(f[12])) * 1_000_000_000 // CLK_TCK)
    except (OSError, IndexError, ValueError):
        return None


def state(pid: int | None) -> str:
    """Scheduler state of the process's main thread ('R' running, 'S' sleeping, ...; '' if unknown)."""
    if pid is None:
        return ""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return ""


def settle(pid: int | None, max_s: float = 0.005) -> bool:
    """Wait (briefly) until the process is blocked. The kernel folds a running task's CPU into the process clock only
    at scheduler ticks and context switches, so a reading taken while the worker still runs - it has just written
    its result and is on its way back to reading the next request - can miss up to one tick of work; once it blocks
    the reading is exact. A worker that keeps running after its result (forged completion) is not waited for: the
    work it does afterwards is billed as background work at the next contact."""
    end = time.monotonic() + max_s
    while True:
        st = state(pid)
        if st != "R":
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.00005)


def threads(pid: int | None) -> int:
    if pid is None:
        return 0
    try:
        return len(os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return 0


def hwm_kb(pid: int | None) -> int:
    if pid is None:
        return 0
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def dir_usage(path: str | None, max_entries: int) -> tuple[int, int]:
    """(bytes, entries) under `path`, without following symlinks. Stops counting entries at max_entries + 1."""
    if not path:
        return 0, 0
    total, n = 0, 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                n += 1
                if n > max_entries:
                    return total, n
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                else:
                    total += int(getattr(st, "st_blocks", 0)) * 512 or int(st.st_size)
    return total, n


_LIBC = None


def _libc():
    global _LIBC
    if _LIBC is None:
        import ctypes
        _LIBC = ctypes.CDLL(None, use_errno=True)
    return _LIBC


def as_fs_identity(uid: int | None, gid: int | None, fn):
    """Run `fn()` with this THREAD's filesystem identity set to (uid, gid) (setfsuid/setfsgid act on the calling
    thread only), restored afterwards. Root in this container has no CAP_SYS_PTRACE, so /proc/<pid>/fd and
    /proc/<pid>/maps of a sandboxed process (another uid) are readable only under that process's own identity."""
    if uid is None or os.geteuid() != 0:
        return fn()
    libc = _libc()
    old_g = libc.setfsgid(int(gid if gid is not None else uid))
    old_u = libc.setfsuid(int(uid))
    try:
        return fn()
    finally:
        libc.setfsuid(old_u)
        libc.setfsgid(old_g)


def held_bytes(pid: int | None, uid: int | None, gid: int | None, prefix: str | None) -> tuple[int, list[str], bool]:
    """Disk held by a process outside any directory listing (repair pass after the wave-3b verifier: a learner held
    8x its directory quota and a sandbox worker 2x its working-directory quota in files it had unlinked while
    keeping them open, which `dir_usage` cannot see). Returns (bytes, unmeasured, measurable):

    * bytes - blocks of the regular files the process's threads hold open that have no name left (``st_nlink == 0``)
      and belong to `uid` (each inode once; a deleted system file someone else replaced is not the process's);
    * unmeasured - deleted files under `prefix` kept alive by a memory mapping alone (no descriptor): their size is
      not readable here (``/proc/<pid>/map_files`` needs CAP_SYS_ADMIN), so the caller treats them as a violation;
    * measurable - False when the process's descriptors could not be read at all (then nothing above is known).
    """
    if pid is None:
        return 0, [], False

    def scan():
        import stat as _st
        total, seen, ok = 0, set(), False
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            tids = [str(pid)]
        for tid in tids:
            base = f"/proc/{pid}/task/{tid}/fd"
            try:
                fds = os.listdir(base)
            except OSError:
                continue
            ok = True
            for fd in fds:
                try:
                    st = os.stat(f"{base}/{fd}")
                except OSError:
                    continue
                if not _st.S_ISREG(st.st_mode) or st.st_nlink != 0 or (uid is not None and st.st_uid != uid):
                    continue
                key = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
                if key not in seen:
                    seen.add(key)
                    total += int(st.st_blocks) * 512
        unmeasured = []
        pre = os.path.realpath(prefix) if prefix else None
        try:
            with open(f"/proc/{pid}/maps") as fh:
                for line in fh:
                    if not line.endswith(" (deleted)\n"):
                        continue
                    f = line.split(None, 5)
                    if len(f) < 6:
                        continue
                    path = f[5][: -len(" (deleted)\n")]
                    if pre is None or not (path == pre or path.startswith(pre + os.sep)):
                        continue
                    try:
                        maj, mi = (int(x, 16) for x in f[3].split(":"))
                        key = (maj, mi, int(f[4]))
                    except ValueError:
                        key = None
                    if key not in seen:
                        unmeasured.append(path)
        except OSError:
            pass
        return total, sorted(set(unmeasured)), ok
    try:
        return as_fs_identity(uid, gid, scan)
    except OSError:
        return 0, [], False


def work_units(ns: int, proto_bytes: int = 0) -> int:
    return int(max(0, int(ns) - JOB_OVERHEAD_NS - PROTO_NS_PER_BYTE * max(0, int(proto_bytes))) // NS_PER_WORK_UNIT)


def digest(x: Any) -> str:
    return hashlib.blake2b(json.dumps(x, sort_keys=True, separators=(",", ":"), default=str).encode(),
                           digest_size=16).hexdigest()


MEMO_DISK_MAX = 2_000_000       # anchors kept in a machine-level memo file in all
MEMO_SCOPE_MAX = 200_000        # anchors one world lineage keeps there (its own oldest are dropped beyond)


def default_memo_path() -> str | None:
    """The machine-level memo file worlds share (``$CRUCIBLE_METER_MEMO``; ``off`` keeps memos per process), by default
    ``$CRUCIBLE_CACHE/meter/memo-v1.sqlite`` (``~/.cache/crucible`` when unset, like the shared-space cache)."""
    v = os.environ.get("CRUCIBLE_METER_MEMO")
    if v is not None:
        return None if v.strip().lower() in ("", "0", "off", "none", "process") else v
    base = os.environ.get("CRUCIBLE_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "crucible")
    return os.path.join(base, "meter", "memo-v1.sqlite")


class DiskMemo:
    """The first measurement of each computation, shared by every process of this machine (workstream A, D-21 / K3
    after D-20): an SQLite table ``memo(key, ns, scope)`` where the first writer wins (``INSERT OR IGNORE``), so
    concurrent processes agree on one anchor. Without it a NEW process measured every computation afresh and the same
    spec and seed gave different event hashes run to run (cross-process resume, replication); with it a rerun, a
    resumed run or an independent replication on this machine bills the anchor exactly as the in-process memo does.
    Keys already contain the world lineage (`computation_key`), so worlds never share anchors unless they share a
    lineage. The file is written by the host process only (sandboxed workers cannot reach it).

    Eviction is per lineage (``scope``): a lineage keeps at most `scope_max` anchors (its own oldest go first), and
    when the file holds more than `max_rows` the largest lineage gives up its oldest. The first version dropped the
    oldest rows of the whole file, so one world that ran many distinct computations evicted every other world's
    anchors and their replications in new processes stopped being exact (wave 3b review, probe
    v5.crossworld.meter_memo_eviction_is_per_lineage). Rows written before the scope column existed form one legacy
    group."""

    def __init__(self, path: str, max_rows: int | None = None, scope_max: int | None = None,
                 check_every: int = 10_000):
        self.path = path
        self.max_rows = int(max_rows if max_rows is not None else MEMO_DISK_MAX)
        self.scope_max = int(scope_max if scope_max is not None else MEMO_SCOPE_MAX)
        self.check_every = max(1, int(check_every))
        self._con = None
        self._pid = None
        self._n: dict[str, int] = {}

    def _conn(self):
        import sqlite3
        if self._con is None or self._pid != os.getpid():      # a connection never crosses a fork
            d = os.path.dirname(self.path)
            if d:
                os.makedirs(d, exist_ok=True)
            con = sqlite3.connect(self.path, timeout=30.0, isolation_level=None, check_same_thread=False)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("CREATE TABLE IF NOT EXISTS memo (key TEXT PRIMARY KEY, ns INTEGER NOT NULL, scope TEXT)")
            cols = {r[1] for r in con.execute("PRAGMA table_info(memo)")}
            if "scope" not in cols:                              # a memo file of the first version
                try:
                    con.execute("ALTER TABLE memo ADD COLUMN scope TEXT")
                except sqlite3.OperationalError:                 # another process added it meanwhile
                    pass
            con.execute("CREATE INDEX IF NOT EXISTS memo_scope ON memo(scope)")
            self._con, self._pid = con, os.getpid()
        return self._con

    def _evict(self, con, scope: str) -> None:
        n = con.execute("SELECT count(*) FROM memo WHERE scope = ?", (scope,)).fetchone()[0]
        if n > self.scope_max:
            con.execute("DELETE FROM memo WHERE rowid IN (SELECT rowid FROM memo WHERE scope = ? ORDER BY rowid "
                        "LIMIT ?)", (scope, n - self.scope_max))
        total = con.execute("SELECT count(*) FROM memo").fetchone()[0]
        while total > self.max_rows:
            big, cnt = con.execute("SELECT scope, count(*) AS c FROM memo GROUP BY scope ORDER BY c DESC "
                                   "LIMIT 1").fetchone()
            drop = min(total - self.max_rows, max(1, cnt // 2))
            if big is None:
                con.execute("DELETE FROM memo WHERE rowid IN (SELECT rowid FROM memo WHERE scope IS NULL ORDER BY "
                            "rowid LIMIT ?)", (drop,))
            else:
                con.execute("DELETE FROM memo WHERE rowid IN (SELECT rowid FROM memo WHERE scope = ? ORDER BY "
                            "rowid LIMIT ?)", (big, drop))
            total -= drop

    def first(self, key: str, fresh_ns: int, scope: str | None = None) -> tuple[int, bool]:
        """(the computation's anchor, whether `fresh_ns` just became it)."""
        con = self._conn()
        sc = str(scope or "")
        if con.execute("INSERT OR IGNORE INTO memo(key, ns, scope) VALUES (?, ?, ?)",
                       (key, int(fresh_ns), sc)).rowcount == 1:
            self._n[sc] = self._n.get(sc, 0) + 1
            if self._n[sc] % self.check_every == 0 or sum(self._n.values()) % self.check_every == 0:
                self._evict(con, sc)
            return int(fresh_ns), True
        row = con.execute("SELECT ns FROM memo WHERE key = ?", (key,)).fetchone()
        return (int(row[0]), False) if row is not None else (int(fresh_ns), True)


_DISKS: dict[str, DiskMemo | None] = {}


def _disk(path: str | None) -> DiskMemo | None:
    """The memo file at `path` (None when no path, or after it failed once in this process)."""
    if not path:
        return None
    if path not in _DISKS:
        _DISKS[path] = DiskMemo(path)
    return _DISKS[path]


class Memo:
    """First measurement of each computation per world lineage, optionally backed by a machine-level `DiskMemo`
    (``disk=`` path) so that other processes bill the same anchors.

    Bounded twice: the whole process keeps at most `max_entries` anchors, and when it is full the LARGEST lineage
    gives up its least recently used ones (so one world that runs many distinct computations evicts only its own
    anchors, never a smaller world's - probe v5.crossworld.meter_memo_eviction_is_per_lineage); one lineage keeps at
    most `scope_max` (default: `max_entries`). The wave-3b version bounded each lineage only, so memory grew with
    the number of lineages a process hosted (50 lineages held 50x the bound; wave-3b verifier)."""

    def __init__(self, max_entries: int = MEMO_MAX, scope_max: int | None = None):
        self.max = int(max_entries)
        self.scope_max = int(scope_max if scope_max is not None else max_entries)
        self._d: dict[str, OrderedDict[str, int]] = {}
        self._n = 0
        self._lock = threading.Lock()
        self.hits = self.misses = self.exceeded = 0
        self.disk_errors = 0

    def __len__(self) -> int:
        return self._n

    def _put(self, scope: str, key: str, ns: int) -> None:
        d = self._d.setdefault(scope, OrderedDict())
        if key not in d:
            self._n += 1
        d[key] = ns
        if len(d) > self.scope_max:
            d.popitem(last=False)
            self._n -= 1
        if self._n > self.max:
            # the largest lineage pays; a batch of 1/64 of the bound so that finding it is amortised
            big = max(self._d, key=lambda k: len(self._d[k]))
            bd = self._d[big]
            for _ in range(min(len(bd), max(1, self._n - self.max, self.max // 64))):
                bd.popitem(last=False)
                self._n -= 1
            if not bd:
                del self._d[big]

    def bill(self, key: str, fresh_ns: int, disk: str | None = None, check_ns: int | None = None,
             floor_ns: int = 0, scope: str | None = None) -> tuple[int, str]:
        """(billed ns, "first" | "remembered" | "exceeded"). The first measurement of `key` becomes its anchor; later
        ones bill the anchor unless `check_ns` (default `fresh_ns`; workstream A, D-80: the job's CPU without a
        platform cold start's load) exceeds MEMO_TOL x max(anchor, `floor_ns`) + MEMO_SLACK_NS - then `fresh_ns` is
        billed. `floor_ns` (D-80: LOAD_FREE_NS for program loads) keeps measurement noise around a small anchor from
        counting as grown work. `scope` (workstream O): the world lineage the anchor belongs to, for per-lineage
        eviction."""
        fresh_ns = max(0, int(fresh_ns))
        check = fresh_ns if check_ns is None else max(0, int(check_ns))
        sc = str(scope or "")
        with self._lock:
            rec = self._d.get(sc, {}).get(key)
            dm = _disk(disk) if rec is None else None
            if dm is not None:
                try:
                    anchor, mine = dm.first(key, fresh_ns, sc)
                except Exception:  # noqa: BLE001 - an unusable memo file degrades to the in-process memo
                    self.disk_errors += 1
                    _DISKS[disk] = None
                    anchor, mine = None, True
                if anchor is not None:
                    self._put(sc, key, anchor)
                    if mine:
                        self.misses += 1
                        return fresh_ns, "first"
                    rec = anchor          # another process measured it first: the same tolerance rule applies
            if rec is None:
                self._put(sc, key, fresh_ns)
                self.misses += 1
                return fresh_ns, "first"
            d = self._d.get(sc)
            if d is not None and key in d:
                d.move_to_end(key)
            if check <= max(rec, int(floor_ns)) * MEMO_TOL + MEMO_SLACK_NS:
                self.hits += 1
                return rec, "remembered"
            self.exceeded += 1
            return fresh_ns, "exceeded"

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._n = 0


MEMO = Memo()


def computation_key(scope: str | None, files_digest: str, job: dict, transcript: list, outcome: dict) -> str:
    return digest([scope or "", files_digest, {k: job.get(k) for k in ("kind", "target", "args", "caller", "pattern")},
                   transcript, outcome])
