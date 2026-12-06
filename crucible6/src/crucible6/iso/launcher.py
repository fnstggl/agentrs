"""The launcher: starts the jailed roles of an isolated experiment (ISOLATION_DESIGN.md section 2; D6-13).

    with Cluster(cores=range(96, 112)) as c:
        ev = c.start_evaluator()                         # third uid; owns the 0700 salt directory
        sim, ends = c.start_simulator(n_channels=1)      # own uid; VecEnv behind C6F1 frames
        sim.request({"op": "configure", ...}); sim.request({"op": "serve"})
        ln = c.start_learner(code_dirs=[...], channel=ends[0])
        out = ln.call("module:function", {...}, env=True)   # fn(env=RemoteVecEnv, **kw) inside the jail

The launcher process is the orchestrator (root in this container; its run directory is 0700). Every role runs the
same small runner (`BOOT`) under `crucible6.iso.jail`: its own claimed uid, Landlock over the role's read set
(`crucible6.iso.fs`), seccomp tool mode, rlimits and a CPU affinity. Roles talk to the launcher over a JSON-lines
control pipe (stdin/stdout) and to each other only over the socket pairs the launcher hands them: the learner holds
one L-channel end (and its control pipe), the simulator the other ends and its E-channel end, the evaluator the
other E-channel end. ``jail=False`` starts the same runner as the launcher's uid without the jail: it exists only for
the positive controls of the E11 attack tests (what a learner reaches without the jail) and never runs an experiment.

Jailed learners additionally run chrooted into a per-instance tree holding only their read set (`fs.learner_root`;
C6-ISO-1: Landlock does not mediate stat/readlink, so guessed paths outside the tree must not exist for them), and the
orchestrator holds each of them to a disk budget (`quota.Watchdog`; C6-ISO-2): above `disk_budget` bytes held in its
private directory - deleted files kept open included - the learner is stopped and the stop is recorded in the run
directory (watchdog.jsonl). A learner writes only its LEARNER_SLOTS pre-created slots; each has an extent-size hint of
one block and a size limit that leaves room for its extent map, so data and metadata together never exceed the budget
(`crucible6.iso.slots`; C6-ISO-3, C6-ISO-5). A self-test of that property on the jail's filesystem runs before the
first jailed learner starts; if it fails, no jailed learner starts.

CPU confinement (C6-ISO-6): every jailed role is pinned to its cores before the jail. Seccomp then refuses affinity,
scheduling-policy and priority changes for any pid. The role runs under RLIMIT_CPU (SIGXCPU at the budget, SIGKILL
CPU_GRACE_S later), a thread cap (RLIMIT_NPROC of its own uid) and RLIMIT_NICE = RLIMIT_RTPRIO = 0. The orchestrator
checks the pinning after start. Roles may only be pinned to CPUs of the orchestrator's own affinity.
"""
from __future__ import annotations

import json
import os
import resource
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

from . import fs, quota, slots as slotfs

JAIL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jail.py")
MAX_REPLY = 64 * 2**20
XLA_FLAGS = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
LEARNER_DISK_BUDGET = 1 << 30        # bytes a learner may hold in its private directory (C6-ISO-2, C6-ISO-3)
LEARNER_MAX_ENTRIES = 100_000
LEARNER_SLOTS = 16                   # files a learner may write: budget = LEARNER_SLOTS x RLIMIT_FSIZE
# What a jailed learner may not do with its writable directory beyond the Landlock rules (C6-ISO-3): preallocate past
# its size limit (fallocate with KEEP_SIZE ignores RLIMIT_FSIZE), open with flags seccomp cannot inspect (openat2),
# create unnamed files (O_TMPFILE, `deny_tmpfile`), or store data in extended attributes.
# copy_file_range reflinks on XFS (shared extents, then copy-on-write outside the slot's extent map; C6-ISO-5).
# statfs/fstatfs: the host filesystem's size and free space (C6-ISO-4); learners do not need them (C12 unchanged).
# mincore: page-cache residency of a shared file's pages; sysinfo: host-wide free memory and process count. Both
# carried bits between two jailed learners (C4'). fadvise (and madvise COLD/PAGEOUT) become no-ops: they would
# let a learner evict shared pages and so reset a page-cache bit.
LEARNER_SECCOMP_DENY = ("fallocate", "openat2", "setxattr", "lsetxattr", "fsetxattr", "removexattr", "lremovexattr",
                        "fremovexattr", "copy_file_range", "statfs", "fstatfs", "mincore", "sysinfo")
LEARNER_SECCOMP_NOOP = ("fadvise64",)
LEARNER_MADVISE_NOOP = (20, 21)      # MADV_COLD, MADV_PAGEOUT
ROLE_CPU_SECONDS_PER_CORE = 24 * 3600   # default RLIMIT_CPU of a jailed role: a day of every core it is pinned to
CPU_GRACE_S = 10                     # SIGXCPU at the limit, SIGKILL this much CPU time later


def max_threads(n_cores: int) -> int:
    """Thread cap of a jailed role (RLIMIT_NPROC of its uid): a JAX learner uses 22 threads on 4 cores, 42 on 8."""
    return 6 * max(1, int(n_cores)) + 32
STDERR_HEAD = 64 * 1024              # what the orchestrator keeps of a role's stderr: the first and the last bytes
STDERR_TAIL = 256 * 1024
STDERR_LOG_CAP = 1 << 20             # bytes of a role's stderr written to its log file in the run directory

BOOT = r"""
import json, os, sys
paths, work = json.loads(sys.argv[1]), sys.argv[2]
sys.path[:0] = paths
os.chdir(work)
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                                   # what the role prints goes to its stderr log, never the protocol
sys.stdout = sys.stderr


def _jd(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    return str(x)


def _reply(obj):
    _proto.write(json.dumps(obj, default=_jd) + "\n")
    _proto.flush()


class _Ctl:
    def recv(self):
        line = sys.stdin.readline()
        return json.loads(line) if line else None

    def send(self, obj):
        _reply(obj)


def _target(spec):
    mod, _, fn = str(spec).rpartition(":")
    if not mod or not fn:
        raise ValueError("an entry is named 'module:function', got %r" % (spec,))
    return getattr(__import__(mod, fromlist=["_"]), fn)


_reply({"ready": True, "pid": os.getpid(), "uid": os.getuid()})
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "close":
        _reply({"ok": True})
        break
    try:
        fn = _target(req["entry"])
        kw = dict(req.get("kw") or {})
        if req.get("env_fd") is not None:
            from crucible6_client import connect
            kw["env"] = connect(int(req["env_fd"]))
        if req.get("ctl"):
            kw["ctl"] = _Ctl()
        out = {"ok": True, "value": fn(**kw)}
    except BaseException as e:
        import traceback
        out = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:800]),
               "trace": traceback.format_exc(limit=8)[-4000:]}
    _reply(out)
"""


class RoleError(RuntimeError):
    pass


def role_env(work: str, extra: dict | None = None) -> dict:
    """The complete environment of a role process: declared variables only (nothing of the launcher's)."""
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": work, "TMPDIR": work, "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "JAX_PLATFORMS": "cpu",
           "XLA_FLAGS": XLA_FLAGS, "TF_CPP_MIN_LOG_LEVEL": "2"}
    env.update(extra or {})
    return env


def cpus_allowed(pid: int, tid: int | None = None) -> set:
    """The CPUs a process (or one of its threads) may run on, as the kernel reports them."""
    path = f"/proc/{pid}/task/{tid}/status" if tid else f"/proc/{pid}/status"
    with open(path) as fh:
        for line in fh:
            if line.startswith("Cpus_allowed_list:"):
                out = set()
                for part in line.split(":", 1)[1].strip().split(","):
                    a, _, b = part.partition("-")
                    out.update(range(int(a), int(b or a) + 1))
                return out
    raise fs.IsolationError(f"no CPU list for pid {pid}")


def address_space(n_cores: int) -> int:
    """RLIMIT_AS for a JAX process pinned to `n_cores` CPUs (measured: 3 GiB fails at 8 cores, 8 GiB at 32; D6-13)."""
    return int((4 + 0.5 * max(1, n_cores)) * 2**30)


class Role:
    """One running role: its process, uid, private directory and control pipe."""

    def __init__(self, cluster, role: str, *, paths: list, ro: list, rw_extra=(), pass_fds=(), jail: bool = True,
                 cores=None, mem_bytes: int | None = None, fsize: int = 2**30, private: str | None = None,
                 start_timeout: float = 300.0, extra_env: dict | None = None, chroot: str | None = None,
                 disk_budget: int | None = None, max_entries: int = LEARNER_MAX_ENTRIES, slots: int = 0,
                 slot_hint: int | None = None, cpu_seconds: int | None = None, threads: int | None = None):
        self.cluster, self.role, self.jail = cluster, role, bool(jail)
        self.killed_by_orchestrator = False
        self.uid = fs.claim_uid(role) if jail else None
        self.proc, self.chroot, self.stopped, self.watchdog = None, chroot, None, None
        try:
            if chroot:             # the role sees only `chroot` (C6-ISO-1); its private directory lies inside it
                inner = os.path.join(fs.BASE, f"{role}-{secrets.token_hex(6)}")
                self.work = chroot + inner
                os.mkdir(self.work, 0o700)
            else:
                self.work = private or tempfile.mkdtemp(prefix=f"{role}-", dir=fs.base())
                inner = self.work
            self.inner_work = inner
            self.slot_hint = None
            for i in range(int(slots)):  # the only files a learner can write (C6-ISO-3); the jail chowns them
                fd = os.open(os.path.join(self.work, f"slot-{i:02d}"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    if slot_hint:        # one-block extent-size hint: no speculative preallocation (C6-ISO-5)
                        ok = slotfs.set_hint(fd, int(slot_hint))
                        self.slot_hint = ok if self.slot_hint is None else (self.slot_hint and ok)
                finally:
                    os.close(fd)
            cores = sorted(cores if cores is not None else os.sched_getaffinity(0))
            self.cores = cores
            self.cpu_seconds = int(cpu_seconds or ROLE_CPU_SECONDS_PER_CORE * len(cores)) if self.jail else None
            self.max_threads = int(threads or max_threads(len(cores))) if self.jail else None
            env = role_env(inner, extra_env)
            py = os.path.realpath(sys.executable)
            argv = [py, "-I", "-S", "-B", "-c", BOOT, json.dumps(list(paths)), inner]
            if self.jail:
                cfg = {"uid": self.uid, "gid": self.uid, "mode": "tool", "ro": sorted(set(ro)),
                       "exec": [py] + fs.loaders(), "rw": [self.work, *rw_extra], "chown": [self.work, *rw_extra],
                       "env": env}
                if chroot:
                    cfg.update(ro=[chroot], exec=[chroot + p for p in [py] + fs.loaders()], chroot=chroot)
                cfg["cpu_lock"] = True       # pinned below, before the jail: no affinity/priority change (C6-ISO-6)
                if slots:
                    cfg.update(rw_fixed=True, deny_tmpfile=True, seccomp_deny=list(LEARNER_SECCOMP_DENY),
                               seccomp_noop=list(LEARNER_SECCOMP_NOOP), madvise_noop=list(LEARNER_MADVISE_NOOP))
                self.cfg_path = fs.write_cfg(cfg, cluster.run_dir)
                argv = [sys.executable, "-I", "-S", "-B", JAIL, self.cfg_path] + argv
            self.err_path = os.path.join(cluster.run_dir, f"{role}-{os.path.basename(self.work)}.stderr")
            self._err = open(self.err_path, "wb")
            self.stderr_bytes, self._err_head, self._err_tail = 0, b"", deque()
            self._err_tail_len, self._err_lock = 0, threading.Lock()
            mem = int(mem_bytes or address_space(len(cores)))
            nproc = self.max_threads if self.jail else 4 * len(cores) + 256
            cpu, jailed = self.cpu_seconds, self.jail

            def pre():
                os.setsid()
                os.sched_setaffinity(0, cores)
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
                resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
                resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))     # threads of the role's own uid
                if cpu:
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + CPU_GRACE_S))
                if jailed:
                    resource.setrlimit(resource.RLIMIT_NICE, (0, 0))          # no nice value below the default
                    resource.setrlimit(resource.RLIMIT_RTPRIO, (0, 0))
            for fd in pass_fds:
                os.set_inheritable(fd, True)
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         pass_fds=tuple(pass_fds), preexec_fn=pre, cwd=self.work, env=env)
            self._err_reader = threading.Thread(target=self._drain_stderr, daemon=True, name=f"stderr-{role}")
            self._err_reader.start()
            self._buf = b""
            hello = self.recv(start_timeout)
            if not hello.get("ready"):
                raise RoleError(f"the {role} did not start: {hello}")
            self.pid, self.proc_uid = int(hello["pid"]), int(hello["uid"])
            if self.jail:
                pinned = cpus_allowed(self.pid)
                if pinned != set(cores):
                    raise fs.IsolationError(f"the {role} runs on CPUs {sorted(pinned)}, not its cores {cores}")
            if disk_budget is not None:
                self.watchdog = quota.Watchdog(self, disk_budget, max_entries,
                                               os.path.join(cluster.run_dir, "watchdog.jsonl"))
                self.watchdog.start()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ control pipe
    def send(self, obj: dict) -> None:
        if self.proc.poll() is not None:
            raise RoleError(f"the {self.role} is not running: {self.stderr_tail()}")
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        self.proc.stdin.flush()

    def recv(self, timeout: float) -> dict:
        end = time.monotonic() + timeout
        fd = self.proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = end - time.monotonic()
            if left <= 0:
                raise RoleError(f"the {self.role} did not answer within {timeout:.0f}s")
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                if getattr(self, "_err_reader", None) is not None:
                    self._err_reader.join(2)
                if self.watchdog is not None:
                    self.watchdog.join(2)
                self._note_cpu_stop()
                if self.stopped:
                    raise RoleError(f"the {self.role} was stopped: {self.stopped['reason']}: {self.stopped['detail']}")
                raise RoleError(f"the {self.role} exited: {self.stderr_tail()}")
            self._buf += chunk
            if len(self._buf) > MAX_REPLY:
                self.kill()
                raise RoleError(f"the {self.role} sent an oversized control reply")
        line, _, self._buf = self._buf.partition(b"\n")
        m = json.loads(line.decode("utf-8"), parse_constant=lambda c: None)
        if not isinstance(m, dict):
            raise RoleError(f"the {self.role} broke the control protocol")
        return m

    def request(self, obj: dict, timeout: float = 600.0) -> dict:
        self.send(obj)
        return self.recv(timeout)

    def call(self, entry: str, kw: dict | None = None, *, env_fd: int | None = None, timeout: float = 1800.0):
        """Run ``entry(**kw)`` in the role (``env=`` a RemoteVecEnv over `env_fd` when given); its JSON result."""
        r = self.request({"entry": entry, "kw": dict(kw or {}), "env_fd": env_fd}, timeout)
        if not r.get("ok"):
            raise RoleError(f"{entry} failed in the {self.role}: {r.get('error')}\n{r.get('trace', '')}")
        return r.get("value")

    def start_server(self, entry: str, kw: dict | None = None, timeout: float = 600.0) -> dict:
        """Hand the control pipe to a server entry (``entry(ctl=..., **kw)``); returns its first reply."""
        self.send({"entry": entry, "kw": dict(kw or {}), "ctl": True})
        return self.recv(timeout)

    def _drain_stderr(self) -> None:
        """A role's stderr is a pipe drained by the orchestrator (C6-ISO-3): it keeps the first STDERR_HEAD and the
        last STDERR_TAIL bytes in memory, writes at most STDERR_LOG_CAP bytes to the log file in the run directory
        and counts the rest - a role flooding its stderr costs it CPU, never disk."""
        fd = self.proc.stderr.fileno()
        while True:
            try:
                chunk = os.read(fd, 1 << 16)
            except OSError:
                break
            if not chunk:
                break
            with self._err_lock:
                if self.stderr_bytes < STDERR_LOG_CAP:
                    self._err.write(chunk[: STDERR_LOG_CAP - self.stderr_bytes])
                    self._err.flush()
                if len(self._err_head) < STDERR_HEAD:
                    self._err_head += chunk[: STDERR_HEAD - len(self._err_head)]
                self.stderr_bytes += len(chunk)
                self._err_tail.append(chunk)
                self._err_tail_len += len(chunk)
                while self._err_tail_len - len(self._err_tail[0]) >= STDERR_TAIL:
                    self._err_tail_len -= len(self._err_tail.popleft())

    def stderr_tail(self, n: int = 3000) -> str:
        with getattr(self, "_err_lock", threading.Lock()):
            tail = b"".join(getattr(self, "_err_tail", ()))
        return tail[-n:].decode(errors="replace")

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _note_cpu_stop(self) -> None:
        """Record a stop by the kernel's CPU-time limit (C6-ISO-6): SIGXCPU at RLIMIT_CPU, or SIGKILL at the hard
        limit for a role that ignores SIGXCPU (a SIGKILL the orchestrator did not send: the hard limit or the OOM
        killer)."""
        if self.stopped or not self.cpu_seconds:
            return
        try:
            rc = self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return
        if rc == -signal.SIGXCPU:
            self.stopped = {"reason": "cpu time limit", "detail": f"SIGXCPU at RLIMIT_CPU {self.cpu_seconds}s"}
        elif rc == -signal.SIGKILL and not self.killed_by_orchestrator:
            self.stopped = {"reason": "cpu time limit", "detail": f"SIGKILL by the kernel (RLIMIT_CPU hard limit "
                            f"{self.cpu_seconds + CPU_GRACE_S}s, or out of memory)"}

    def kill(self) -> None:
        self.killed_by_orchestrator = True
        if self.alive():
            try:
                os.killpg(self.proc.pid, 9)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def _release_channels(self) -> None:
        """Close the orchestrator's copies of the channel ends this role holds: its peers (simulator, verifier) then
        see the channel close when the role goes away (review R-E11v5-1)."""
        for c in getattr(self, "passed", ()):
            try:
                c.close()
            except OSError:
                pass
        self.passed = []

    def close(self) -> None:
        if self.alive():
            try:
                self.send({"op": "close"})
                self.proc.stdin.close()              # a server role returns to the runner, which then sees EOF
                self.proc.wait(timeout=20)
            except (RoleError, OSError, ValueError, subprocess.TimeoutExpired):
                self.kill()
        if getattr(self, "_err_reader", None) is not None:
            self._err_reader.join(5)
        try:
            with self._err_lock:
                self._err.close()
        except Exception:  # noqa: BLE001
            pass
        self._release_channels()
        fs.release_uid(self.uid)
        self.uid = None
        if self.chroot:
            shutil.rmtree(self.chroot, ignore_errors=True)


class Cluster:
    """The roles of one isolated experiment, started by this (orchestrator) process."""

    def __init__(self, cores=None, jail: bool = True, disk_budget: int = LEARNER_DISK_BUDGET,
                 cpu_seconds: int | None = None):
        if jail:
            ok, why = fs.available()
            if not ok:
                raise fs.IsolationError(f"the jail cannot be applied here: {why}")
        self.cores = self._own_cores(cores)
        self.disk_budget = int(disk_budget)
        self.cpu_seconds = cpu_seconds            # per role; None: ROLE_CPU_SECONDS_PER_CORE x its cores
        self._verifier_of: dict = {}              # id(channel end) -> verifier role
        self._verifier_user: dict = {}            # verifier role -> the learner it serves
        self.slot_test = None
        try:
            fs.sweep()                                    # orphans and the base-tree cache (rate-limited per host)
        except OSError:
            pass
        self.run_dir = tempfile.mkdtemp(prefix="orchestrator-", dir=fs.base())     # 0700 root
        self._hold = os.open(self.run_dir, os.O_RDONLY | os.O_DIRECTORY)        # in use while this cluster lives
        self.roles: list[Role] = []
        self.salt_dir = None
        self._sim_e = None
        self._fds: list = []

    @staticmethod
    def _own_cores(cores) -> list:
        """Roles run only on CPUs the orchestrator itself may use (C6-ISO-6): a core list outside its own affinity
        is refused rather than applied (sched_setaffinity as root would grant any CPU of the container)."""
        own = os.sched_getaffinity(0)
        out = sorted(int(c) for c in (cores if cores is not None else own))
        if not out or not set(out) <= own:
            raise fs.IsolationError(f"cores {out} are not a subset of the orchestrator's own CPUs {sorted(own)}")
        return out

    def slot_geometry(self, budget: int | None = None) -> dict:
        """Size limit and extent-map reserve of a learner's slots for `budget` (default: the cluster's)."""
        return slotfs.geometry(int(budget if budget is not None else self.disk_budget), LEARNER_SLOTS,
                               slotfs.block_size(fs.base()))

    # ------------------------------------------------------------------ read sets
    def private_dirs(self, but: str | None = None) -> list:
        out = [self.run_dir] + ([self.salt_dir] if self.salt_dir else [])
        out += [r.work for r in self.roles if r.work != but]
        return [p for p in out if p and p != but]

    def world_ro(self, uid: int | None) -> tuple[list, list]:
        """(sys.path, read-only paths) of the simulator and the evaluator: the crucible6 sources and the world
        modules' site-packages closure."""
        src = fs.reachable_copy(fs.src_root())
        view, site_ro = fs.site_view(fs.WORLD_MODULES, [fs.src_root()])
        ro = fs.RO_SYSTEM + fs.python_ro() + [view, *site_ro, src] + [p for p in fs.CPU_INFO if os.path.exists(p)]
        return [src, view], ro

    def learner_ro(self, code_dirs, uid: int | None) -> tuple[list, list, list]:
        """(sys.path, read-only paths, trees of the learner's chroot). Jailed learners run chrooted into a tree
        mirroring exactly the trees plus the interpreter, its standard library and shared libraries (C6-ISO-1)."""
        client = fs.client_tree()
        view, site_ro = fs.site_view(fs.LEARNER_MODULES)
        code = [fs.reachable_copy(os.path.realpath(d)) for d in code_dirs]
        ro = fs.RO_SYSTEM + fs.python_ro() + [client, view, *site_ro, *code]
        return [client, view, *code], ro, [client, view, *site_ro, *code]

    def _guard(self, role: str, ro: list, code_dirs=(), but=None) -> None:
        sealed, roots = fs.protected(role, self.private_dirs(but))
        why = fs.exposure([os.path.realpath(d) for d in code_dirs], sealed, roots) or \
            fs.exposure(ro + fs.loaders(), sealed, roots)
        if why:
            raise fs.IsolationError(f"the {role}'s jail would expose a protected path: {why}")

    # ------------------------------------------------------------------ roles
    def start_evaluator(self, jail: bool = True) -> Role:
        a, b = socket.socketpair()
        self._fds += [a, b]
        self._sim_e = a
        self.salt_dir = tempfile.mkdtemp(prefix="evaluator-", dir=fs.base())
        paths, ro = self.world_ro(None)
        self._guard("evaluator", ro, but=self.salt_dir)
        bfd = b.fileno()
        r = Role(self, "evaluator", paths=paths, ro=ro, pass_fds=(bfd,), jail=jail, cores=self.cores,
                 private=self.salt_dir, cpu_seconds=self.cpu_seconds)
        self.roles.append(r)
        b.close()
        rep = r.start_server("crucible6.iso.evaluator:serve", {"e_fd": bfd, "salt_dir": self.salt_dir})
        if not rep.get("ok"):
            raise RoleError(f"the evaluator did not start serving: {rep}")
        r.info = rep
        return r

    def start_simulator(self, n_channels: int = 1, jail: bool = True) -> tuple[Role, list]:
        pairs = [socket.socketpair() for _ in range(int(n_channels))]
        for p in pairs:
            self._fds += list(p)
        paths, ro = self.world_ro(None)
        self._guard("simulator", ro)
        fds = [b.fileno() for _, b in pairs]
        e_fd = self._sim_e.fileno() if self._sim_e is not None else -1
        r = Role(self, "simulator", paths=paths, ro=ro, pass_fds=tuple(fds) + ((e_fd,) if e_fd >= 0 else ()),
                 jail=jail, cores=self.cores, cpu_seconds=self.cpu_seconds)
        self.roles.append(r)
        for _, b in pairs:
            b.close()
        if self._sim_e is not None:
            self._sim_e.close()
            self._sim_e = None
        rep = r.start_server("crucible6.iso.host:serve", {"l_fds": fds, "e_fd": e_fd, "store": r.work})
        if not rep.get("ok"):
            raise RoleError(f"the simulator did not start serving: {rep}")
        return r, [a for a, _ in pairs]

    def start_verifier(self, foundation: bytes, sealed=(), n_channels: int = 1, jail: bool = True, scope: str = "",
                       time_cap_s: float = 10.0, max_text: int = 1 << 22, reasons: bool = False,
                       extra_env: dict | None = None, registry_budget: dict | None = None,
                       reload_cap_s: float = 60.0, learners=None) -> tuple[Role, list]:
        """The verifier role (E11/v5 C16): the formal kernel, its registry, anchor, foundation and sealed targets in an
        evaluator-side process with its own uid and private 0700 directory, reading only the crucible6 sources and
        the world modules (no learner code). Returns (role, submission-channel ends); a learner inherits an end and
        uses `crucible6_client.formal.connect_formal`. ``jail=False`` is for positive controls only."""
        pairs = [socket.socketpair() for _ in range(int(n_channels))]
        for p in pairs:
            self._fds += list(p)
        store = tempfile.mkdtemp(prefix="verifier-", dir=fs.base())     # 0700 root; the jail chowns it
        for name, data in (("foundation.mm", bytes(foundation)),
                           ("sealed_targets.json", json.dumps([str(t) for t in sealed]).encode())):
            with open(os.path.join(store, name), "wb") as fh:
                fh.write(data)
            os.chmod(os.path.join(store, name), 0o644)
        paths, ro = self.world_ro(None)
        self._guard("verifier", ro, but=store)
        fds = [b.fileno() for _, b in pairs]
        r = Role(self, "verifier", paths=paths, ro=ro, pass_fds=tuple(fds), jail=jail, cores=self.cores,
                 private=store, cpu_seconds=self.cpu_seconds, extra_env=extra_env)
        self.roles.append(r)
        for _, b in pairs:
            b.close()
        rep = r.start_server("crucible6.iso.verifier:serve", {"s_fds": fds, "store": store, "scope": scope,
                                                               "time_cap_s": time_cap_s, "max_text": max_text,
                                                               "reasons": reasons,
                                                               "registry_budget": registry_budget or {},
                                                               "reload_cap_s": reload_cap_s,
                                                               "learners": list(learners or [])})
        if not rep.get("ok"):
            raise RoleError(f"the verifier did not start serving: {rep}")
        r.info = rep
        ends = [a for a, _ in pairs]
        for a in ends:
            self._verifier_of[id(a)] = r
        return r, ends

    def start_learner(self, code_dirs=(), channels=(), jail: bool = True, cores=None,
                      mem_bytes: int | None = None, disk_budget: int | None = None,
                      slot_bytes: int | None = None, cpu_seconds: int | None = None,
                      threads: int | None = None, share_verifier: bool = False) -> Role:
        """A learner process reading only the client package, the allow-listed site-packages and `code_dirs`;
        `channels` are L-channel ends it inherits (their descriptor numbers are what `call(env_fd=...)` takes).
        Jailed, it runs chrooted into its own tree (nothing else exists for it, not even for stat). Its writable
        directory holds LEARNER_SLOTS pre-created files and nothing else can be created there (Landlock without
        create/remove/link rights; seccomp without fallocate, its ioctl forms, O_TMPFILE, openat2, xattr writes,
        reflinks). Each slot has a one-block extent-size hint and RLIMIT_FSIZE leaves room for its extent map
        (`slot_geometry`), so data and metadata together never exceed `disk_budget` (C6-ISO-3, C6-ISO-5); the
        slot self-test checks this on the jail's filesystem first and refuses to start the learner if it fails. The
        orchestrator's watchdog still measures it and stops it above the budget (C6-ISO-2). `cores` (a subset of
        the cluster's) pin it; `cpu_seconds` and `threads` override its CPU-time limit and thread cap (C6-ISO-6).
        With ``jail=False`` (positive controls only) the slots get no hint and none of these limits."""
        own = self.cores if cores is None else self._own_cores(cores)
        # one verifier per learner (E11/v6 scope; review M4_E11v5): a verifier shared by isolated learners is a
        # deterministic channel between them (its reply index), so it is refused unless the experiment declares it
        verifiers = {self._verifier_of[id(c)] for c in channels if id(c) in self._verifier_of}
        for v in verifiers:
            if v in self._verifier_user and not share_verifier:
                raise fs.IsolationError("this verifier already serves another learner; isolated learners each get "
                                        "their own verifier (share_verifier=True only for declared shared arms)")
        budget = int(disk_budget if disk_budget is not None else self.disk_budget)
        geom = self.slot_geometry(budget)
        if jail and slot_bytes is None:
            if self.slot_test is None or not self.slot_test.get("ok"):
                self.slot_test = slotfs.self_test(fs.base(), geom)        # raises: the learner does not start
        paths, ro, trees = self.learner_ro(code_dirs, None)
        self._guard("learner", ro, code_dirs)
        chroot = fs.learner_root(fs.learner_root_base(trees=trees)) if jail else None
        try:
            r = Role(self, "learner", paths=paths, ro=ro, pass_fds=tuple(c.fileno() for c in channels), jail=jail,
                     cores=own, mem_bytes=mem_bytes, chroot=chroot,
                     fsize=int(slot_bytes or geom["fsize"]),                   # slot_bytes: tests only
                     disk_budget=budget if jail else None, slots=LEARNER_SLOTS,
                     slot_hint=geom["block_size"] if jail else None,
                     cpu_seconds=cpu_seconds or self.cpu_seconds, threads=threads)
        except BaseException:
            if chroot:
                shutil.rmtree(chroot, ignore_errors=True)
            raise
        for v in verifiers:
            self._verifier_user.setdefault(v, r)
        r.passed = list(channels)                  # closed by the orchestrator when this learner is closed
        self.roles.append(r)
        return r

    def start_probe(self, role: str, code_dirs=(), jail: bool = True, cores=None) -> Role:
        """A process with `role`'s identity rules and read set plus `code_dirs` (tests: what that role can reach)."""
        if role == "learner":
            return self.start_learner(code_dirs, jail=jail, cores=cores)
        paths, ro = self.world_ro(None)
        code = [fs.reachable_copy(os.path.realpath(d)) for d in code_dirs]
        self._guard(role, ro + code)
        r = Role(self, f"{role}-probe", paths=paths + code, ro=ro + code, jail=jail,
                 cores=self.cores if cores is None else self._own_cores(cores), cpu_seconds=self.cpu_seconds)
        self.roles.append(r)
        return r

    def close(self) -> None:
        for r in reversed(self.roles):
            r.close()
        for s in self._fds:
            try:
                s.close()
            except OSError:
                pass
        for r in self.roles:
            if r.work != self.salt_dir:
                shutil.rmtree(r.chroot or r.work, ignore_errors=True)
        if self.salt_dir:
            shutil.rmtree(self.salt_dir, ignore_errors=True)
        shutil.rmtree(self.run_dir, ignore_errors=True)
        try:
            os.close(self._hold)
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
