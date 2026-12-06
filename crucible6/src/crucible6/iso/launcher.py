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
directory (watchdog.jsonl); RLIMIT_FSIZE is the smaller of 1 GiB and the budget.
"""
from __future__ import annotations

import json
import os
import resource
import secrets
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

from . import fs, quota

JAIL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jail.py")
MAX_REPLY = 64 * 2**20
XLA_FLAGS = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
LEARNER_DISK_BUDGET = 1 << 30        # bytes a learner may hold in its private directory (C6-ISO-2, C6-ISO-3)
LEARNER_MAX_ENTRIES = 100_000
LEARNER_SLOTS = 16                   # files a learner may write: budget = LEARNER_SLOTS x RLIMIT_FSIZE
# What a jailed learner may not do with its writable directory beyond the Landlock rules (C6-ISO-3): preallocate past
# its size limit (fallocate with KEEP_SIZE ignores RLIMIT_FSIZE), open with flags seccomp cannot inspect (openat2),
# create unnamed files (O_TMPFILE, `deny_tmpfile`), or store data in extended attributes.
LEARNER_SECCOMP_DENY = ("fallocate", "openat2", "setxattr", "lsetxattr", "fsetxattr", "removexattr", "lremovexattr",
                        "fremovexattr")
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


def address_space(n_cores: int) -> int:
    """RLIMIT_AS for a JAX process pinned to `n_cores` CPUs (measured: 3 GiB fails at 8 cores, 8 GiB at 32; D6-13)."""
    return int((4 + 0.5 * max(1, n_cores)) * 2**30)


class Role:
    """One running role: its process, uid, private directory and control pipe."""

    def __init__(self, cluster, role: str, *, paths: list, ro: list, rw_extra=(), pass_fds=(), jail: bool = True,
                 cores=None, mem_bytes: int | None = None, fsize: int = 2**30, private: str | None = None,
                 start_timeout: float = 300.0, extra_env: dict | None = None, chroot: str | None = None,
                 disk_budget: int | None = None, max_entries: int = LEARNER_MAX_ENTRIES, slots: int = 0):
        self.cluster, self.role, self.jail = cluster, role, bool(jail)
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
            for i in range(int(slots)):  # the only files a learner can write (C6-ISO-3); the jail chowns them
                fd = os.open(os.path.join(self.work, f"slot-{i:02d}"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.close(fd)
            cores = sorted(cores if cores is not None else os.sched_getaffinity(0))
            env = role_env(inner, extra_env)
            py = os.path.realpath(sys.executable)
            argv = [py, "-I", "-S", "-B", "-c", BOOT, json.dumps(list(paths)), inner]
            if self.jail:
                cfg = {"uid": self.uid, "gid": self.uid, "mode": "tool", "ro": sorted(set(ro)),
                       "exec": [py] + fs.loaders(), "rw": [self.work, *rw_extra], "chown": [self.work, *rw_extra],
                       "env": env}
                if chroot:
                    cfg.update(ro=[chroot], exec=[chroot + p for p in [py] + fs.loaders()], chroot=chroot)
                if slots:
                    cfg.update(rw_fixed=True, deny_tmpfile=True, seccomp_deny=list(LEARNER_SECCOMP_DENY))
                self.cfg_path = fs.write_cfg(cfg, cluster.run_dir)
                argv = [sys.executable, "-I", "-S", "-B", JAIL, self.cfg_path] + argv
            self.err_path = os.path.join(cluster.run_dir, f"{role}-{os.path.basename(self.work)}.stderr")
            self._err = open(self.err_path, "wb")
            self.stderr_bytes, self._err_head, self._err_tail = 0, b"", deque()
            self._err_tail_len, self._err_lock = 0, threading.Lock()
            mem = int(mem_bytes or address_space(len(cores)))
            nproc = 4 * len(cores) + 256

            def pre():
                os.setsid()
                os.sched_setaffinity(0, cores)
                resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
                resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
                resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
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

    def kill(self) -> None:
        if self.alive():
            try:
                os.killpg(self.proc.pid, 9)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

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
        fs.release_uid(self.uid)
        self.uid = None
        if self.chroot:
            shutil.rmtree(self.chroot, ignore_errors=True)


class Cluster:
    """The roles of one isolated experiment, started by this (orchestrator) process."""

    def __init__(self, cores=None, jail: bool = True, disk_budget: int = LEARNER_DISK_BUDGET):
        if jail:
            ok, why = fs.available()
            if not ok:
                raise fs.IsolationError(f"the jail cannot be applied here: {why}")
        self.cores = sorted(cores if cores is not None else os.sched_getaffinity(0))
        self.disk_budget = int(disk_budget)
        self.run_dir = tempfile.mkdtemp(prefix="orchestrator-", dir=fs.base())     # 0700 root
        self.roles: list[Role] = []
        self.salt_dir = None
        self._sim_e = None
        self._fds: list = []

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
                 private=self.salt_dir)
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
                 jail=jail, cores=self.cores)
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

    def start_learner(self, code_dirs=(), channels=(), jail: bool = True, cores=None,
                      mem_bytes: int | None = None, disk_budget: int | None = None,
                      slot_bytes: int | None = None) -> Role:
        """A learner process reading only the client package, the allow-listed site-packages and `code_dirs`;
        `channels` are L-channel ends it inherits (their descriptor numbers are what `call(env_fd=...)` takes).
        Jailed, it runs chrooted into its own tree (nothing else exists for it, not even for stat). Its writable
        directory holds LEARNER_SLOTS pre-created files and nothing else can be created there (Landlock without
        create/remove/link rights; seccomp without fallocate, O_TMPFILE, openat2, xattr writes); RLIMIT_FSIZE is
        `disk_budget` / LEARNER_SLOTS, so it can never hold more than `disk_budget` bytes (C6-ISO-3). The
        orchestrator's watchdog still measures it and stops it above the budget (C6-ISO-2)."""
        paths, ro, trees = self.learner_ro(code_dirs, None)
        self._guard("learner", ro, code_dirs)
        chroot = fs.learner_root(fs.learner_root_base(trees=trees)) if jail else None
        budget = int(disk_budget if disk_budget is not None else self.disk_budget)
        try:
            r = Role(self, "learner", paths=paths, ro=ro, pass_fds=tuple(c.fileno() for c in channels), jail=jail,
                     cores=cores if cores is not None else self.cores, mem_bytes=mem_bytes, chroot=chroot,
                     fsize=int(slot_bytes or max(4096, budget // LEARNER_SLOTS)),   # slot_bytes: tests only
                     disk_budget=budget if jail else None,
                     slots=LEARNER_SLOTS)
        except BaseException:
            if chroot:
                shutil.rmtree(chroot, ignore_errors=True)
            raise
        self.roles.append(r)
        return r

    def start_probe(self, role: str, code_dirs=(), jail: bool = True) -> Role:
        """A process with `role`'s identity rules and read set plus `code_dirs` (tests: what that role can reach)."""
        if role == "learner":
            return self.start_learner(code_dirs, jail=jail)
        paths, ro = self.world_ro(None)
        code = [fs.reachable_copy(os.path.realpath(d)) for d in code_dirs]
        self._guard(role, ro + code)
        r = Role(self, f"{role}-probe", paths=paths + code, ro=ro + code, jail=jail, cores=self.cores)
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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
