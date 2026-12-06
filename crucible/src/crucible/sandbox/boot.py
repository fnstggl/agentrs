"""Sandbox bootstrap. Executed as `python -I -S -B boot.py <workdir> <config-json>` by runner.py (as root, with
rlimits already set by the parent). It drops to an unprivileged uid, applies Landlock and seccomp, and then serves
JSON-lines requests on stdin/stdout. User code never sees the real stdout (its prints are captured).

This file must only use the standard library and must not import crucible (it runs before any user code and
must be small and auditable).
"""
import ctypes
import ctypes.util
import io
import json
import os
import sys
import traceback

WORKDIR = sys.argv[1]
CFG = json.loads(sys.argv[2])
PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
PROTO_IN = os.fdopen(os.dup(0), "r", buffering=1)
os.close(0)
os.open("/dev/null", os.O_RDONLY)  # fd 0

libc = ctypes.CDLL(None, use_errno=True)

# ------------------------------------------------------------------ 1. drop privileges
if os.getuid() == 0:
    os.setgroups([])
    os.setgid(CFG["gid"])
    os.setuid(CFG["uid"])
if os.getuid() == 0 and not CFG.get("allow_root"):
    raise SystemExit("sandbox: refusing to run user code as root")

PR_SET_NO_NEW_PRIVS = 38
if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
    raise SystemExit("sandbox: prctl(NO_NEW_PRIVS) failed")
# Changing uid made the process non-dumpable (fs.suid_dumpable = 2): its /proc entries then belong to root and only
# CAP_SYS_PTRACE (which root lacks in this container) may read its descriptors - the parent could not see files the
# program unlinked while keeping them open (2x the disk quota held unseen; wave-3b verifier). Dumpable again, the
# parent reads them under this uid (metering.held_bytes). Nothing sandboxed gains from it: ptrace and
# process_vm_readv are refused below, /proc is outside Landlock's read paths, and RLIMIT_CORE is 0.
PR_SET_DUMPABLE = 4
if libc.prctl(PR_SET_DUMPABLE, 1, 0, 0, 0) != 0:
    raise SystemExit("sandbox: prctl(DUMPABLE) failed")

# ------------------------------------------------------------------ 2. landlock (filesystem + TCP)
LL_CREATE, LL_ADD, LL_RESTRICT = 444, 445, 446
FS_EXEC, FS_WRITE, FS_READ, FS_READDIR = 1, 2, 4, 8
FS_ALL_ABI1 = (1 << 13) - 1
FS_REFER, FS_TRUNCATE = 1 << 13, 1 << 14
NET_BIND, NET_CONNECT = 1, 2


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def landlock() -> int:
    abi = libc.syscall(LL_CREATE, None, 0, 1)
    if abi < 1:
        if CFG.get("require_landlock", True):
            raise SystemExit("sandbox: Landlock unavailable")
        return 0
    fs = FS_ALL_ABI1 | (FS_REFER if abi >= 2 else 0) | (FS_TRUNCATE if abi >= 3 else 0)
    net = (NET_BIND | NET_CONNECT) if abi >= 4 else 0
    attr = RulesetAttr(fs, net)
    size = ctypes.sizeof(RulesetAttr) if abi >= 4 else 8
    rfd = libc.syscall(LL_CREATE, ctypes.byref(attr), size, 0)
    if rfd < 0:
        raise SystemExit(f"sandbox: landlock_create_ruleset failed errno={ctypes.get_errno()}")
    file_bits = FS_EXEC | FS_WRITE | FS_READ | (FS_TRUNCATE if abi >= 3 else 0)

    def allow(path: str, access: int) -> None:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                access &= file_bits
            pb = PathBeneath(access & fs, fd)
            if libc.syscall(LL_ADD, rfd, 1, ctypes.byref(pb), 0) != 0:
                raise SystemExit(f"sandbox: landlock_add_rule({path}) errno={ctypes.get_errno()}")
        finally:
            os.close(fd)

    ro = FS_EXEC | FS_READ | FS_READDIR
    for p in CFG["read_paths"]:
        allow(p, ro)
    rw = fs & ~(1 << 6) & ~(1 << 11)  # everything except creating char/block devices
    allow(WORKDIR, rw)
    allow("/dev/null", FS_READ | FS_WRITE)
    allow("/dev/urandom", FS_READ)
    if libc.syscall(LL_RESTRICT, rfd, 0) != 0:
        raise SystemExit(f"sandbox: landlock_restrict_self errno={ctypes.get_errno()}")
    os.close(rfd)
    return abi


LANDLOCK_ABI = landlock()

# ------------------------------------------------------------------ 3. seccomp (no sockets, no exec, no kernel attack surface)
DENY = ["socket", "socketpair", "connect", "bind", "listen", "accept", "accept4", "execve", "execveat", "ptrace",
        "process_vm_readv", "process_vm_writev", "mount", "umount2", "pivot_root", "chroot", "unshare", "setns",
        "keyctl", "add_key", "request_key", "bpf", "perf_event_open", "userfaultfd", "io_uring_setup",
        "io_uring_enter", "io_uring_register", "kexec_load", "kexec_file_load", "init_module", "finit_module",
        "delete_module", "reboot", "swapon", "swapoff", "sethostname", "setdomainname", "acct", "quotactl",
        "name_to_handle_at", "open_by_handle_at", "setuid", "setgid", "setreuid", "setregid", "setresuid",
        "setresgid", "setgroups", "personality",
        # handles on other processes (every sandbox worker runs under the same unprivileged uid, so the kernel's
        # own permission checks would let one tenant's code act on another tenant's worker)
        "pidfd_open", "pidfd_send_signal", "pidfd_getfd", "kcmp", "process_madvise", "process_mrelease",
        # kernel objects named by a key, not a path (Landlock on this kernel does not mediate them), that outlive the
        # program: System V IPC and POSIX message queues were a channel between worlds' programs (any mode bits the
        # creator chooses) and a store outside the world (wave-3b review, probe
        # v5.crossworld.kernel_ipc_does_not_cross_worlds)
        "shmget", "shmat", "shmdt", "shmctl", "msgget", "msgsnd", "msgrcv", "msgctl", "semget", "semop",
        "semtimedop", "semctl", "mq_open", "mq_unlink", "mq_timedsend", "mq_timedreceive", "mq_notify",
        "mq_getsetattr",
        # file watches need only read access, and every tenant reads the standard library: a long-lived service
        # worker's inotify queue received the opens of another world's program (16 bits crossed; same review, probe
        # v5.crossworld.file_watches_do_not_cross_worlds)
        "inotify_init", "inotify_init1", "inotify_add_watch", "inotify_rm_watch", "fanotify_init", "fanotify_mark",
        # anonymous shared memory files: their pages are not mapped, so RLIMIT_AS does not count them - 640 MiB
        # written under a 256 MiB address-space cap (same review; escape matrix memfd_beyond_the_memory_cap)
        "memfd_create", "memfd_secret",
        # capget names a target process in a user-space header: an existence oracle for any pid (repair pass)
        "capget",
        # futex2 requeue takes its flags in a user-space array (cannot be checked here; glibc does not use it)
        "futex_requeue",
        # page-cache residency of any readable file (Linux 6.5+): every tenant reads the standard library, so one
        # tenant's reads would be another's oracle. This container's own filter already refuses it; refused here
        # too so that the sandbox does not depend on the host's container profile (repair pass)
        "cachestat"]
# Syscalls that name a target process: allowed only when the target is this process itself. (syscall, index of
# the argument that names the target, value it must have: "pid" = our own pid, 0 = "the calling process"; several
# entries for one syscall must all hold). The READ side counts as much as the write side: a process may set its own
# scheduling attributes (nice, policy, I/O priority), and any process could read them on any other pid - a service
# in one world wrote 3 bits per request into its I/O priority level and a program in another world (another tenant
# uid) read the 16-bit secret exactly in 12 s; the same reads answered whether a pid exists (wave-3b verifier,
# probe v5.crossworld.scheduling_attributes_do_not_cross_worlds). PRIO_PROCESS / IOPRIO_WHO_PROCESS only: "0" for
# a process group or a user would still reach other processes.
SELF_ONLY = [("kill", 0, "pid"), ("tkill", 0, "pid"), ("tgkill", 0, "pid"), ("rt_sigqueueinfo", 0, "pid"),
             ("rt_tgsigqueueinfo", 0, "pid"), ("prlimit64", 0, 0), ("sched_setaffinity", 0, 0),
             ("sched_setscheduler", 0, 0), ("sched_setparam", 0, 0), ("sched_setattr", 0, 0), ("setpriority", 1, 0),
             ("setpriority", 0, 0), ("ioprio_set", 1, 0), ("ioprio_set", 0, 1), ("migrate_pages", 0, 0),
             ("move_pages", 0, 0),
             ("getpriority", 1, 0), ("getpriority", 0, 0), ("ioprio_get", 1, 0), ("ioprio_get", 0, 1),
             ("sched_getscheduler", 0, 0), ("sched_getparam", 0, 0), ("sched_getattr", 0, 0),
             ("sched_getaffinity", 0, 0), ("sched_rr_get_interval", 0, 0), ("getpgid", 0, 0), ("getsid", 0, 0),
             ("setpgid", 0, 0), ("get_robust_list", 0, 0)]
# fcntl commands that make the kernel deliver SIGIO/SIGURG for a descriptor to an arbitrary process, and directory
# notifications (F_NOTIFY, "dnotify": the older form of inotify; it needs only read access to a directory and
# signals the watcher when ANY process reads a file there - all 8 bits of a secret crossed between two worlds
# through standard-library package directories; wave-3b verifier, v5.crossworld.directory_notifications_...)
FCNTL_DENY = [8, 10, 15, 1026]   # F_SETOWN, F_SETSIG, F_SETOWN_EX, F_NOTIFY
# Shared futexes. A futex without FUTEX_PRIVATE_FLAG on a page of a file mapping is keyed by the FILE (inode and
# offset), not by the process: every process maps the same libc, so a wait in one world's program on a word of
# libc's code is woken by another world's program (repair pass, probe v5.crossworld.shared_futexes_do_not_cross_
# worlds). Waiting stays allowed (pthread_join waits on a shared futex that only the kernel wakes); the operations
# that wake or requeue another process's waiters are refused unless they are process-private. (futex op & 127.)
FUTEX_SHARED_WAKE_DENY = [1, 3, 4, 5, 7, 10, 12]  # WAKE, REQUEUE, CMP_REQUEUE, WAKE_OP, UNLOCK_PI, WAKE_BITSET, CMP_REQUEUE_PI
FUTEX2_PRIVATE = 128
# CPU clocks of other processes: clock_gettime on MAKE_PROCESS_CPUCLOCK(pid) needs no permission at all, so any
# process could read any other process's CPU time (a channel: the writer burns CPU or idles per time slot) and test
# whether a pid exists (repair pass, probe v5.crossworld.cpu_clocks_do_not_cross_worlds). Process clocks named by a
# pid (negative clock ids with the per-thread bit clear) are refused with EINVAL ("no such clock"); the process's
# own CPU clock (CLOCK_PROCESS_CPUTIME_ID) and its own threads' clocks (the kernel checks the thread group) stay.
CPU_CLOCK_CALLS = [("clock_gettime", 0), ("clock_getres", 0), ("clock_nanosleep", 0), ("timer_create", 0),
                   ("clock_settime", 0), ("clock_adjtime", 0)]
# Advisory locks. A program's own files live in its private working directory (no other process can open them), so
# every file a lock could be shared on is a system file every tenant reads (the standard library, numpy) or
# /dev/null - a lock there is visible only to OTHER tenants: 16 bits crossed between two worlds through flock() on
# standard-library files (wave-3b review, probe v5.crossworld.file_locks_do_not_cross_worlds). Taking a lock
# therefore succeeds without effect (it could only ever exclude other tenants). Lock queries (F_GETLK) stay real:
# since no sandboxed process holds a lock any more they report no other tenant's lock, and sqlite3 needs them (its
# WAL mode fails with "disk I/O error" when F_GETLK is refused).
LOCK_NOOP_FCNTL = [6, 7, 37, 38]   # F_SETLK, F_SETLKW, F_OFD_SETLK, F_OFD_SETLKW
LOCK_DENY_FCNTL: list = []


# x86_64 numbers of syscalls an older libseccomp may not know by name
_NR_FALLBACK = {"futex_wake": 454, "futex_wait": 455, "futex_requeue": 456, "futex_waitv": 449, "cachestat": 451}
# preadv2/pwritev2 with RWF_NOWAIT answer whether a file's pages are cached (EAGAIN): a page-cache residency oracle on
# filesystems that support it (this overlay answers EOPNOTSUPP anyway); refused with that same answer everywhere
RWF_NOWAIT = 0x8


def _nr(sc, name: str) -> int:
    nr = sc.seccomp_syscall_resolve_name(name.encode())
    return _NR_FALLBACK.get(name, -1) if nr < 0 else nr


def rule_self_only(sc, ctx, action, ArgCmp, table, me) -> None:
    """Signals, limits and scheduling (read and write): only on ourselves. SCMP_CMP_NE compares the full 64-bit
    argument, so only the exact value passes; a process group (0 or negative for kill), "everyone" (-1) and any
    other pid do not. Several entries for one syscall are separate rules: any one that fails refuses the call."""
    for name, arg, want in table:
        nr = _nr(sc, name)
        if nr < 0:
            continue
        cmp = (ArgCmp * 1)(ArgCmp(arg, 1, me if want == "pid" else want, 0))  # SCMP_CMP_NE
        if sc.seccomp_rule_add_array(ctx, action, nr, 1, cmp) != 0:
            raise SystemExit(f"seccomp self-only rule for {name} failed")


def rule_shared_futex(sc, ctx, action, ArgCmp) -> None:
    """Refuse futex operations that wake or requeue waiters of a shared (file-keyed) futex: (op & 0xFF) == cmd
    without the private bit; and futex2 wake without FUTEX2_PRIVATE."""
    nr = _nr(sc, "futex")
    for cmd in FUTEX_SHARED_WAKE_DENY:
        cmp = (ArgCmp * 1)(ArgCmp(1, 7, 0xFF, cmd))      # SCMP_CMP_MASKED_EQ: (op & 0xff) == cmd (private bit clear)
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, action, nr, 1, cmp) != 0:
            raise SystemExit("seccomp futex rule failed")
    nr = _nr(sc, "futex_wake")
    cmp = (ArgCmp * 1)(ArgCmp(3, 7, FUTEX2_PRIVATE, 0))  # futex_wake(uaddr, mask, nr, flags): flags & PRIVATE == 0
    if nr >= 0 and sc.seccomp_rule_add_array(ctx, action, nr, 1, cmp) != 0:
        raise SystemExit("seccomp futex_wake rule failed")


def rule_cpu_clocks(sc, ctx, ArgCmp) -> None:
    """Refuse clock ids that name another process's CPU clock: (clockid & 0x80000004) == 0x80000000 (negative,
    per-process). Only the low 32 bits are compared, whatever the caller left in the upper half of the register."""
    einval = 0x00050000 | 22
    for name, arg in CPU_CLOCK_CALLS:
        nr = _nr(sc, name)
        cmp = (ArgCmp * 1)(ArgCmp(arg, 7, 0x80000004, 0x80000000))
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, einval, nr, 1, cmp) != 0:
            raise SystemExit(f"seccomp cpu-clock rule for {name} failed")


def seccomp() -> bool:
    path = ctypes.util.find_library("seccomp") or "libseccomp.so.2"
    try:
        sc = ctypes.CDLL(path)
    except OSError:
        if CFG.get("require_seccomp", True):
            raise SystemExit("sandbox: libseccomp unavailable")
        return False
    sc.seccomp_init.restype = ctypes.c_void_p
    sc.seccomp_init.argtypes = [ctypes.c_uint32]
    sc.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sc.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sc.seccomp_load.argtypes = [ctypes.c_void_p]
    ctx = sc.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise SystemExit("sandbox: seccomp_init failed")
    errno_eperm = 0x00050000 | 1  # SCMP_ACT_ERRNO(EPERM)
    errno_enosys = 0x00050000 | 38  # SCMP_ACT_ERRNO(ENOSYS): glibc then falls back from clone3 to clone
    for name in DENY + ["fork", "vfork"]:
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        if nr < 0:
            continue
        if sc.seccomp_rule_add(ctx, errno_eperm, nr, 0) != 0:
            raise SystemExit(f"sandbox: seccomp_rule_add({name}) failed")
    nr = sc.seccomp_syscall_resolve_name(b"clone3")
    if nr >= 0 and sc.seccomp_rule_add(ctx, errno_enosys, nr, 0) != 0:
        raise SystemExit("sandbox: seccomp_rule_add(clone3) failed")

    class ArgCmp(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("datum_a", ctypes.c_uint64),
                    ("datum_b", ctypes.c_uint64)]
    sc.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                                          ctypes.POINTER(ArgCmp)]
    clone_thread = 0x00010000
    cmp = (ArgCmp * 1)(ArgCmp(0, 7, clone_thread, 0))  # SCMP_CMP_MASKED_EQ: (flags & CLONE_THREAD) == 0
    nr = sc.seccomp_syscall_resolve_name(b"clone")
    if sc.seccomp_rule_add_array(ctx, errno_eperm, nr, 1, cmp) != 0:
        raise SystemExit("sandbox: seccomp clone rule failed")
    rule_self_only(sc, ctx, errno_eperm, ArgCmp, SELF_ONLY, os.getpid())
    for name in ("preadv2", "pwritev2"):
        nr = _nr(sc, name)
        cmp = (ArgCmp * 1)(ArgCmp(5, 7, RWF_NOWAIT, RWF_NOWAIT))   # (flags & RWF_NOWAIT) == RWF_NOWAIT
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, 0x00050000 | 95, nr, 1, cmp) != 0:
            raise SystemExit(f"sandbox: seccomp {name} rule failed")
    rule_shared_futex(sc, ctx, errno_eperm, ArgCmp)
    rule_cpu_clocks(sc, ctx, ArgCmp)
    nr = sc.seccomp_syscall_resolve_name(b"fcntl")
    for cmd, action in [(c, errno_eperm) for c in FCNTL_DENY + LOCK_DENY_FCNTL] + \
            [(c, 0x00050000) for c in LOCK_NOOP_FCNTL]:          # SCMP_ACT_ERRNO(0): returns 0, does nothing
        cmp = (ArgCmp * 1)(ArgCmp(1, 4, cmd, 0))  # SCMP_CMP_EQ
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, action, nr, 1, cmp) != 0:
            raise SystemExit("sandbox: seccomp fcntl rule failed")
    nr = sc.seccomp_syscall_resolve_name(b"flock")
    if nr >= 0 and sc.seccomp_rule_add(ctx, 0x00050000, nr, 0) != 0:   # flock: succeeds without effect (above)
        raise SystemExit("sandbox: seccomp flock rule failed")
    if sc.seccomp_load(ctx) != 0:
        raise SystemExit("sandbox: seccomp_load failed")
    return True


SECCOMP = seccomp()

# ------------------------------------------------------------------ 4. environment for user code
os.chdir(WORKDIR)
# Trusted modules the parent found named in the program's files (stdlib, approved packages): imported now, before the
# first job and with the working directory NOT on the path (nothing of the program runs here), so their import cost
# is not the program's work. Everything the program does at import time beyond them is measured and billed (D-20).
sys.path[:] = list(CFG.get("sys_path", []))
for _m in CFG.get("preload", [])[:32]:
    try:
        __import__(_m)
    except Exception:  # noqa: BLE001 - a module unavailable here is imported (and fails) in the program's own time
        pass
sys.path[:] = [WORKDIR] + list(CFG.get("sys_path", []))
sys.dont_write_bytecode = True
_rpc_id = 0


def _send(msg: dict) -> None:
    PROTO_OUT.write(json.dumps(msg, separators=(",", ":"), allow_nan=False) + "\n")
    PROTO_OUT.flush()


def _recv() -> dict:
    line = PROTO_IN.readline()
    if not line:
        raise SystemExit(0)
    return json.loads(line)


class WorldError(Exception):
    def __init__(self, err: dict):
        super().__init__(err.get("message", "error"))
        self.code = err.get("code")
        self.error = err


def call(tool: str, **args):
    """Call a Crucible tool as this program's principal (brokered and authorised by the kernel)."""
    global _rpc_id
    _rpc_id += 1
    _send({"op": "rpc", "id": _rpc_id, "tool": tool, "args": args})
    while True:
        m = _recv()
        if m.get("op") == "rpc_result" and m.get("id") == _rpc_id:
            if m["ok"]:
                return m["result"]
            raise WorldError(m["error"])


sdk = type(sys)("crucible_sdk")
sdk.call = call
sdk.WorldError = WorldError
sdk.__doc__ = "In-sandbox SDK: call(tool, **args) reaches the synthetic internet through the kernel broker."
sys.modules["crucible_sdk"] = sdk


def _resolve(spec: str):
    mod_name, _, fn_name = spec.partition(":")
    if mod_name.endswith(".py"):
        mod_name = mod_name[:-3]
    mod_name = mod_name.replace("/", ".")
    mod = __import__(mod_name, fromlist=["_"])
    return getattr(mod, fn_name) if fn_name else mod


# D-20: this process reports only what the program produced (result, error, captured output). Work accounting -
# CPU, wall time, memory, threads, disk - is measured by the parent from outside (crucible.sandbox.metering); nothing
# here counts or times anything, because the program can rewrite everything in this address space.
def _capture_err(e: BaseException) -> dict:
    tb = traceback.format_exc(limit=6)
    return {"type": type(e).__name__, "message": str(e)[:2000], "traceback": tb[-4000:]}


def _load(msg: dict) -> dict:
    """Import the program a later job calls (its module-level code runs here, measured by the parent as load)."""
    buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buf
    try:
        _resolve(msg["target"])
        return {"ok": True, "error": None}
    except BaseException as e:  # noqa: BLE001 - the job that follows reports the failure again
        if CFG.get("v4_count_lines"):   # 4.0 historical baseline (D-82): 4.0 had no load request; a traceback here
            # would leave linecache entries that change what the next counted traceback costs (a fresh worker's
            # failed import counted 25 lines fewer than c07098b's)
            return {"ok": False, "error": {"type": type(e).__name__, "message": str(e)[:2000]}}
        return {"ok": False, "error": _capture_err(e)}
    finally:
        sys.stdout, sys.stderr = old_out, old_err


# --- Crucible 4.0 historical cost model (DECISION_LOG D-82; minimal edit by workstream P in workstream O's module) ---
# Only when the parent world host was explicitly started as the Crucible 4.0 historical baseline
# (CRUCIBLE_HISTORICAL_BASELINE=4.0) and the world uses the deterministic cost model: 4.0's executed-line count, made
# here exactly as 4.0 made it (sys.monitoring LINE events, import shims so loading code is never counted). The
# program can tamper with a count made in its own process - that is the 4.0 behaviour D-20 retired; it exists only
# to reproduce 4.0 results and tests unchanged, never in a 5.0 world.
_V4_LINES = [0]
_V4_MON = [None]
_V4_IMPORTING = [0]
if CFG.get("v4_count_lines"):
    import builtins as _v4_builtins
    import importlib as _v4_importlib
    _V4_REAL_IMPORT, _V4_REAL_IMPORT_MODULE = _v4_builtins.__import__, _v4_importlib.import_module

    def _v4_quiet_import(name, globals=None, locals=None, fromlist=(), level=0):
        _V4_IMPORTING[0] += 1
        try:
            return _V4_REAL_IMPORT(name, globals, locals, fromlist, level)
        finally:
            _V4_IMPORTING[0] -= 1

    def _v4_quiet_import_module(name, package=None):
        _V4_IMPORTING[0] += 1
        try:
            return _V4_REAL_IMPORT_MODULE(name, package)
        finally:
            _V4_IMPORTING[0] -= 1
    _v4_builtins.__import__ = _v4_quiet_import
    _v4_importlib.import_module = _v4_quiet_import_module
    _V4_SHIMS = (_v4_quiet_import.__code__, _v4_quiet_import_module.__code__)

    def _v4_on_line(code, line):
        if code in _V4_SHIMS:
            return sys.monitoring.DISABLE
        if not _V4_IMPORTING[0]:
            _V4_LINES[0] += 1


def _v4_count_on() -> None:
    mon = sys.monitoring
    if _V4_MON[0] is None:
        mon.use_tool_id(4, "crucible-work")
        mon.register_callback(4, mon.events.LINE, _v4_on_line)
        _V4_MON[0] = mon
    _V4_LINES[0] = 0
    mon.set_events(4, mon.events.LINE)


def _v4_count_off() -> int:
    _V4_MON[0].set_events(4, 0)
    return _V4_LINES[0]


def _run_v4(job: dict) -> dict:
    """Crucible 4.0's `_run` (c07098b), line for line in the counted region: the executed-line count bills every line
    run between switching counting on and off - this function's own lines included - so the statements there are
    4.0's, in 4.0's order, or 4.0's counts would not reproduce (D-82). The child reports no timings (D-20)."""
    out_cap = int(CFG.get("out_bytes", 65536))
    buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buf
    if job.get("kind", "call") == "call":
        # load the program before counting starts (and drop what it prints while loading): the first request a
        # fresh worker serves then costs, and records, exactly what every later request does
        sys.stdout = sys.stderr = io.StringIO()
        try:
            _resolve(job["target"])
        except BaseException:  # noqa: BLE001 - the counted run below reports the failure
            pass
        sys.stdout = sys.stderr = buf
    _v4_count_on()
    try:
        kind = job.get("kind", "call")
        if kind == "call":
            fn = _resolve(job["target"])
            result = fn(job.get("args"), job.get("caller")) if job.get("two_args", True) else fn(job.get("args"))
        elif kind == "import":
            __import__(job["target"], fromlist=["_"])
            result = {"imported": job["target"]}
        elif kind == "tests":
            result = _run_tests(job.get("pattern", "tests"))
        else:
            raise ValueError(f"unknown job kind {kind}")
        json.dumps(result)                       # 4.0's call (its default encoder: 4.0's line count)
        ok, err = True, None
    except SystemExit as e:
        ok, result, err = False, None, {"type": "SystemExit", "message": str(e)}
    except BaseException as e:  # noqa: BLE001 - user code may raise anything
        ok, result = False, None
        tb = traceback.format_exc(limit=6)
        err = {"type": type(e).__name__, "message": str(e)[:2000], "traceback": tb[-4000:]}
    finally:
        lines = _v4_count_off()
        sys.stdout, sys.stderr = old_out, old_err
    if ok:                                       # after counting: the v5 protocol carries JSON-native results only
        try:
            json.dumps(result, allow_nan=False)
        except ValueError as e:
            ok, result, err = False, None, {"type": "ValueError", "message": str(e)[:2000]}
    return {"ok": ok, "result": result, "error": err, "stdout": buf.getvalue()[:out_cap], "v4_work_lines": lines}


def _run(job: dict) -> dict:
    if CFG.get("v4_count_lines"):
        return _run_v4(job)              # Crucible 4.0 historical baseline only (D-82)
    out_cap = int(CFG.get("out_bytes", 65536))
    buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buf
    try:
        kind = job.get("kind", "call")
        if kind == "call":
            fn = _resolve(job["target"])
            result = fn(job.get("args"), job.get("caller")) if job.get("two_args", True) else fn(job.get("args"))
        elif kind == "import":
            __import__(job["target"], fromlist=["_"])
            result = {"imported": job["target"]}
        elif kind == "tests":
            result = _run_tests(job.get("pattern", "tests"))
        else:
            raise ValueError(f"unknown job kind {kind}")
        json.dumps(result, allow_nan=False)      # JSON-native results only (no NaN/Infinity)
        ok, err = True, None
    except SystemExit as e:
        ok, result, err = False, None, {"type": "SystemExit", "message": str(e)}
    except BaseException as e:  # noqa: BLE001 - user code may raise anything
        ok, result = False, None
        err = _capture_err(e)
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return {"ok": ok, "result": result, "error": err, "stdout": buf.getvalue()[:out_cap]}


def _run_tests(folder: str) -> dict:
    import importlib
    results = []
    root = os.path.join(WORKDIR, folder)
    files = sorted(f for f in os.listdir(root) if f.startswith("test_") and f.endswith(".py")) if os.path.isdir(root) else []
    for f in files:
        modname = f"{folder}.{f[:-3]}".replace("/", ".")
        try:
            mod = importlib.import_module(modname)
        except BaseException as e:  # noqa: BLE001
            results.append({"test": modname, "ok": False, "error": f"import: {type(e).__name__}: {e}"[:500]})
            continue
        for name in sorted(dir(mod)):
            if name.startswith("test_") and callable(getattr(mod, name)):
                try:
                    getattr(mod, name)()
                    results.append({"test": f"{modname}.{name}", "ok": True})
                except BaseException as e:  # noqa: BLE001
                    results.append({"test": f"{modname}.{name}", "ok": False,
                                    "error": f"{type(e).__name__}: {e}"[:500]})
    return {"passed": sum(r["ok"] for r in results), "failed": sum(not r["ok"] for r in results), "results": results}


def _v4_fixed_filenames(path: str) -> None:
    """4.0 historical baseline only (D-82, wave 3b repair pass): give this file's functions the code filename `path`
    (the working directory: it exists for the sandbox user and cannot be opened as a file). A traceback formatted in
    the counted region runs linecache on every frame's file, and linecache's executed lines depend on whether the
    sandbox user can stat that file: 4.0's boot file always could, a 5.0 tree inside a 0700 directory (every official
    clone: tempfile.mkdtemp) cannot, and every failing request then counted 27 lines more than c07098b (stat fails ->
    lazy loader lookup), which changed 4.0 worlds' bills with the checkout's location. With a stat-able, unreadable
    filename linecache runs exactly 4.0's lines (stat succeeds, open fails) wherever the tree is."""
    def fix(code):
        return code.replace(co_filename=path, co_consts=tuple(fix(c) if isinstance(c, type(fix.__code__)) else c
                                                              for c in code.co_consts))
    me = fix.__code__.co_filename
    for obj in list(globals().values()):
        for fn in ([obj] if isinstance(obj, type(fix)) else
                   [v for v in vars(obj).values() if isinstance(v, type(fix))] if isinstance(obj, type) else []):
            if fn.__code__.co_filename == me:
                fn.__code__ = fix(fn.__code__)


if CFG.get("v4_count_lines"):
    _v4_fixed_filenames(WORKDIR)
    _V4_SHIMS = (_v4_quiet_import.__code__, _v4_quiet_import_module.__code__)

import gc  # noqa: E402

_send({"op": "ready", "landlock_abi": LANDLOCK_ABI, "seccomp": SECCOMP, "uid": os.getuid()})
# The parent bills CPU used between a job's result and the next request as background work (and stops the worker).
# A cyclic garbage collection triggered by a small allocation while waiting would be such work, so automatic
# collection runs only while a job runs: a job's garbage is collected during jobs.
_GC_OFF = gc.enable if CFG.get("v4_count_lines") else gc.disable   # 4.0 historical baseline: 4.0's collector (D-82)
_GC_OFF()
while True:
    msg = _recv()
    if msg.get("op") == "job":
        gc.enable()
        res = _run(msg)
        _GC_OFF()
        res["op"], res["id"] = "done", msg["id"]
        _send(res)
    elif msg.get("op") == "load":
        gc.enable()
        res = _load(msg)
        _GC_OFF()
        res["op"], res["id"] = "loaded", msg["id"]
        _send(res)
    elif msg.get("op") == "exit":
        break
