"""The process jail of every Crucible 6 role (simulator, evaluator, learner): uid change, no_new_privs, Landlock,
seccomp, then exec (ISOLATION_DESIGN.md section 3; D6-13).

Carried over from the Crucible 5 sandbox (crucible/src/crucible/sandbox/jail.py at c6/o-legacy 853c4d456, the jail of
its learner processes, native tools and browser: DEFECTS DEF-O-15..O-33 tables) without functional change; the
launcher `crucible6.iso.launcher` writes the configuration. Executed as
``python -I -S -B jail.py <config.json> <program> [args...]`` (as root, with rlimits set by the caller). Before it
replaces itself with the program it

1. chowns the listed writable directories to the jail uid, then drops to that uid (no supplementary groups) and sets
   ``no_new_privs``;
2. applies Landlock: read-only access to the listed paths, execute access only to the listed binaries (and the
   dynamic loader), read-write access only to the listed private directories, and (ABI >= 4) no TCP bind/connect;
3. applies seccomp (tool mode for every Crucible 6 role): no new sockets (inherited socket pairs keep working), no
   new processes, no ptrace, mount, namespaces, BPF, perf, io_uring, keyrings, uid changes, System V IPC, POSIX
   message queues, inotify/fanotify or memfd; no descriptor ownership (F_SETOWN/F_SETSIG, FIOSETOWN) or directory
   notifications (F_NOTIFY); signals, process limits and scheduling attributes - read as well as written - only on
   the process itself; no shared-futex wakes and no other process's CPU clock; advisory locks are no-ops; no
   preallocation, hint/flag change or reflink through file ioctls (C6-ISO-5); with ``cpu_lock`` (every role the
   Crucible 6 launcher pins) no affinity, scheduling-policy or priority change at all (C6-ISO-6). Command arguments
   of fcntl/ioctl are compared on their low 32 bits, which is what the kernel uses (C6-ISO-7);
4. execs the program. Landlock and seccomp survive the exec.

The configuration is written by the trusted launcher; nothing in it comes from a learner. Standard library only.
"""
import ctypes
import ctypes.util
import json
import os
import sys

CFG = json.load(open(sys.argv[1]))
ARGV = sys.argv[2:]
libc = ctypes.CDLL(None, use_errno=True)
def _traversable(path: str, uid: int, gid: int) -> bool:
    """Whether `uid` (no supplementary groups) may search every directory above `path` (DAC; Landlock comes on top)."""
    d = os.path.dirname(path)
    while True:
        try:
            st = os.stat(d)
        except OSError:
            return False
        if not (st.st_mode & 0o001 or (st.st_uid == uid and st.st_mode & 0o100)
                or (st.st_gid == gid and st.st_mode & 0o010)):
            return False
        if d == "/":
            return True
        d = os.path.dirname(d)


def _relocate(d: str) -> str:
    """A profile directory the jail uid cannot reach (its caller's TMPDIR below a root-only directory, e.g. an agent
    scratchpad of mode 700) is replaced by a fresh one in the jail's own home; stale ones (a day old) are pruned.
    DEFECTS DEF-P-16: the jailed Chromium could not create its profile and every browser test failed there."""
    import shutil
    import time as _t
    home = CFG.get("env", {}).get("HOME") or os.path.dirname(sys.argv[1])
    base = os.path.join(home, "profiles")
    os.makedirs(base, mode=0o700, exist_ok=True)
    for x in os.listdir(base):
        p = os.path.join(base, x)
        try:
            if _t.time() - os.stat(p).st_mtime > 86400:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass
    new = os.path.join(base, f"{os.path.basename(d)}-{os.getpid()}")
    os.makedirs(new, mode=0o700, exist_ok=True)
    return new


def _private_home() -> None:
    """A fresh HOME / TMPDIR / XDG directory for this launch instead of the kind's shared home: two concurrent browsers
    of one kind (one uid) - e.g. two worlds' agent browsers - must not share writable state (profiles, caches), which a
    compromised renderer of one could otherwise read or poison for the other (wave 3b review, cross-tenant state).
    Directories of launches whose process is gone are pruned."""
    import secrets
    import shutil
    shared = CFG["env"]["HOME"]
    runs = os.path.join(shared, "runs")
    os.makedirs(runs, mode=0o755, exist_ok=True)
    os.chmod(runs, 0o755)
    for x in os.listdir(runs):
        p = os.path.join(runs, x)
        try:
            pid = int(x.split("-")[1])
            os.kill(pid, 0)
            continue                               # still running
        except (IndexError, ValueError, ProcessLookupError, PermissionError):
            pass
        except OSError:
            continue
        shutil.rmtree(p, ignore_errors=True)
    new = os.path.join(runs, f"run-{os.getpid()}-{secrets.token_hex(4)}")
    os.makedirs(new, mode=0o700)
    for k in ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        if k in CFG["env"]:
            CFG["env"][k] = new
    CFG["rw"] = [p for p in CFG.get("rw", []) if p != shared] + [new]
    CFG["chown"] = [p for p in CFG.get("chown", []) if p != shared] + [new]


if CFG.get("private_home") and CFG.get("env", {}).get("HOME"):
    _private_home()

for _pre in CFG.get("rw_from_argv", []):          # e.g. the profile directory Playwright created for this launch
    for _i, _a in enumerate(ARGV[1:], 1):
        if _a.startswith(_pre):
            _d = os.path.realpath(_a[len(_pre):])
            if os.path.isdir(_d) and _d.startswith(("/tmp/", "/var/tmp/")) and _d.count("/") >= 2:
                if not _traversable(_d, CFG["uid"], CFG["gid"]):
                    _d = _relocate(_d)
                    ARGV[_i] = _pre + _d
                CFG.setdefault("rw", []).append(_d)
                CFG.setdefault("chown", []).append(_d)
ARGV += CFG.get("append_args", [])

# ------------------------------------------------------------------ 0. writable directories belong to the jail
for d in CFG.get("chown", []):
    for root, dirs, files in os.walk(d):
        for x in dirs + files:
            try:
                os.lchown(os.path.join(root, x), CFG["uid"], CFG["gid"])
            except OSError:
                pass
    os.chown(d, CFG["uid"], CFG["gid"])

# ------------------------------------------------------------------ 2. landlock
LL_CREATE, LL_ADD, LL_RESTRICT = 444, 445, 446
FS_EXEC, FS_WRITE, FS_READ, FS_READDIR = 1, 2, 4, 8
FS_ALL_ABI1 = (1 << 13) - 1
FS_REFER, FS_TRUNCATE = 1 << 13, 1 << 14


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class NetPort(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


def landlock() -> int:
    abi = libc.syscall(LL_CREATE, None, 0, 1)
    if abi < 1:
        raise SystemExit("jail: Landlock unavailable")
    fs = FS_ALL_ABI1 | (FS_REFER if abi >= 2 else 0) | (FS_TRUNCATE if abi >= 3 else 0)
    net = 3 if abi >= 4 else 0                     # TCP bind + connect handled, nothing allowed
    attr = RulesetAttr(fs, net)
    size = ctypes.sizeof(RulesetAttr) if abi >= 4 else 8
    rfd = libc.syscall(LL_CREATE, ctypes.byref(attr), size, 0)
    if rfd < 0:
        raise SystemExit(f"jail: landlock_create_ruleset errno={ctypes.get_errno()}")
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
                raise SystemExit(f"jail: landlock_add_rule({path}) errno={ctypes.get_errno()}")
        finally:
            os.close(fd)

    for p in CFG.get("ro", []):
        allow(p, FS_READ | FS_READDIR)
    for p in CFG.get("exec", []):
        allow(p, FS_EXEC | FS_READ | FS_READDIR)
    rw = fs & ~(1 << 6) & ~(1 << 11)               # everything except creating char/block devices
    if CFG.get("rw_fixed"):
        # Crucible 6 learners (C6-ISO-3): read, write and truncate the files that already exist in the writable
        # directory - nothing else: no file, directory, link, fifo or socket creation, no removal, no rename or link
        # (REFER). With RLIMIT_FSIZE, the space a learner can hold is bounded by construction.
        rw = (FS_READ | FS_WRITE | FS_READDIR | (FS_TRUNCATE if abi >= 3 else 0)) & fs
    for p in CFG.get("rw", []):
        allow(p, rw)
    for p in ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"):
        p = CFG.get("chroot", "") + p                # the role's own device nodes when it runs chrooted
        allow(p, FS_READ | FS_WRITE)
    for port in CFG.get("tcp_connect_ports", []):  # e.g. the world's own web app on loopback; nothing else
        if abi < 4:
            raise SystemExit("jail: per-port TCP rules need Landlock ABI 4")
        np_ = NetPort(2, int(port))                # LANDLOCK_ACCESS_NET_CONNECT_TCP
        if libc.syscall(LL_ADD, rfd, 2, ctypes.byref(np_), 0) != 0:   # LANDLOCK_RULE_NET_PORT
            raise SystemExit(f"jail: landlock net rule errno={ctypes.get_errno()}")
    return rfd


# the rules are built as root (a private directory may sit below directories the jail uid cannot traverse; the
# rule holds a descriptor, so the jail can use the directory through its working directory afterwards)
_RFD = landlock()
_SECCOMP = ctypes.CDLL(ctypes.util.find_library("seccomp") or "libseccomp.so.2")   # resolved before any restriction

# ------------------------------------------------------------------ 1a. chroot (Crucible 6 learners, C6-ISO-1)
# Landlock (ABI 4) mediates opens but not stat/lstat/readlink/access: a learner could learn the existence, owner,
# size and mtime of any DAC-searchable path it guesses (crucible sources, other roles' directories, /proc/<pid>).
# A learner therefore runs chrooted into a per-instance tree that holds only its read set (crucible6.iso.fs
# `learner_root`): nothing else exists for it. The Landlock rules above were built on the tree's real paths, before
# the chroot, and keep applying to the same objects.
if CFG.get("chroot"):
    os.chroot(CFG["chroot"])
    os.chdir("/")

# ------------------------------------------------------------------ 1b. drop privileges
if os.getuid() == 0:
    os.setgroups([])
    os.setgid(CFG["gid"])
    os.setuid(CFG["uid"])
if os.getuid() == 0:
    raise SystemExit("jail: refusing to run as root")
if libc.prctl(38, 1, 0, 0, 0) != 0:              # PR_SET_NO_NEW_PRIVS
    raise SystemExit("jail: prctl(NO_NEW_PRIVS) failed")
for k, v in CFG.get("env", {}).items():
    os.environ[k] = v

if libc.syscall(LL_RESTRICT, _RFD, 0) != 0:
    raise SystemExit(f"jail: landlock_restrict_self errno={ctypes.get_errno()}")
os.close(_RFD)

# ------------------------------------------------------------------ 3. seccomp
DENY = ["ptrace", "process_vm_readv", "process_vm_writev", "mount", "umount2", "pivot_root", "chroot", "unshare",
        "setns", "keyctl", "add_key", "request_key", "bpf", "perf_event_open", "userfaultfd", "io_uring_setup",
        "io_uring_enter", "io_uring_register", "kexec_load", "kexec_file_load", "init_module", "finit_module",
        "delete_module", "reboot", "swapon", "swapoff", "sethostname", "setdomainname", "acct", "quotactl",
        "name_to_handle_at", "open_by_handle_at", "setuid", "setgid", "setreuid", "setregid", "setresuid",
        "setresgid", "setgroups", "personality", "pidfd_getfd", "kcmp", "process_madvise", "process_mrelease",
        "mount_setattr", "fsopen", "fsmount", "fspick", "move_mount", "open_tree",
        # System V IPC and POSIX message queues: kernel objects named by a key (not mediated by Landlock on this
        # kernel) that outlive the process - a store carried from one jailed learner process to the next and a
        # channel between processes of one uid (wave-3b review, v5.sandbox.hosted_learners_cannot_reach_each_other)
        "shmget", "shmat", "shmdt", "shmctl", "msgget", "msgsnd", "msgrcv", "msgctl", "semget", "semop",
        "semtimedop", "semctl", "mq_open", "mq_unlink", "mq_timedsend", "mq_timedreceive", "mq_notify",
        "mq_getsetattr"]
# descriptor ownership: the kernel signals the owner of a descriptor on I/O (SIGIO, or any signal chosen with
# F_SETSIG - SIGKILL included) after only a same-uid check, and F_SETOWN's ESRCH answers whether a pid exists. A
# jailed learner killed another learner process of its uid this way (same review). Refused in every mode.
# F_NOTIFY (dnotify) signals the watcher when any process reads a file in a directory it may read: 7 of 8 bits
# crossed between two jailed learner processes through standard-library package directories (wave-3b verifier).
FCNTL_DENY = [8, 10, 15, 1026]       # F_SETOWN, F_SETSIG, F_SETOWN_EX, F_NOTIFY
IOCTL_DENY = [0x8901, 0x8902]        # FIOSETOWN, SIOCSPGRP (sockets)
# What no role may do to a file through ioctl (C6-ISO-5; values from crucible6.iso.slots.DENY_IOCTLS, which the
# tests compare with this list):
# - FSSETXATTR / SETFLAGS: clear the extent-size hint of a learner's slot;
# - RESVSP / UNRESVSP (and the 64-bit forms) and ZERO_RANGE: fallocate behind an ioctl. It ignores RLIMIT_FSIZE, and
#   a jailed learner reserved 8 MiB in a 1 MiB slot this way;
# - FICLONE / FICLONERANGE / FIDEDUPERANGE: shared extents, whose copy-on-write allocates outside the slot's map.
FS_IOCTL_DENY = [0x401C5820, 0x40086602, 0x40046602, 0x40305828, 0x40305829, 0x4030582A, 0x4030582B, 0x40305839,
                 0x40049409, 0x4020940D, 0xC0189436]
# Roles pinned by the orchestrator (C6-ISO-6): affinity, scheduling policy and priority are refused for every pid.
# Before this, the self-only table let a jailed learner re-pin itself to any CPU of the container.
CPU_LOCK_DENY = ["sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr", "setpriority"]
# Advisory locks in tool mode (learner processes, FFmpeg, SoX): the only files a jailed tool shares with another
# process are read-only system files and /dev/null, where a lock is a channel between processes (flock() carried 16
# bits between two worlds' programs in the sandbox; same review). Taking a lock succeeds without effect; queries
# stay real (no jailed tool holds a lock, so they report none; sqlite3 needs them). (The browser keeps real locks:
# its profile databases lock their own private files.)
LOCK_NOOP_FCNTL = [6, 7, 37, 38]     # F_SETLK, F_SETLKW, F_OFD_SETLK, F_OFD_SETLKW
LOCK_DENY_FCNTL: list = []
TOOL_DENY = ["socket", "socketpair", "connect", "bind", "listen", "accept", "accept4", "fork", "vfork",
             "pidfd_open", "pidfd_send_signal",
             # file watches on shared read-only files observe other processes' opens (a channel between worlds in
             # the sandbox; wave-3b review). Tools and learner processes do not need them; the browser keeps them.
             "inotify_init", "inotify_init1", "inotify_add_watch", "inotify_rm_watch", "fanotify_init",
             "fanotify_mark",
             # memfd pages are not counted by RLIMIT_AS: a learner process could hold NOFILE x FSIZE (64 GiB) of
             # memory outside its cap (same review). The browser keeps memfd (its own shared memory).
             "memfd_create", "memfd_secret",
             # pid existence oracle through a user-space header; futex2 requeue (flags in a user array)
             "capget", "futex_requeue",
             # page-cache residency of any readable file (see boot.py)
             "cachestat"]
# Tool mode: every syscall that names a target process, for reading as well as writing, only on the tool itself
# ("pid": its own pid; 0: "the calling process"; several entries for one syscall must all hold). Two jailed learner
# processes with distinct uids passed a 16-bit secret through scheduling attributes (each may set its own nice,
# policy and I/O priority; getpriority / sched_getscheduler / ioprio_get read them on any pid, and their ESRCH told
# which pids exist), and two learner processes whose instance uids collide could set each other's RLIMIT_CPU and
# nice value (prlimit64 and setpriority were unrestricted here; wave-3b verifier). Same table as the sandbox's.
SELF_ONLY = [("kill", 0, "pid"), ("tkill", 0, "pid"), ("tgkill", 0, "pid"), ("rt_sigqueueinfo", 0, "pid"),
             ("rt_tgsigqueueinfo", 0, "pid"), ("prlimit64", 0, 0), ("sched_setaffinity", 0, 0),
             ("sched_setscheduler", 0, 0), ("sched_setparam", 0, 0), ("sched_setattr", 0, 0), ("setpriority", 1, 0),
             ("setpriority", 0, 0), ("ioprio_set", 1, 0), ("ioprio_set", 0, 1), ("migrate_pages", 0, 0),
             ("move_pages", 0, 0), ("getpriority", 1, 0), ("getpriority", 0, 0), ("ioprio_get", 1, 0),
             ("ioprio_get", 0, 1), ("sched_getscheduler", 0, 0), ("sched_getparam", 0, 0), ("sched_getattr", 0, 0),
             ("sched_getaffinity", 0, 0), ("sched_rr_get_interval", 0, 0), ("getpgid", 0, 0), ("getsid", 0, 0),
             ("setpgid", 0, 0), ("get_robust_list", 0, 0)]
# Tool mode: no wake or requeue of a shared (file-keyed) futex - every process maps the same libc, so a futex on a
# word of its code is a channel between any two processes (repair pass); no CPU clock of another process (readable
# without any permission: a channel and a pid oracle). See boot.py for the details.
FUTEX_SHARED_WAKE_DENY = [1, 3, 4, 5, 7, 10, 12]
CPU_CLOCK_CALLS = ["clock_gettime", "clock_getres", "clock_nanosleep", "timer_create", "clock_settime",
                   "clock_adjtime"]
_NR_FALLBACK = {"futex_wake": 454, "futex_wait": 455, "futex_requeue": 456, "futex_waitv": 449, "cachestat": 451}


def seccomp() -> None:
    sc = _SECCOMP
    sc.seccomp_init.restype = ctypes.c_void_p
    sc.seccomp_init.argtypes = [ctypes.c_uint32]
    sc.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sc.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sc.seccomp_load.argtypes = [ctypes.c_void_p]

    class ArgCmp(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int), ("datum_a", ctypes.c_uint64),
                    ("datum_b", ctypes.c_uint64)]
    sc.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                                          ctypes.POINTER(ArgCmp)]
    ctx = sc.seccomp_init(0x7FFF0000)              # allow by default
    eperm = 0x00050000 | 1
    tool = CFG.get("mode", "tool") == "tool"
    def resolve(name: str) -> int:
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        return _NR_FALLBACK.get(name, -1) if nr < 0 else nr
    locked = CPU_LOCK_DENY if CFG.get("cpu_lock") else []
    for name in DENY + (TOOL_DENY if tool else []) + list(CFG.get("seccomp_deny", [])) + locked:
        nr = resolve(name)
        if nr >= 0 and sc.seccomp_rule_add(ctx, eperm, nr, 0) != 0:
            raise SystemExit(f"jail: seccomp_rule_add({name}) failed")
    noop0 = 0x00050000                             # SCMP_ACT_ERRNO(0): returns 0, does nothing
    for name in CFG.get("seccomp_noop", []):       # advisory calls made no-ops (C4': fadvise cannot evict shared pages)
        nr = resolve(name)
        if nr >= 0 and sc.seccomp_rule_add(ctx, noop0, nr, 0) != 0:
            raise SystemExit(f"jail: seccomp no-op rule for {name} failed")
    nr = resolve("madvise")
    for advice in CFG.get("madvise_noop", []):     # MADV_COLD / MADV_PAGEOUT: page out shared file pages
        cmp = (ArgCmp * 1)(ArgCmp(2, 7, 0xFFFFFFFF, int(advice)))
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, noop0, nr, 1, cmp) != 0:
            raise SystemExit(f"jail: seccomp madvise rule {advice} failed")
    if CFG.get("deny_tmpfile"):
        # O_TMPFILE creates an unnamed file in a directory (a file the directory listing never shows): refused in
        # open/openat (openat2 takes its flags in a structure seccomp cannot read, so it is denied outright)
        for name, arg in (("open", 1), ("openat", 2)):
            nr = resolve(name)
            cmp = (ArgCmp * 1)(ArgCmp(arg, 7, 0o20000000, 0o20000000))     # (flags & __O_TMPFILE) == __O_TMPFILE
            if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
                raise SystemExit(f"jail: seccomp O_TMPFILE rule for {name} failed")
    noop = 0x00050000                                  # SCMP_ACT_ERRNO(0): returns 0, does nothing
    rules = [("fcntl", c, eperm) for c in FCNTL_DENY] + [("ioctl", c, eperm) for c in IOCTL_DENY + FS_IOCTL_DENY]
    if tool:
        rules += [("fcntl", c, eperm) for c in LOCK_DENY_FCNTL] + [("fcntl", c, noop) for c in LOCK_NOOP_FCNTL]
    for name, c, action in rules:
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        # the kernel takes the command as a 32-bit unsigned int; seccomp sees the whole 64-bit register. Compare
        # the low 32 bits only: with a full-width compare, a command with any high bit set passed every rule here
        # and the kernel then ran it (fcntl F_SETOWN went through a jailed learner's filter that way; C6-ISO-7).
        cmp = (ArgCmp * 1)(ArgCmp(1, 7, 0xFFFFFFFF, c))  # SCMP_CMP_MASKED_EQ: (cmd & 0xffffffff) == c
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, action, nr, 1, cmp) != 0:
            raise SystemExit(f"jail: seccomp {name} rule {c:#x} failed")
    if tool:
        nr = sc.seccomp_syscall_resolve_name(b"flock")
        if nr >= 0 and sc.seccomp_rule_add(ctx, noop, nr, 0) != 0:
            raise SystemExit("jail: seccomp flock rule failed")
    if tool:
        cmp = (ArgCmp * 1)(ArgCmp(0, 7, 0x00010000, 0))   # clone without CLONE_THREAD: no new processes
        nr = sc.seccomp_syscall_resolve_name(b"clone")
        if sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
            raise SystemExit("jail: seccomp clone rule failed")
        nr = sc.seccomp_syscall_resolve_name(b"clone3")
        if nr >= 0 and sc.seccomp_rule_add(ctx, 0x00050000 | 38, nr, 0) != 0:
            raise SystemExit("jail: seccomp clone3 rule failed")
        me = os.getpid()                           # exec keeps the pid: signals only to the tool itself
        for name, arg, want in SELF_ONLY:
            if name in locked:                     # refused outright above
                continue
            nr = resolve(name)
            cmp = (ArgCmp * 1)(ArgCmp(arg, 1, me if want == "pid" else want, 0))  # SCMP_CMP_NE
            if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
                raise SystemExit(f"jail: seccomp self-only rule for {name} failed")
        nr = resolve("futex")
        for cmd in FUTEX_SHARED_WAKE_DENY:
            cmp = (ArgCmp * 1)(ArgCmp(1, 7, 0xFF, cmd))         # (op & 0xff) == cmd: no private bit
            if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
                raise SystemExit("jail: seccomp futex rule failed")
        nr = resolve("futex_wake")
        cmp = (ArgCmp * 1)(ArgCmp(3, 7, 128, 0))                # futex2 wake without FUTEX2_PRIVATE
        if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
            raise SystemExit("jail: seccomp futex_wake rule failed")
        for name in ("preadv2", "pwritev2"):                   # RWF_NOWAIT: a page-cache residency oracle
            nr = resolve(name)
            cmp = (ArgCmp * 1)(ArgCmp(5, 7, 0x8, 0x8))
            if nr >= 0 and sc.seccomp_rule_add_array(ctx, 0x00050000 | 95, nr, 1, cmp) != 0:
                raise SystemExit(f"jail: seccomp {name} rule failed")
        for name in CPU_CLOCK_CALLS:                            # another process's CPU clock: EINVAL
            nr = resolve(name)
            cmp = (ArgCmp * 1)(ArgCmp(0, 7, 0x80000004, 0x80000000))
            if nr >= 0 and sc.seccomp_rule_add_array(ctx, 0x00050000 | 22, nr, 1, cmp) != 0:
                raise SystemExit(f"jail: seccomp cpu-clock rule for {name} failed")
    elif not CFG.get("tcp_connect_ports"):
        for name in ("socket", "socketpair"):     # browser: only AF_UNIX (its own IPC)
            nr = sc.seccomp_syscall_resolve_name(name.encode())
            cmp = (ArgCmp * 1)(ArgCmp(0, 1, 1, 0))     # domain != AF_UNIX -> EPERM
            if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
                raise SystemExit(f"jail: seccomp socket rule for {name} failed")
    else:
        # browser that must reach the world's web app: AF_UNIX, and IPv4 *stream* sockets (Landlock then allows
        # connect() only to the listed ports); no IPv6, raw, packet or netlink sockets, no UDP (no WebRTC/QUIC)
        for name in ("socket", "socketpair"):
            nr = sc.seccomp_syscall_resolve_name(name.encode())
            for fam in range(0, 46):
                if fam in (1, 2):
                    continue
                cmp = (ArgCmp * 1)(ArgCmp(0, 4, fam, 0))   # SCMP_CMP_EQ
                if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 1, cmp) != 0:
                    raise SystemExit(f"jail: seccomp socket family rule {fam} failed")
            for typ in range(2, 11):
                cmp = (ArgCmp * 2)(ArgCmp(0, 4, 2, 0), ArgCmp(1, 7, 0xF, typ))   # AF_INET and (type & 0xf) == typ
                if nr >= 0 and sc.seccomp_rule_add_array(ctx, eperm, nr, 2, cmp) != 0:
                    raise SystemExit(f"jail: seccomp socket type rule {typ} failed")
    if sc.seccomp_load(ctx) != 0:
        raise SystemExit("jail: seccomp_load failed")


seccomp()
os.execv(ARGV[0], ARGV)
