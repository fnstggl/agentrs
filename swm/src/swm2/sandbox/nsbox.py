#!/usr/bin/python3 -IS
"""swm2 namespace sandbox: a bubblewrap-compatible launcher built only from kernel primitives that already exist
on this machine (unshare(2) user/mount/pid/net/ipc/uts namespaces, pivot_root(2), bind and idmapped mounts,
prlimit/setrlimit, cgroup pids/memory controllers). No bubblewrap code is used or installed.

This one file is both
  * the engine behind `swm2.sandbox.runner.run()` (invoked as `nsbox.py --spec-fd N`), and
  * a `bwrap` shim implementing exactly the flag subset hermit uses (invoked under the name `bwrap`, e.g. from
    `swm2/sandbox/bin/bwrap`, which is a byte-identical copy of this file). It must stay a single, stdlib-only file:
    hermit binds the resolved `bwrap` path read-only into its sandboxes so that nested sandboxes can start, and
    nothing else of this package is visible there.

Guarantees (each is exercised by tests/test_adversarial.py):
  - new mount namespace whose root is an empty tmpfs; only the requested paths exist inside; the root is remounted
    read-only after setup, so writes succeed only on writable binds and tmpfs mounts;
  - read-only binds are recursive and read-only on every submount (mount_setattr AT_RECURSIVE), nosuid, nodev;
  - new network namespace with loopback only (when requested), new pid namespace with our own init as pid 1
    (when requested), new ipc/uts namespaces;
  - the command never runs as host root. Privileged mode (the caller is root in the initial user namespace): the
    command runs as an unprivileged host uid X (unique per sandbox) inside a user namespace in which it appears as
    uid 0; every capability is dropped (bounding, effective, permitted, inheritable, ambient), securebits locked,
    no_new_privs set. Every namespace other than its own user namespace is owned by the initial user namespace, so
    it can reconfigure none of them. Bound host paths are idmapped (host uid/gid 0 <-> X) so that root-owned files
    in a writable bind can be edited and new files land on disk owned by root, without chown; files outside binds
    are simply absent. Unprivileged mode (nested inside a sandbox, or a non-root caller): a user namespace mapping
    the caller's uid to itself, as unprivileged bubblewrap does;
  - environment: exactly what the caller passes (bwrap --clearenv / --setenv / --unsetenv); control variables of
    this launcher (SWM2_SBX_*) are removed;
  - resource limits: setrlimit (cpu, address space, file size, open files, processes) on the command, a cgroup
    (pids.max, memory limit) around the whole sandbox (privileged mode; unprivileged mode on cgroup v2 when the
    caller has a delegated subtree, see _v2_base), a size cap on every tmpfs, and a wall clock enforced by the
    monitor, which kills the pid namespace. Strict (spec "strict", the Python API's default; SWM2_SBX_STRICT=1
    for the shim): a requested cgroup limit that cannot be put in force is a setup error, nothing runs;
  - killed with the parent: the monitor gets PR_SET_PDEATHSIG(SIGKILL) relative to its caller (--die-with-parent),
    pid 1 of the sandbox gets it relative to the monitor, and the death of pid 1 kills the whole pid namespace.

Exit status follows bwrap: the command's exit code, 128+N if it was killed by signal N, 1 for a setup error
(message on stderr prefixed "bwrap: "). The wall-clock limit exits 124.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
import select
import signal
import socket
import stat
import struct
import sys
import time

VERSION = "swm2-nsbox 0.1 (bubblewrap 0.9 compatible subset)"

# --------------------------------------------------------------------------------------------------- kernel ABI
CLONE_NEWNS, CLONE_NEWCGROUP, CLONE_NEWUTS = 0x00020000, 0x02000000, 0x04000000
CLONE_NEWIPC, CLONE_NEWUSER, CLONE_NEWPID, CLONE_NEWNET = 0x08000000, 0x10000000, 0x20000000, 0x40000000
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_REMOUNT, MS_BIND, MS_REC, MS_SILENT, MS_PRIVATE = 32, 4096, 16384, 32768, 1 << 18
MNT_DETACH = 2
AT_FDCWD, AT_EMPTY_PATH, AT_RECURSIVE = -100, 0x1000, 0x8000
OPEN_TREE_CLONE, OPEN_TREE_CLOEXEC = 1, 0o2000000
MOVE_MOUNT_F_EMPTY_PATH = 0x4
MOUNT_ATTR_RDONLY, MOUNT_ATTR_NOSUID, MOUNT_ATTR_NODEV, MOUNT_ATTR_IDMAP = 0x1, 0x2, 0x4, 0x00100000
PR_SET_PDEATHSIG, PR_CAPBSET_DROP, PR_SET_SECUREBITS, PR_SET_NO_NEW_PRIVS, PR_CAP_AMBIENT = 1, 24, 28, 38, 47
PR_SET_DUMPABLE = 4
PR_CAP_AMBIENT_CLEAR_ALL = 4
# NOROOT(+LOCKED) | NO_SETUID_FIXUP(+LOCKED) | KEEP_CAPS_LOCKED | NO_CAP_AMBIENT_RAISE(+LOCKED)
SECUREBITS_LOCKDOWN = 0b11101111
SYSCALLS = {"x86_64": {"pivot_root": 155, "capset": 126, "open_tree": 428, "move_mount": 429, "mount_setattr": 442,
                       "capget": 125, "keyctl": 250},
            "aarch64": {"pivot_root": 41, "capset": 91, "open_tree": 428, "move_mount": 429, "mount_setattr": 442,
                        "capget": 90, "keyctl": 219}}
NR = SYSCALLS.get(os.uname().machine, SYSCALLS["x86_64"])
KEYCTL_JOIN_SESSION_KEYRING = 1

# ---- seccomp (audit round 2, SBX2-2 / SBX2-3): a hand-assembled classic-BPF filter, installed with
# prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER) in the command's process right before exec (no library is needed;
# no_new_privs is already set, so no privilege is needed either). Profile "skill" (spec["seccomp"]; the skill
# runners and the self-test ask for it):
#   * the architecture of every system call must be the native one, else the process is killed; on x86_64 the x32
#     numbers (bit 30) are refused (ENOSYS). A machine that has no table here cannot get the filter: the launch is
#     refused (fail closed), never started unfiltered;
#   * socket(): only AF_UNIX, AF_INET, AF_INET6 (both confined by the network namespace: loopback only) and
#     AF_NETLINK with protocol NETLINK_ROUTE (glibc's if_nameindex / getaddrinfo; shows the namespace's own `lo`).
#     Every other family -- AF_VSOCK (NOT confined by a network namespace: it reaches the hypervisor), AF_PACKET,
#     the other netlink protocols, AF_BLUETOOTH, AF_ALG, ... -- is EPERM;
#   * clone() with any CLONE_NEW* flag, unshare() and setns(): EPERM (no nested namespaces, so no capabilities in
#     an own user namespace); clone3(): ENOSYS (its flags are behind a pointer; glibc falls back to clone());
#   * EPERM for everything in SECCOMP_DENY: the kernel keyrings (not namespaced: the session / user keyrings
#     are the agent's), ptrace and the process_vm calls, the mount family, bpf, userfaultfd, perf_event_open,
#     kexec, modules, swap, reboot, io_uring, clocks, host / domain name, chroot, quotas, file handles, kcmp,
#     pidfd_getfd, syslog, ...
# The profile is NOT applied to hermit sandboxes (the bwrap shim) nor to plain runner.run() calls: those nest
# sandboxes (unshare + mount inside), which this filter forbids.
PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 22, 2
SECCOMP_RET_KILL_PROCESS, SECCOMP_RET_ERRNO, SECCOMP_RET_ALLOW = 0x80000000, 0x00050000, 0x7FFF0000
AUDIT_ARCH = {"x86_64": 0xC000003E, "aarch64": 0xC00000B7}
AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, NETLINK_ROUTE = 1, 2, 10, 16, 0
CLONE_NEWTIME = 0x00000080
CLONE_NS_MASK = (CLONE_NEWNS | CLONE_NEWCGROUP | CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWUSER | CLONE_NEWPID |
                 CLONE_NEWNET | CLONE_NEWTIME)
SECCOMP_SPECIAL = {"x86_64": {"socket": 41, "clone": 56, "clone3": 435},
                   "aarch64": {"socket": 198, "clone": 220, "clone3": 435}}
_SECCOMP_COMMON = {"open_tree": 428, "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432,
                   "fspick": 433, "mount_setattr": 442, "io_uring_setup": 425, "io_uring_enter": 426,
                   "io_uring_register": 427, "pidfd_getfd": 438, "process_madvise": 440, "quotactl_fd": 443}
SECCOMP_DENY = {
    "x86_64": {**_SECCOMP_COMMON, "add_key": 248, "request_key": 249, "keyctl": 250, "ptrace": 101,
               "process_vm_readv": 310, "process_vm_writev": 311, "mount": 165, "umount2": 166, "pivot_root": 155,
               "bpf": 321, "userfaultfd": 323, "perf_event_open": 298, "kexec_load": 246, "kexec_file_load": 320,
               "init_module": 175, "delete_module": 176, "finit_module": 313, "create_module": 174,
               "swapon": 167, "swapoff": 168, "reboot": 169, "setns": 308, "unshare": 272, "acct": 163,
               "settimeofday": 164, "clock_settime": 227, "clock_adjtime": 305, "adjtimex": 159,
               "sethostname": 170, "setdomainname": 171, "chroot": 161, "quotactl": 179,
               "open_by_handle_at": 304, "name_to_handle_at": 303, "kcmp": 312, "syslog": 103, "vhangup": 153,
               "nfsservctl": 180, "lookup_dcookie": 212, "iopl": 172, "ioperm": 173, "uselib": 134,
               "_sysctl": 156, "personality": 135},
    "aarch64": {**_SECCOMP_COMMON, "add_key": 217, "request_key": 218, "keyctl": 219, "ptrace": 117,
                "process_vm_readv": 270, "process_vm_writev": 271, "mount": 40, "umount2": 39, "pivot_root": 41,
                "bpf": 280, "userfaultfd": 282, "perf_event_open": 241, "kexec_load": 104, "kexec_file_load": 294,
                "init_module": 105, "delete_module": 106, "finit_module": 273,
                "swapon": 224, "swapoff": 225, "reboot": 142, "setns": 268, "unshare": 97, "acct": 89,
                "settimeofday": 170, "clock_settime": 112, "clock_adjtime": 266, "adjtimex": 171,
                "sethostname": 161, "setdomainname": 162, "chroot": 51, "quotactl": 60,
                "open_by_handle_at": 265, "name_to_handle_at": 264, "kcmp": 272, "syslog": 116, "vhangup": 58,
                "nfsservctl": 42, "lookup_dcookie": 18, "personality": 92},
}
SECCOMP_PROFILES = ("skill",)
DEV_NODES = ("null", "zero", "full", "random", "urandom", "tty")
PROC_COVER = ("sys", "sysrq-trigger", "irq", "bus")      # covered only when the command's host uid would be 0
CONTROL_PREFIX = "SWM2_SBX_"
EXIT_SETUP, EXIT_TIMEOUT = 1, 124
CG_LEAF = "box"                  # cgroup v2: the processes live in <sandbox cgroup>/box, the limits are one level up

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p]
_libc.umount2.argtypes = [ctypes.c_char_p, ctypes.c_int]
_libc.unshare.argtypes = [ctypes.c_int]
_libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
_libc.syscall.restype = ctypes.c_long


class SetupError(Exception):
    pass


class _MountAttr(ctypes.Structure):
    _fields_ = [("attr_set", ctypes.c_uint64), ("attr_clr", ctypes.c_uint64),
                ("propagation", ctypes.c_uint64), ("userns_fd", ctypes.c_uint64)]


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32), ("inheritable", ctypes.c_uint32)]


def _b(value):
    return None if value is None else (value if isinstance(value, bytes) else str(value).encode())


def _check(ret: int, what: str) -> int:
    if ret < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{what}: {os.strerror(err)}")
    return ret


def _mount(src, dst, fstype, flags, data=None):
    _check(_libc.mount(_b(src), _b(dst), _b(fstype), flags, _b(data)), f"mount {dst}")


def _umount2(path, flags):
    _check(_libc.umount2(_b(path), flags), f"umount {path}")


def _unshare(flags):
    _check(_libc.unshare(flags), "unshare")


def _prctl(option, a2=0, a3=0, a4=0, a5=0):
    return _check(_libc.prctl(option, a2, a3, a4, a5), f"prctl {option}")


def _syscall(name, *args):
    conv = [a if isinstance(a, (ctypes.c_char_p, ctypes._Pointer, ctypes.c_void_p)) or hasattr(a, "_obj")
            else ctypes.c_long(a) if isinstance(a, int) else a for a in args]
    return _check(_libc.syscall(ctypes.c_long(NR[name]), *conv), name)


def _pivot_root(new_root, put_old):
    _syscall("pivot_root", ctypes.c_char_p(_b(new_root)), ctypes.c_char_p(_b(put_old)))


def _open_tree(path, flags):
    return _syscall("open_tree", AT_FDCWD, ctypes.c_char_p(_b(path)), flags)


def _move_mount(fd, target):
    _syscall("move_mount", fd, ctypes.c_char_p(b""), AT_FDCWD, ctypes.c_char_p(_b(target)), MOVE_MOUNT_F_EMPTY_PATH)


def _mount_setattr(path_or_fd, *, recursive: bool, set_=0, clr=0, userns_fd=0):
    attr = _MountAttr(set_, clr, 0, userns_fd)
    flags = AT_RECURSIVE if recursive else 0
    if isinstance(path_or_fd, int):
        _syscall("mount_setattr", path_or_fd, ctypes.c_char_p(b""), flags | AT_EMPTY_PATH, ctypes.byref(attr),
                 ctypes.sizeof(attr))
    else:
        _syscall("mount_setattr", AT_FDCWD, ctypes.c_char_p(_b(path_or_fd)), flags, ctypes.byref(attr),
                 ctypes.sizeof(attr))


def _caps_drop_all(last_cap: int):
    """Bounding set, securebits, ambient, then effective/permitted/inheritable: nothing is left and nothing can come
    back on exec (securebits NOROOT locked, bounding set empty, no_new_privs)."""
    for cap in range(last_cap + 1):
        try:
            _prctl(PR_CAPBSET_DROP, cap)
        except OSError:
            pass
    try:
        _prctl(PR_SET_SECUREBITS, SECUREBITS_LOCKDOWN)
    except OSError:
        pass
    try:
        _prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL)
    except OSError:
        pass


def _capset_zero():
    hdr, data = _CapHeader(0x20080522, 0), (_CapData * 2)()
    _syscall("capset", ctypes.byref(hdr), ctypes.byref(data))


def _caps_now() -> tuple[int, int, int]:
    """(effective, permitted, inheritable) of this process, from capget(2) (there may be no /proc to read)."""
    hdr, data = _CapHeader(0x20080522, 0), (_CapData * 2)()
    _syscall("capget", ctypes.byref(hdr), ctypes.byref(data))
    return tuple(getattr(data[0], f) | getattr(data[1], f) << 32 for f in ("effective", "permitted", "inheritable"))


def _verify_no_caps() -> None:
    """The command must hold no capability BEFORE exec (not only after it, where exec of a non-root uid clears
    them anyway): the chdir, the session and everything between here and exec run with what is left."""
    left = _caps_now()
    if any(left):
        raise SetupError(f"capabilities are still held before exec (effective/permitted/inheritable = "
                         f"{[hex(x) for x in left]})")


def _new_session_keyring() -> None:
    """A fresh, empty session keyring for the command (keyrings are not namespaced: without this the command
    keeps the caller's session keyring through every namespace). Defence in depth under the seccomp profile,
    which denies the key system calls altogether."""
    _syscall("keyctl", KEYCTL_JOIN_SESSION_KEYRING, 0, 0, 0, 0)


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_SockFilter))]


def seccomp_program(machine: str | None = None, profile: str = "skill") -> list[tuple[int, int, int, int]]:
    """The filter as (code, jt, jf, k) instructions. SetupError for a machine without a table (fail closed)."""
    machine = machine or os.uname().machine
    if profile not in SECCOMP_PROFILES:
        raise SetupError(f"unknown seccomp profile {profile!r}")
    if machine not in AUDIT_ARCH or machine not in SECCOMP_DENY or machine not in SECCOMP_SPECIAL:
        raise SetupError(f"no seccomp system-call table for machine {machine!r}: refusing to start a sandbox "
                         f"that asks for the {profile!r} filter without it")
    if sys.byteorder != "little":
        raise SetupError("the seccomp filter is written for little-endian machines")
    LD, JEQ, JSET, JGE, RET = 0x20, 0x15, 0x45, 0x35, 0x06       # BPF_LD|W|ABS, BPF_JMP|JEQ/JSET/JGE|K, BPF_RET|K
    eperm, enosys = SECCOMP_RET_ERRNO | errno.EPERM, SECCOMP_RET_ERRNO | errno.ENOSYS
    nr_off, arch_off, arg0, arg2 = 0, 4, 16, 32                  # struct seccomp_data (low words of the args)
    sp = SECCOMP_SPECIAL[machine]
    prog = [(LD, 0, 0, arch_off), (JEQ, 1, 0, AUDIT_ARCH[machine]), (RET, 0, 0, SECCOMP_RET_KILL_PROCESS),
            (LD, 0, 0, nr_off)]
    if machine == "x86_64":
        prog += [(JGE, 0, 1, 0x40000000), (RET, 0, 0, enosys)]   # the x32 ABI's numbers
    for nr in sorted(set(SECCOMP_DENY[machine].values())):
        prog += [(JEQ, 0, 1, nr), (RET, 0, 0, eperm)]
    prog += [(JEQ, 0, 1, sp["clone3"]), (RET, 0, 0, enosys)]
    # clone: the flags are argument 0 on both machines; the branch returns (the accumulator no longer holds nr)
    prog += [(JEQ, 0, 4, sp["clone"]), (LD, 0, 0, arg0), (JSET, 0, 1, CLONE_NS_MASK), (RET, 0, 0, eperm),
             (RET, 0, 0, SECCOMP_RET_ALLOW)]
    prog += [(JEQ, 1, 0, sp["socket"]), (RET, 0, 0, SECCOMP_RET_ALLOW),
             (LD, 0, 0, arg0),
             (JEQ, 6, 0, AF_UNIX), (JEQ, 5, 0, AF_INET), (JEQ, 4, 0, AF_INET6),
             (JEQ, 0, 2, AF_NETLINK), (LD, 0, 0, arg2), (JEQ, 1, 0, NETLINK_ROUTE),
             (RET, 0, 0, eperm), (RET, 0, 0, SECCOMP_RET_ALLOW)]
    return prog


def _install_seccomp(profile: str) -> None:
    prog = seccomp_program(None, profile)
    arr = (_SockFilter * len(prog))(*[_SockFilter(*ins) for ins in prog])
    fprog = _SockFprog(len(prog), arr)
    if _libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.cast(ctypes.byref(fprog), ctypes.c_void_p).value or 0,
                   0, 0) != 0:
        err = ctypes.get_errno()
        raise SetupError(f"the seccomp filter could not be installed (prctl PR_SET_SECCOMP: {os.strerror(err)}); "
                         "refusing to start the command without it")


def _lo_up():
    import fcntl
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        ifr = struct.pack("16sH22x", b"lo", 0)
        flags = struct.unpack("16sH22x", fcntl.ioctl(s.fileno(), 0x8913, ifr))[1]      # SIOCGIFFLAGS
        fcntl.ioctl(s.fileno(), 0x8914, struct.pack("16sH22x", b"lo", flags | 0x1 | 0x40))  # IFF_UP|IFF_RUNNING


def _write(path, text, dir_fd=None):
    fd = os.open(path, os.O_WRONLY, dir_fd=dir_fd)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)


def _uid_map_self() -> list[tuple[int, int, int]]:
    with open("/proc/self/uid_map") as f:
        return [tuple(int(x) for x in line.split()) for line in f if line.strip()]


def privileged() -> bool:
    """Root in the initial user namespace with CAP_SYS_ADMIN: the launcher can build init-owned namespaces and
    idmapped mounts; otherwise it works like unprivileged bubblewrap."""
    if os.geteuid() != 0:
        return False
    if _uid_map_self() != [(0, 0, 4294967295)]:
        return False
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("CapEff:"):
                return bool(int(line.split()[1], 16) & (1 << 21))
    return False


# ------------------------------------------------------------------------------------------------ spec defaults
def default_spec() -> dict:
    return {"argv": [], "ops": [], "unshare": {"user": False, "pid": False, "net": False, "ipc": False,
                                                "uts": False, "cgroup": False},
            "chdir": None, "env": dict(os.environ), "die_with_parent": False, "new_session": False,
            "hostname": None, "limits": {}, "ro_root": True, "tmpfs_mb": 1024, "record_dir": None,
            "sandbox_uid": None, "inside_uid": 65534, "strip_setuid": True, "strict": False,
            "seccomp": None,          # "skill": the system-call filter of seccomp_program() around the command
            "unlimited": False}       # strict only: a missing mem_mb / pids limit is intended, not an oversight


def _env_int(env, name):
    value = env.get(CONTROL_PREFIX + name)
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except ValueError:
        raise SetupError(f"{CONTROL_PREFIX}{name} must be a number, not {value!r}")


def apply_control_env(spec: dict, env: dict) -> None:
    """Settings for the shim path, read from SWM2_SBX_* in the caller's environment (never passed on)."""
    limits = spec["limits"]
    for key, name in (("pids", "PIDS"), ("mem_mb", "MEM_MB"), ("cpu_s", "CPU_S"), ("wall_s", "WALL_S"),
                      ("as_mb", "AS_MB"), ("fsize_mb", "FSIZE_MB"), ("nofile", "NOFILE"), ("nproc", "NPROC")):
        value = _env_int(env, name)
        if value is not None:
            limits[key] = value
    limits.setdefault("pids", 4096)                    # a fork bomb backstop for every shim invocation
    if _env_int(env, "TMPFS_MB") is not None:
        spec["tmpfs_mb"] = _env_int(env, "TMPFS_MB")
    if env.get(CONTROL_PREFIX + "RECORD_DIR"):
        spec["record_dir"] = env[CONTROL_PREFIX + "RECORD_DIR"]
    if env.get(CONTROL_PREFIX + "RW_ROOT") == "1":
        spec["ro_root"] = False
    if env.get(CONTROL_PREFIX + "STRICT") == "1":
        spec["strict"] = True
        spec["unlimited"] = True                       # the shim's own default (pids only) stays what it was
    if env.get(CONTROL_PREFIX + "SECCOMP"):
        spec["seccomp"] = env[CONTROL_PREFIX + "SECCOMP"]
    if _env_int(env, "UID") is not None:
        spec["sandbox_uid"] = _env_int(env, "UID")
    inside = env.get(CONTROL_PREFIX + "INSIDE_UID")
    if inside:
        spec["inside_uid"] = None if inside.lower() == "none" else int(inside)


# ------------------------------------------------------------------------------------------------ bwrap parsing
_NOARG = {"die-with-parent", "new-session", "unshare-user", "unshare-user-try", "unshare-ipc", "unshare-pid",
          "unshare-net", "unshare-uts", "unshare-cgroup", "unshare-cgroup-try", "unshare-all", "share-net",
          "clearenv"}
_ONEARG = {"dev", "proc", "tmpfs", "remount-ro", "chdir", "unsetenv", "hostname", "dir", "size", "perms"}
_TWOARG = {"bind", "ro-bind", "dev-bind", "bind-try", "ro-bind-try", "dev-bind-try", "symlink", "setenv"}


def parse_bwrap(argv: list[str], env: dict | None = None) -> dict:
    """bwrap's command line (the subset hermit uses, plus the cheap neighbours) -> a launcher spec. Options end at
    `--` or at the first argument that is not an option, as in bwrap. Anything else is refused, never ignored."""
    spec = default_spec()
    env = dict(os.environ if env is None else env)
    apply_control_env(spec, env)
    i, command, size, perms = 0, None, None, None
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            command = argv[i + 1:]
            break
        if not arg.startswith("--"):
            command = argv[i:]
            break
        name = arg[2:]
        if name in ("version",):
            print(f"bubblewrap 0.9.0 ({VERSION})")
            raise SystemExit(0)
        if name in ("help",):
            print(__doc__)
            raise SystemExit(0)
        if name in _NOARG:
            u = spec["unshare"]
            if name == "die-with-parent":
                spec["die_with_parent"] = True
            elif name == "new-session":
                spec["new_session"] = True
            elif name == "clearenv":
                env = {}
            elif name == "unshare-all":
                u.update(user=True, pid=True, net=True, ipc=True, uts=True, cgroup=True)
            elif name == "share-net":
                u["net"] = False
            else:
                u[name.replace("unshare-", "").replace("-try", "")] = True
            i += 1
            continue
        if name in _ONEARG:
            if i + 1 >= len(argv):
                raise SetupError(f"{arg} takes an argument")
            value = argv[i + 1]
            if name == "chdir":
                spec["chdir"] = value
            elif name == "unsetenv":
                env.pop(value, None)
            elif name == "hostname":
                spec["hostname"] = value
            elif name == "size":
                size = int(value)
            elif name == "perms":
                perms = int(value, 8)
            elif name == "tmpfs":
                spec["ops"].append(["tmpfs", value, {"size": size, "perms": perms}])
                size = perms = None
            elif name == "dir":
                spec["ops"].append(["dir", value, {"perms": perms}])
                perms = None
            else:
                spec["ops"].append([name, value])
            i += 2
            continue
        if name in _TWOARG:
            if i + 2 >= len(argv):
                raise SetupError(f"{arg} takes two arguments")
            a, b = argv[i + 1], argv[i + 2]
            if name == "setenv":
                env[a] = b
            else:
                spec["ops"].append([name, a, b])
            i += 3
            continue
        raise SetupError(f"Unknown option {arg} (swm2 nsbox implements the bwrap subset hermit uses)")
    if not command:
        raise SetupError("No command specified")
    if spec["hostname"] and not spec["unshare"]["uts"]:
        raise SetupError("Specifying --hostname requires --unshare-uts")
    spec["argv"] = command
    spec["env"] = {k: v for k, v in env.items() if not k.startswith(CONTROL_PREFIX)}
    return spec


# ------------------------------------------------------------------------------------------------------ cgroups
def _cgroup_dirs() -> dict[str, str]:
    """controller -> this process's cgroup directory (v1 named hierarchies, or the v2 unified one as '')."""
    mounts = {}
    with open("/proc/self/mountinfo") as f:
        for line in f:
            left, _, right = line.partition(" - ")
            fields, rest = left.split(), right.split()
            if rest and rest[0] == "cgroup":
                for opt in rest[2].split(","):
                    mounts[opt] = fields[4]
            elif rest and rest[0] == "cgroup2":
                mounts[""] = fields[4]
    out = {}
    with open("/proc/self/cgroup") as f:
        for line in f:
            _, controllers, path = line.rstrip("\n").split(":", 2)
            for c in (controllers.split(",") if controllers else [""]):
                if c in mounts:
                    out[c] = mounts[c].rstrip("/") + path
    return out


def _sweep_stale(base: str) -> None:
    """Remove the empty cgroups of monitors that were SIGKILLed before their cleanup ran (named swm2-sbx-<pid>,
    the pid no longer alive). A non-empty cgroup refuses rmdir and is left alone."""
    try:
        names = [n for n in os.listdir(base) if n.startswith("swm2-sbx-")]
    except OSError:
        return
    for n in names:
        pid = n[len("swm2-sbx-"):]
        if pid.isdigit() and not os.path.exists(f"/proc/{pid}"):
            for sub in (os.path.join(n, CG_LEAF), n):
                try:
                    os.rmdir(os.path.join(base, sub))
                except OSError:
                    pass


def _cg_read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def _v2_base(own: str, need: set[str], notes: list[str]) -> str | None:
    """cgroup v2: the directory under which this sandbox's cgroup is made, i.e. one that we may write and whose
    cgroup.subtree_control hands `need` to its children. In order:
      1. our own cgroup, when it already distributes the controllers (the root cgroup);
      2. the parent of our own cgroup, when our cgroup is a leaf named swm2-* of a delegated subtree prepared for
         this (scripts/vm/run.sh: a systemd scope with Delegate=yes, the caller in <scope>/swm2-main, and
         "+memory +pids" in <scope>/cgroup.subtree_control);
      3. our own cgroup, when it is delegated to us and we are alone in it (the runner started this engine in a
         transient `systemd-run --scope -p Delegate=yes`): cgroup v2 forbids processes in a cgroup that
         distributes controllers, so the monitor first moves itself into a leaf (swm2-mon-<pid>).
    None (with a note) when there is no such place: the limits cannot be enforced by a cgroup here."""
    def distributes(d: str) -> bool:
        try:
            return need <= set(_cg_read(f"{d}/cgroup.subtree_control").split())
        except OSError:
            return False

    def writable(d: str) -> bool:
        return os.access(d, os.W_OK | os.X_OK) and os.access(f"{d}/cgroup.procs", os.W_OK)
    if distributes(own) and writable(own):
        return own
    parent = os.path.dirname(own.rstrip("/"))
    if os.path.basename(own.rstrip("/")).startswith("swm2-") and distributes(parent) and writable(parent):
        return parent
    try:
        if not (writable(own) and os.access(f"{own}/cgroup.subtree_control", os.W_OK)):
            notes.append(f"cgroup {own} is not delegated to uid {os.geteuid()} (no systemd scope with Delegate=yes "
                         f"around this process, and it is not in a swm2-* leaf of one)")
            return None
        if not need <= set(_cg_read(f"{own}/cgroup.controllers").split()):
            notes.append(f"cgroup {own} does not have the controllers {sorted(need)}")
            return None
        me = os.getpid()
        others = [p for p in _cg_read(f"{own}/cgroup.procs").split() if int(p) != me]
        if others:
            notes.append(f"cgroup {own} is delegated but holds other processes ({len(others)}); it needs a leaf "
                         f"for them before it can distribute controllers")
            return None
        leaf = f"{own}/swm2-mon-{me}"
        os.mkdir(leaf, 0o755)
        _write(f"{leaf}/cgroup.procs", str(me))
        _write(f"{own}/cgroup.subtree_control", " ".join("+" + c for c in sorted(need)))
        return own
    except (OSError, ValueError) as exc:
        notes.append(f"cannot prepare the delegated cgroup {own}: {exc}")
        return None


class Cgroups:
    """The sandbox's cgroup: pids.max and a memory limit around everything the sandbox runs.

    cgroup v1 (privileged mode): a child cgroup per controller under the caller's own.
    cgroup v2 (privileged, or unprivileged inside a delegated subtree; see _v2_base): two levels,
    <base>/swm2-sbx-<pid> carries the limits and <base>/swm2-sbx-<pid>/box holds the processes. The sandbox's cgroup
    namespace is rooted at .../box, so the directory with the limit files is not reachable from inside, whoever
    owns it (in unprivileged mode the command has the uid that created the cgroup, and it can mount a cgroup2 of
    its own namespace from a nested user namespace: it then sees box and below, never the limits above).

    `missing` lists every requested limit that is NOT in force (not created, not written, read back different, or
    the sandbox is not a member); a strict launch refuses to start with a non-empty list."""

    def __init__(self, name: str, limits: dict):
        self.made: list[tuple[int, str, str]] = []      # (parent dir fd, name, controller)   [v1]
        self.notes: list[str] = []
        self.missing: list[str] = []
        self.v2: str | None = None                      # <base>/swm2-sbx-<pid>                [v2]
        self.want: dict[str, list[tuple[str, str]]] = {}
        want = self.want
        if limits.get("pids"):
            want["pids"] = [("pids.max", str(int(limits["pids"])))]
        if limits.get("mem_mb"):
            b = str(int(limits["mem_mb"]) << 20)
            want["memory"] = [("memory.limit_in_bytes", b), ("memory.memsw.limit_in_bytes", b), ("memory.max", b),
                              ("memory.swap.max", "0")]
        if not want:
            return
        try:
            dirs = _cgroup_dirs()
        except OSError as exc:
            self.notes.append(f"cgroups unavailable: {exc}")
            self.missing = sorted(want)
            return
        if "" in dirs and not any(c in dirs for c in want):
            self._init_v2(dirs[""], name)
            return
        for controller, files in want.items():
            base = dirs.get(controller)
            if base is None:
                self.notes.append(f"no {controller} cgroup controller")
                self.missing.append(controller)
                continue
            _sweep_stale(base)
            try:
                parent = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
                os.mkdir(name, 0o755, dir_fd=parent)
            except OSError as exc:
                self.notes.append(f"{controller}: cannot create cgroup under {base}: {exc}")
                self.missing.append(controller)
                continue
            self.made.append((parent, name, controller))
            applied = False
            for fname, value in files:
                try:
                    _write(f"{name}/{fname}", value, dir_fd=parent)
                    applied = applied or fname in ("pids.max", "memory.limit_in_bytes")
                except OSError:
                    pass
            if not applied:
                self.notes.append(f"{controller}: the limit could not be written")
                self.missing.append(controller)

    def _init_v2(self, own: str, name: str) -> None:
        want = self.want
        base = _v2_base(own, set(want), self.notes)
        if base is None:
            self.missing = sorted(want)
            return
        _sweep_stale(base)
        top = f"{base}/{name}"
        for stale in (f"{top}/{CG_LEAF}", top):            # a dead monitor that had our pid (the sweep skips live pids)
            try:
                os.rmdir(stale)
            except OSError:
                pass
        try:
            os.mkdir(top, 0o755)
            self.v2 = top
            os.mkdir(f"{top}/{CG_LEAF}", 0o755)
        except OSError as exc:
            self.notes.append(f"cannot create cgroup {top}: {exc}")
            self.missing = sorted(want)
            return
        settings = {"pids": [("pids.max", True)], "memory": [("memory.max", True), ("memory.swap.max", False),
                                                             ("memory.oom.group", False)]}
        values = {"memory.oom.group": "1", "memory.swap.max": "0"}
        for controller, files in want.items():
            given = dict(files)
            for fname, required in settings[controller]:
                value = given.get(fname, values.get(fname))
                try:
                    _write(f"{top}/{fname}", value)
                    ok = _cg_read(f"{top}/{fname}") == value
                except OSError as exc:
                    ok = False
                    self.notes.append(f"{fname}: {exc}")
                if required and not ok:
                    self.missing.append(controller)

    def add(self, pid: int) -> None:
        if self.v2 is not None:
            _write(f"{self.v2}/{CG_LEAF}/cgroup.procs", str(pid))
            if str(pid) not in _cg_read(f"{self.v2}/{CG_LEAF}/cgroup.procs").split():
                self.missing = sorted(self.want)
                self.notes.append("the sandbox process is not in its cgroup")
            return
        seen = set()
        for parent, name, _ in self.made:
            key = os.fstat(parent).st_ino
            if key in seen:
                continue
            seen.add(key)
            _write(f"{name}/cgroup.procs", str(pid), dir_fd=parent)

    def settings(self) -> dict:
        """The limit files as the kernel reports them back (cgroup v2), for the run record."""
        out = {}
        if self.v2 is not None:
            for fname in ("memory.max", "memory.swap.max", "memory.oom.group", "pids.max"):
                try:
                    out[fname] = _cg_read(f"{self.v2}/{fname}")
                except OSError:
                    pass
        return out

    def stats(self) -> dict:
        out = {}
        if self.v2 is not None:
            for fname in ("pids.peak", "pids.events", "memory.peak", "memory.events"):
                try:
                    out[fname] = _cg_read(f"{self.v2}/{fname}")
                except OSError:
                    pass
            return out
        for parent, name, controller in self.made:
            for fname in ("pids.current", "pids.events", "memory.max_usage_in_bytes", "memory.failcnt",
                          "memory.peak", "memory.events"):
                try:
                    fd = os.open(f"{name}/{fname}", os.O_RDONLY, dir_fd=parent)
                    try:
                        out[f"{controller}:{fname}"] = os.read(fd, 4096).decode().strip()
                    finally:
                        os.close(fd)
                except OSError:
                    pass
        return out

    def kill_all(self) -> None:
        if self.v2 is not None:
            try:
                _write(f"{self.v2}/cgroup.kill", "1")          # the whole subtree, atomically (Linux 5.14)
            except OSError:
                for dirpath, _dirs, files in os.walk(self.v2):
                    if "cgroup.procs" in files:
                        try:
                            for pid in _cg_read(f"{dirpath}/cgroup.procs").split():
                                os.kill(int(pid), signal.SIGKILL)
                        except (OSError, ValueError):
                            pass
            return
        for parent, name, _ in self.made:
            for fname in ("cgroup.procs",):
                try:
                    fd = os.open(f"{name}/{fname}", os.O_RDONLY, dir_fd=parent)
                    try:
                        pids = [int(p) for p in os.read(fd, 1 << 20).split()]
                    finally:
                        os.close(fd)
                except OSError:
                    continue
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass

    def _remove_v2(self, deadline: float) -> None:
        while True:
            left = False
            for dirpath, _dirs, _files in os.walk(self.v2, topdown=False):   # cgroups the sandbox made, then ours
                try:
                    os.rmdir(dirpath)
                except FileNotFoundError:
                    pass
                except OSError:
                    left = True
            if not left:
                return
            if time.monotonic() > deadline:
                self.notes.append(f"cgroup {self.v2} not removed")
                return
            self.kill_all()
            time.sleep(0.02)

    def remove(self) -> None:
        deadline = time.monotonic() + 5
        if self.v2 is not None:
            self._remove_v2(deadline)
        for parent, name, _ in self.made:
            while True:
                try:
                    os.rmdir(name, dir_fd=parent)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        self.notes.append(f"cgroup {name} not removed")
                        break
                    self.kill_all()
                    time.sleep(0.02)
            os.close(parent)


# ------------------------------------------------------------------------------------------------ the launcher
def _userns_fd_for(uid: int, gid: int) -> int:
    """An fd on a user namespace mapping uid/gid 0 to the host uid/gid given: the idmapping for bound paths."""
    r1, w1 = os.pipe()
    r2, w2 = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r1)
            os.close(w2)
            _unshare(CLONE_NEWUSER)
            os.write(w1, b"u")
            os.read(r2, 1)
        finally:
            os._exit(0)
    os.close(w1)
    os.close(r2)
    try:
        if os.read(r1, 1) != b"u":
            raise SetupError("could not create the idmapping user namespace")
        _write(f"/proc/{pid}/uid_map", f"0 {uid} 1\n")
        _write(f"/proc/{pid}/setgroups", "deny")
        _write(f"/proc/{pid}/gid_map", f"0 {gid} 1\n")
        return os.open(f"/proc/{pid}/ns/user", os.O_RDONLY | os.O_CLOEXEC)
    finally:
        os.write(w2, b"x")
        os.close(w2)
        os.close(r1)
        os.waitpid(pid, 0)


class _Setup:
    """Runs in pid 1 of the sandbox (C1): builds the new root and leaves it; everything below happens in the
    sandbox's own mount namespace."""

    def __init__(self, spec: dict, priv: bool, sandbox_uid: int | None, idmap_fd: int | None,
                 host_root: bool = True):
        self.spec, self.priv, self.uid, self.idmap_fd = spec, priv, sandbox_uid, idmap_fd
        self.host_root = host_root                        # unprivileged mode: is the command's uid host uid 0?
        self.notes: list[str] = []

    # paths: sources are host paths seen under /oldroot, targets under /newroot
    @staticmethod
    def src(path: str) -> str:
        return "/oldroot" + path if path != "/" else "/oldroot"

    @staticmethod
    def dst(path: str) -> str:
        path = os.path.normpath("/" + path)
        return "/newroot" + path if path != "/" else "/newroot"

    def _create(self, fn, *args, **kw):
        """Create a mount point. Inside an earlier writable bind (idmapped: host 0 <-> the sandbox uid) pid 1's
        fsuid 0 has no mapping and the kernel answers EOVERFLOW; the mount point is then created as the sandbox uid,
        which lands on disk as root, like everything the command itself creates there (bwrap creates these as the
        calling user)."""
        try:
            return fn(*args, **kw)
        except OSError as exc:
            if exc.errno != errno.EOVERFLOW or self.uid is None:
                raise
        _libc.setfsgid(self.uid)
        _libc.setfsuid(self.uid)
        try:
            return fn(*args, **kw)
        finally:
            _libc.setfsuid(0)
            _libc.setfsgid(0)

    def _ensure_dir(self, target: str, mode=0o755):
        if os.path.isdir(target):
            return
        if os.path.lexists(target) and not os.path.isdir(target):
            raise SetupError(f"Can't create directory at {target[8:] or '/'}: not a directory")
        self._create(os.makedirs, target, mode=mode, exist_ok=True)

    def _ensure_file(self, target: str):
        if os.path.lexists(target):
            if os.path.isdir(target):
                raise SetupError(f"Can't bind a file over the directory {target[8:]}")
            return
        self._ensure_dir(os.path.dirname(target))
        os.close(self._create(os.open, target, os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC, 0o444))

    def bind(self, source: str, target: str, *, readonly: bool, devices: bool, missing_ok: bool):
        src = self.src(source)
        if not os.path.lexists(src):
            if missing_ok:
                return
            raise SetupError(f"Can't find source path {source}: No such file or directory")
        dst = self.dst(target)
        if os.path.isdir(src):
            self._ensure_dir(dst)
        else:
            self._ensure_file(dst)
        idmapped = False
        if self.idmap_fd is not None:
            idmapped = self._idmapped_bind(src, dst, readonly=readonly, devices=devices)
        if not idmapped:
            _mount(src, dst, None, MS_BIND | MS_REC | MS_SILENT)
        flags = MOUNT_ATTR_NOSUID | (0 if devices else MOUNT_ATTR_NODEV) | (MOUNT_ATTR_RDONLY if readonly else 0)
        _mount_setattr(dst, recursive=True, set_=flags)

    def _idmapped_bind(self, src: str, dst: str, *, readonly: bool, devices: bool) -> bool:
        """Clone the tree, idmap host 0 <-> the sandbox uid on it (recursively when every submount's filesystem
        allows it, else on its top mount), attach it. False when the filesystem refuses idmapping."""
        try:
            fd = _open_tree(src, OPEN_TREE_CLONE | OPEN_TREE_CLOEXEC | AT_RECURSIVE)
        except OSError as exc:
            self.notes.append(f"open_tree {src[8:]}: {exc}")
            return False
        try:
            attrs = MOUNT_ATTR_IDMAP | MOUNT_ATTR_NOSUID | (0 if devices else MOUNT_ATTR_NODEV) | \
                (MOUNT_ATTR_RDONLY if readonly else 0)
            for recursive in (True, False):
                try:
                    _mount_setattr(fd, recursive=recursive, set_=attrs, userns_fd=self.idmap_fd)
                    break
                except OSError:
                    continue
            else:
                self.notes.append(f"idmap refused for {src[8:] or '/'}: plain bind")
                return False
            _move_mount(fd, dst)
            return True
        finally:
            os.close(fd)

    def tmpfs(self, target: str, size: int | None, perms: int | None, uid_owned=True):
        dst = self.dst(target)
        self._ensure_dir(dst)
        mb = self.spec.get("tmpfs_mb") or 1024
        data = f"mode={perms if perms is not None else 0o755:o},size={size if size else str(mb) + 'm'}"
        if self.priv and uid_owned and self.uid is not None:
            data += f",uid={self.uid},gid={self.uid}"
        _mount("tmpfs", dst, "tmpfs", MS_NOSUID | MS_NODEV | MS_SILENT, data)

    def proc(self, target: str):
        dst = self.dst(target)
        self._ensure_dir(dst)
        _mount("proc", dst, "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_SILENT)
        if self._command_is_host_root():
            for sub in PROC_COVER:
                path = f"{dst}/{sub}"
                if os.path.lexists(path):
                    _mount(path, path, None, MS_BIND | MS_REC | MS_SILENT)
                    _mount_setattr(path, recursive=True, set_=MOUNT_ATTR_RDONLY | MOUNT_ATTR_NOSUID |
                                   MOUNT_ATTR_NODEV)

    def _command_is_host_root(self) -> bool:
        if self.priv:
            return False                                  # the command runs as the unprivileged sandbox uid
        # decided by the monitor before the root moved (launch): here, between the two pivots, there is no /proc
        # to read the id map from, and "unknown" would cover /proc/sys etc. in every unprivileged sandbox, which
        # makes the proc not fully visible and so forbids mounting a proc in a sandbox nested inside this one
        return self.host_root

    def dev(self, target: str):
        dst = self.dst(target)
        self._ensure_dir(dst)
        _mount("tmpfs", dst, "tmpfs", MS_NOSUID | MS_NODEV | MS_SILENT, "mode=0755,size=1m")
        for node in DEV_NODES:
            host = f"/oldroot/dev/{node}"
            if os.path.exists(host):
                self._ensure_file(f"{dst}/{node}")
                _mount(host, f"{dst}/{node}", None, MS_BIND | MS_SILENT)
                _mount_setattr(f"{dst}/{node}", recursive=False, set_=MOUNT_ATTR_NOSUID)
        for name, link in (("stdin", "/proc/self/fd/0"), ("stdout", "/proc/self/fd/1"),
                           ("stderr", "/proc/self/fd/2"), ("fd", "/proc/self/fd"), ("core", "/proc/kcore")):
            os.symlink(link, f"{dst}/{name}")
        os.mkdir(f"{dst}/shm")
        shm = "mode=1777,size=64m" + (f",uid={self.uid},gid={self.uid}" if self.priv and self.uid else "")
        _mount("tmpfs", f"{dst}/shm", "tmpfs", MS_NOSUID | MS_NODEV | MS_SILENT, shm)
        os.mkdir(f"{dst}/pts")
        try:
            _mount("devpts", f"{dst}/pts", "devpts", MS_NOSUID | MS_NOEXEC | MS_SILENT,
                   "newinstance,ptmxmode=0666,mode=620")
            os.symlink("pts/ptmx", f"{dst}/ptmx")
        except OSError as exc:
            self.notes.append(f"devpts: {exc}")
        if self.spec.get("ro_root", True):
            # the /dev tmpfs itself is part of the read-only root (in unprivileged mode it belongs to the command's
            # uid, which could otherwise fill it with files); /dev/shm and /dev/pts are their own mounts
            _mount_setattr(dst, recursive=False, set_=MOUNT_ATTR_RDONLY)

    def symlink(self, link_target: str, where: str):
        dst = self.dst(where)
        if os.path.lexists(dst):
            if os.path.islink(dst) and os.readlink(dst) == link_target:
                return
            raise SetupError(f"Can't make symlink at {where}: File exists")
        self._ensure_dir(os.path.dirname(dst))
        os.symlink(link_target, dst)

    def remount_ro(self, target: str):
        _mount_setattr(self.dst(target), recursive=True, set_=MOUNT_ATTR_RDONLY)

    def run_ops(self):
        for op in self.spec["ops"]:
            kind = op[0]
            try:
                if kind in ("ro-bind", "bind", "dev-bind", "ro-bind-try", "bind-try", "dev-bind-try"):
                    self.bind(op[1], op[2], readonly=kind.startswith("ro-"), devices=kind.startswith("dev-"),
                              missing_ok=kind.endswith("-try"))
                elif kind == "tmpfs":
                    opts = op[2] if len(op) > 2 else {}
                    self.tmpfs(op[1], opts.get("size"), opts.get("perms"))
                elif kind == "proc":
                    self.proc(op[1])
                elif kind == "dev":
                    self.dev(op[1])
                elif kind == "symlink":
                    self.symlink(op[1], op[2])
                elif kind == "remount-ro":
                    self.remount_ro(op[1])
                elif kind == "dir":
                    opts = op[2] if len(op) > 2 else {}
                    self._ensure_dir(self.dst(op[1]), opts.get("perms") or 0o755)
                else:
                    raise SetupError(f"unknown operation {kind}")
            except OSError as exc:
                raise SetupError(f"{kind} {' '.join(map(str, op[1:3]))}: {exc.strerror or exc}") from None


def _reset_signals():
    for sig in (signal.SIGPIPE, signal.SIGXFSZ, signal.SIGXCPU, signal.SIGINT, signal.SIGTERM, signal.SIGHUP,
                signal.SIGQUIT, signal.SIGUSR1, signal.SIGUSR2, signal.SIGCHLD):
        try:
            signal.signal(sig, signal.SIG_DFL)
        except (OSError, ValueError):
            pass


def _set_rlimits(limits: dict):
    import resource
    table = [("cpu_s", resource.RLIMIT_CPU, 1), ("as_mb", resource.RLIMIT_AS, 1 << 20),
             ("fsize_mb", resource.RLIMIT_FSIZE, 1 << 20), ("nofile", resource.RLIMIT_NOFILE, 1),
             ("nproc", resource.RLIMIT_NPROC, 1)]
    for key, which, unit in table:
        if limits.get(key):
            value = int(limits[key]) * unit
            soft, hard = resource.getrlimit(which)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(which, (value, value))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _exit_code(status: int) -> int:
    code = os.waitstatus_to_exitcode(status)
    return 128 - code if code < 0 else code


def _die(msg: str, code: int = EXIT_SETUP):
    try:
        os.write(2, f"bwrap: {msg}\n".encode(errors="replace"))
    finally:
        os._exit(code)


def _pid1(spec, priv, uid, idmap_fd, go_r, ready_w, last_cap, old_cwd, host_root=True):
    """C1: pid 1 of the sandbox (when the pid namespace is unshared): build the root, start the command, reap."""
    try:
        _prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.read(go_r, 1) != b"g":                       # the monitor died, or refused
            os._exit(EXIT_SETUP)
        os.close(go_r)
        u = spec["unshare"]
        flags = CLONE_NEWNS
        flags |= CLONE_NEWNET if u.get("net") else 0
        flags |= CLONE_NEWIPC if u.get("ipc") else 0
        flags |= CLONE_NEWUTS if u.get("uts") else 0
        flags |= CLONE_NEWCGROUP if u.get("cgroup") else 0
        _unshare(flags)
        if u.get("net"):
            _lo_up()
        if spec.get("hostname"):
            socket.sethostname(spec["hostname"])
        _mount(None, "/", None, MS_REC | MS_PRIVATE | MS_SILENT)
        # bubblewrap's dance: a tmpfs as the staging root, the host root under /oldroot, the sandbox at /newroot
        _mount("tmpfs", "/tmp", "tmpfs", MS_NOSUID | MS_NODEV | MS_SILENT, "mode=0755,size=1m")
        os.mkdir("/tmp/newroot", 0o755)
        os.mkdir("/tmp/oldroot", 0o755)
        _mount("tmpfs", "/tmp/newroot", "tmpfs", MS_NOSUID | MS_NODEV | MS_SILENT, "mode=0755,size=16m")
        os.chdir("/tmp")
        _pivot_root("/tmp", "/tmp/oldroot")
        os.chdir("/")
        proc_fd = None
        if priv and spec.get("inside_uid") is not None:
            # a private proc of this pid namespace, kept open, to write the command's id maps after /oldroot goes
            os.mkdir("/stage_proc")
            _mount("proc", "/stage_proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_SILENT)
            proc_fd = os.open("/stage_proc", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        setup = _Setup(spec, priv, uid, idmap_fd, host_root)
        setup.run_ops()
        if idmap_fd is not None:
            os.close(idmap_fd)
        _mount("oldroot", "/oldroot", None, MS_REC | MS_PRIVATE | MS_SILENT)
        _umount2("/oldroot", MNT_DETACH)
        os.chdir("/newroot")
        _pivot_root(".", ".")
        _umount2(".", MNT_DETACH)
        os.chdir("/")
        if spec.get("ro_root", True):
            _mount("/", "/", None, MS_REMOUNT | MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV | MS_SILENT)
        workdir = spec.get("chdir")
        if workdir is None:
            workdir = old_cwd if old_cwd and os.path.isdir(old_cwd) else "/"
        if setup.notes:
            os.write(ready_w, json.dumps({"notes": setup.notes}).encode())
        os.close(ready_w)
    except SetupError as exc:
        _die(str(exc))
    except OSError as exc:
        _die(f"setup failed: {exc}")
    # ---- the command (C2)
    sync_r, sync_w = os.pipe()
    back_r, back_w = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.close(sync_w)
            os.close(back_r)
            if spec.get("die_with_parent") and not spec["unshare"].get("pid"):
                _prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
            if priv:
                os.setgroups([])
                if spec.get("inside_uid") is not None:
                    _unshare(CLONE_NEWUSER)
                    os.write(back_w, b"u")
                    if os.read(sync_r, 1) != b"m":
                        os._exit(EXIT_SETUP)
                    inside = int(spec["inside_uid"])
                    os.setresgid(inside, inside, inside)
                    _caps_drop_all(last_cap)
                    os.setresuid(inside, inside, inside)
                else:
                    _caps_drop_all(last_cap)
                    os.setresgid(uid, uid, uid)
                    os.setresuid(uid, uid, uid)
            else:
                _caps_drop_all(last_cap)
            _capset_zero()
            _verify_no_caps()
            _prctl(PR_SET_NO_NEW_PRIVS, 1)
            _set_rlimits(spec.get("limits") or {})
            if spec.get("new_session"):
                os.setsid()
            try:
                os.chdir(workdir)
            except OSError as exc:
                _die(f"Can't chdir to {workdir}: {exc.strerror}")
            _reset_signals()
            argv = spec["argv"]
            env = spec.get("env") or {}
            try:
                _new_session_keyring()
            except OSError as exc:
                if spec.get("seccomp"):
                    _die(f"cannot give the command a fresh session keyring: {exc}")
            if spec.get("seccomp"):
                _install_seccomp(spec["seccomp"])          # last: everything above still needs the full kernel
            try:
                os.execvpe(argv[0], argv, env)
            except OSError as exc:
                _die(f"execvp {argv[0]}: {exc.strerror}")
        except BaseException as exc:                       # noqa: BLE001 - nothing may escape a forked child
            _die(f"starting the command failed: {exc}")
    os.close(sync_r)
    os.close(back_w)
    if priv and spec.get("inside_uid") is not None:
        try:
            if os.read(back_r, 1) == b"u":
                _write(f"{child}/uid_map", f"{spec['inside_uid']} {uid} 1\n", dir_fd=proc_fd)
                _write(f"{child}/setgroups", "deny", dir_fd=proc_fd)
                _write(f"{child}/gid_map", f"{spec['inside_uid']} {uid} 1\n", dir_fd=proc_fd)
                os.write(sync_w, b"m")
        except OSError as exc:
            os.kill(child, signal.SIGKILL)
            _die(f"writing the command's id maps failed: {exc}")
        os.close(proc_fd)
    os.close(sync_w)
    os.close(back_r)
    # pid 1 holds the caller's environment (bwrap semantics: the shim inherits it before --clearenv applies to the
    # command). The command already cannot read /proc/1/environ (it has no capabilities; commoncap refuses), and
    # a non-dumpable pid 1 additionally needs CAP_SYS_PTRACE in the caller's namespace. The command forked before
    # this, and exec resets dumpability anyway.
    _prctl(PR_SET_DUMPABLE, 0)
    # init: forward termination signals to the command, reap everything, leave with the command's status
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(sig, lambda s, _f: _forward(child, s))
    while True:
        try:
            pid, status = os.wait()
        except ChildProcessError:
            os._exit(EXIT_SETUP)
        if pid == child:
            os._exit(_exit_code(status))


def _forward(pid, sig):
    try:
        os.kill(pid, sig)
    except OSError:
        pass


def launch(spec: dict) -> int:
    """P0, the monitor: runs in the caller's process (the shim), never inside the sandbox."""
    priv = privileged()
    if spec.get("die_with_parent"):
        parent = os.getppid()
        _prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != parent:                        # orphaned before the death signal was armed
            return EXIT_SETUP
    # sources are resolved on the host, before anything moves (as bwrap does): absolute links inside a source path
    # would otherwise resolve against the staging root
    ops = []
    for op in spec["ops"]:
        if op[0] in ("ro-bind", "bind", "dev-bind", "ro-bind-try", "bind-try", "dev-bind-try"):
            src = os.path.realpath(op[1])
            if not os.path.lexists(src) and not op[0].endswith("-try"):
                raise SetupError(f"Can't find source path {op[1]}: No such file or directory")
            ops.append([op[0], src, op[2]])
        else:
            ops.append(list(op))
    spec = {**spec, "ops": ops}
    with open("/proc/sys/kernel/cap_last_cap") as f:
        last_cap = int(f.read())
    uid = None
    if priv:
        uid = int(spec.get("sandbox_uid") or (100_000_000 + os.getpid()))
        if uid == 0:
            raise SetupError("the sandbox uid must not be 0")
    limits = spec.get("limits") or {}
    record = {"version": VERSION, "mode": "privileged" if priv else "unprivileged", "sandbox_uid": uid,
              "argv": spec["argv"], "ops": ops, "unshare": spec["unshare"], "limits": limits,
              "env_keys": sorted((spec.get("env") or {}).keys()), "started": time.time()}
    started_mono = time.monotonic()                       # durations never come from the settable wall clock
    strict = bool(spec.get("strict"))
    record["strict"] = strict
    # privileged or not: a non-root caller can have a delegated cgroup v2 subtree (Cgroups, _v2_base). Made before
    # the monitor enters its user namespace; the kernel checks the cgroup files against the same host uid after it.
    if spec.get("seccomp"):
        seccomp_program(None, spec["seccomp"])            # unknown machine / profile: refused before anything runs
    record["seccomp"] = spec.get("seccomp") or ""
    cg = Cgroups(f"swm2-sbx-{os.getpid()}", limits)
    if strict and cg.missing:
        cg.remove()
        raise SetupError(_unenforced(cg))
    if strict and not spec.get("unlimited"):
        absent = [k for k in ("mem_mb", "pids") if not limits.get(k)]
        if absent:
            # fail closed (audit round 2): "no limit" must be said (unlimited), it is never what a zero means
            cg.remove()
            raise SetupError(f"strict: no cgroup limit was requested for {absent} and the spec is not marked "
                             "unlimited; refusing to start a sandbox without it")
    idmap_fd = None
    host_root = True
    try:
        if priv:
            idmap_fd = _userns_fd_for(uid, uid)
        elif any(spec["unshare"].values()) or ops:
            # Unprivileged: a user namespace is what allows the mount namespace (bubblewrap's unprivileged mode).
            euid, egid = os.geteuid(), os.getegid()
            _unshare(CLONE_NEWUSER)
            _write("/proc/self/uid_map", f"{euid} {euid} 1\n")
            _write("/proc/self/setgroups", "deny")
            _write("/proc/self/gid_map", f"{egid} {egid} 1\n")
        if not priv:
            try:
                host_root = any(inside <= os.geteuid() < inside + n and outside == 0
                                for inside, outside, n in _uid_map_self())
            except OSError:
                host_root = True
        if spec["unshare"].get("pid"):
            _unshare(CLONE_NEWPID)
        go_r, go_w = os.pipe()
        ready_r, ready_w = os.pipe()
        old_cwd = None
        try:
            old_cwd = os.getcwd()
        except OSError:
            pass
        child = os.fork()
        if child == 0:
            os.close(go_w)
            os.close(ready_r)
            _pid1(spec, priv, uid, idmap_fd, go_r, ready_w, last_cap, old_cwd, host_root)
            os._exit(EXIT_SETUP)
        os.close(go_r)
        os.close(ready_w)
        if idmap_fd is not None:
            os.close(idmap_fd)
            idmap_fd = None
        try:
            cg.add(child)
        except OSError as exc:
            if priv and cg.v2 is None:
                raise                                     # cgroup v1, as before: a setup error in every mode
            cg.missing = sorted(cg.want)
            cg.notes.append(f"cannot move the sandbox into its cgroup: {exc}")
        record["cgroup_notes"] = cg.notes
        record["cgroup_settings"] = cg.settings()
        if strict and cg.missing:
            os.kill(child, signal.SIGKILL)                # it is still waiting for "g": nothing has run
            os.waitpid(child, 0)
            raise SetupError(_unenforced(cg))
        os.write(go_w, b"g")
        os.close(go_w)
        killed = {"signal": None}

        def on_signal(sig, _frame):
            killed["signal"] = sig
            try:
                os.kill(child, signal.SIGKILL)
            except OSError:
                pass
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, on_signal)
        wall = limits.get("wall_s")
        deadline = time.monotonic() + float(wall) if wall else None
        pidfd = os.pidfd_open(child)
        timed_out = False
        while True:
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([pidfd], [], [], left)
            if ready:
                break
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                os.kill(child, signal.SIGKILL)
                deadline = None
        _, status = os.waitpid(child, 0)
        os.close(pidfd)
        notes = os.read(ready_r, 1 << 16)
        os.close(ready_r)
        if notes:
            try:
                record["setup_notes"] = json.loads(notes).get("notes")
            except ValueError:
                pass
        code = EXIT_TIMEOUT if timed_out else (128 + killed["signal"] if killed["signal"] else _exit_code(status))
        record.update(exit_code=code, timed_out=timed_out, wall_s=round(time.monotonic() - started_mono, 3))
        record["cgroup"] = cg.stats()
        return code
    finally:
        if idmap_fd is not None:
            os.close(idmap_fd)
        cg.kill_all()
        cg.remove()
        if priv and spec.get("strip_setuid", True):
            record["setuid_stripped"] = _strip_setuid([op[1] for op in ops if op[0] in ("bind", "dev-bind",
                                                                                     "bind-try", "dev-bind-try")])
        if spec.get("record_dir"):
            try:
                os.makedirs(spec["record_dir"], exist_ok=True)
                path = os.path.join(spec["record_dir"], f"nsbox-{os.getpid()}-{int(time.time() * 1000)}.json")
                with open(path, "w") as f:
                    json.dump(record, f, indent=1, default=str)
            except OSError:
                pass


def _unenforced(cg: "Cgroups") -> str:
    return (f"cannot enforce the requested cgroup limit(s) {sorted(set(cg.missing))} "
            f"({'; '.join(cg.notes) or 'no detail'}); refusing to start (strict)")


def _strip_setuid(roots: list[str], max_entries: int = 200_000) -> list[str]:
    """A sandboxed process owns (through the idmapping) the root-owned files of its writable binds, so it could
    leave a setuid-root program behind for the host. After the run, every setuid/setgid bit under a writable bind
    is removed. A bind of the whole root (hermit's transparent `--dev-bind / /`) is not walked."""
    stripped, seen = [], 0
    for root in roots:
        if root in ("/", "") or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            for name in filenames + dirnames:
                seen += 1
                if seen > max_entries:
                    return stripped + ["<walk cap reached>"]
                path = os.path.join(dirpath, name)
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if not stat.S_ISLNK(st.st_mode) and st.st_mode & (stat.S_ISUID | stat.S_ISGID):
                    try:
                        os.chmod(path, stat.S_IMODE(st.st_mode) & ~(stat.S_ISUID | stat.S_ISGID),
                                 follow_symlinks=False)
                        stripped.append(path)
                    except OSError:
                        pass
    return stripped


def main_spec(spec: dict) -> int:
    """Launch one engine spec in this process and return the exit status (setup errors: 1, as ``main``)."""
    try:
        return launch(spec)
    except (SetupError, OSError) as exc:
        print(f"bwrap: {exc}", file=sys.stderr)
        return EXIT_SETUP


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv[:1] == ["--spec-fd"]:
            fd = int(argv[1])
            with os.fdopen(fd, "r") as f:
                spec = {**default_spec(), **json.load(f)}
            spec["env"] = {k: v for k, v in (spec.get("env") or {}).items() if not k.startswith(CONTROL_PREFIX)}
        else:
            spec = parse_bwrap(argv)
        return launch(spec)
    except SetupError as exc:
        print(f"bwrap: {exc}", file=sys.stderr)
        return EXIT_SETUP
    except OSError as exc:
        print(f"bwrap: {exc}", file=sys.stderr)
        return EXIT_SETUP


if __name__ == "__main__":
    sys.exit(main())
