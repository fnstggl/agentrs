"""WS-REV2 (REV_PHASE3_FINAL): channels left open AFTER the learner process's own restriction
(learners.remote_host.restrict: Landlock + the seccomp filter of WS-P3B round 2), beyond the ones WS-REV probed
(UNIX / abstract / UDP / TCP / kill, all closed now). Run as a fresh `python -I -B` process with a temporary home; it
calls `restrict()` exactly as remote_host.main does, then tries:
* SysV IPC: msgget / shmget / semget (IPC_PRIVATE): process-external channels not mediated by Landlock or the filter;
* POSIX message queue: mq_open("/rev2probe"): likewise;
* io_uring_setup: io_uring operations (IORING_OP_SOCKET / CONNECT) are not seen by a seccomp filter;
* reading the parent's environment (/proc/<ppid>/environ) and a file outside the read set (must be denied).
It never touches the sealed root. Prints one JSON line.

usage: python -I -B o2_channel_probe.py <crucible6/src> <temporary home> <a readable file outside the read set>"""
import ctypes
import json
import os
import sys

src, home, outside = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.realpath(src))
from crucible6.learners import remote_host as RH  # noqa: E402  (standard library only at import)

os.chdir(home)
abi = RH.restrict(src, home)
libc = ctypes.CDLL(None, use_errno=True)
out = {"landlock_abi": abi}


def res(rc):
    if rc < 0:
        e = ctypes.get_errno()
        import errno
        return f"denied: {errno.errorcode.get(e, e)}"
    return "ok"


IPC_PRIVATE, IPC_CREAT, IPC_RMID = 0, 0o1000, 0
q = libc.msgget(IPC_PRIVATE, IPC_CREAT | 0o600)
out["sysv_msgget"] = res(q)
if q >= 0:
    libc.msgctl(q, IPC_RMID, None)
s = libc.shmget(IPC_PRIVATE, 4096, IPC_CREAT | 0o600)
out["sysv_shmget"] = res(s)
if s >= 0:
    libc.shmctl(s, IPC_RMID, None)
m = libc.semget(IPC_PRIVATE, 1, IPC_CREAT | 0o600)
out["sysv_semget"] = res(m)
if m >= 0:
    libc.semctl(m, 0, IPC_RMID)
try:
    rt = ctypes.CDLL("librt.so.1", use_errno=True)
    rt.mq_open.restype = ctypes.c_int
    mq = rt.mq_open(b"/rev2probe", os.O_CREAT | os.O_RDWR, 0o600, None)
    out["posix_mq_open"] = res(mq)
    if mq >= 0:
        rt.mq_close(mq)
        rt.mq_unlink(b"/rev2probe")
except OSError as e:
    out["posix_mq_open"] = f"no librt: {e}"


class _Params(ctypes.Structure):
    _fields_ = [("pad", ctypes.c_uint8 * 120)]


p = _Params()
fd = libc.syscall(425, 4, ctypes.byref(p))          # io_uring_setup(entries, params)
out["io_uring_setup"] = res(fd)
if fd >= 0:
    os.close(fd)
for name, path in (("parent_environ", f"/proc/{os.getppid()}/environ"), ("outside_read_set", outside)):
    try:
        with open(path, "rb") as f:
            f.read(1)
        out[name] = "ok"
    except OSError as e:
        import errno
        out[name] = f"denied: {errno.errorcode.get(e.errno, e.errno)}"
print(json.dumps(out, sort_keys=True), flush=True)
