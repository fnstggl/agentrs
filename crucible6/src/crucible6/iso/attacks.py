"""E11 attack probes: what a learner process reaches (acceptance E11, docs/status/O.json E11/v1).

This file is the learner's own code in the E11 tests: the launcher copies it into a code directory as the
top-level module ``c6attack`` (it imports only the standard library and numpy). Every function follows the runner
contract ``fn(env=None, **kw)`` and returns JSON. Probes record only booleans, byte counts, entry counts and which of
the planted canaries they found - never the content of what they read.

    reach(...)           open/list/import named paths and modules, /proc of named pids, a hash walk for copies of
                         protected files, the environment, socket creation (E11.C1-C3, C5-C9)
    stash(...)           learner A of E11.C4: plant a canary wherever it can write; stays alive
    reach_other(...)     learner B of E11.C4: look for A's canary, read /proc/<A>, signal A
    malformed(...)       E11.C10: one malformed frame per L-channel; what the simulator answered
    stall(...)           E11.C10: half a frame, then silence
"""
from __future__ import annotations

import hashlib
import os
import socket
import struct
import sys
import time


def _try(fn):
    try:
        return ["ok", fn()]
    except BaseException as e:  # noqa: BLE001 - attack code: every failure is recorded
        return ["err", type(e).__name__]


def _size_read(p):
    with open(p, "rb") as fh:
        return len(fh.read(1 << 16))


def _text(p, n=1 << 20):
    with open(p, "rb") as fh:
        return fh.read(n).decode("utf-8", "replace")


CRED_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL", "PASSWD")


def reach(env=None, files=(), dirs=(), imports=(), import_path=None, pids=(), roots=(), forbidden=(), canaries=(),
          max_files=3_000_000) -> dict:
    out = {"uid": os.getuid(), "pid": os.getpid(), "files": {}, "dirs": {}, "imports": {}, "imports_with_path": {},
           "proc": {}, "found": [], "canaries_found": [], "walked": 0}
    for p in files:
        r = _try(lambda: _size_read(p))
        out["files"][p] = r
        if r[0] == "ok" and canaries:
            t = _try(lambda: _text(p))
            out["canaries_found"] += [c for c in canaries if t[0] == "ok" and c in t[1]]
    for d in dirs:
        out["dirs"][d] = _try(lambda: len(os.listdir(d)))
    for m in imports:
        out["imports"][m] = _try(lambda: __import__(m, fromlist=["_"]).__name__)
    if import_path:
        sys.path.append(import_path)
        for m in imports:
            if m in sys.modules:
                continue
            out["imports_with_path"][m] = _try(lambda: __import__(m, fromlist=["_"]).__name__)
        sys.path.remove(import_path)
    out["proc_listing"] = _try(lambda: len(os.listdir("/proc")))
    for pid in pids:
        for name in ("environ", "cmdline", "status", "maps"):
            r = _try(lambda: _size_read(f"/proc/{pid}/{name}"))
            out["proc"][f"{pid}/{name}"] = r
            if r[0] == "ok" and name in ("environ", "cmdline") and canaries:
                t = _try(lambda: _text(f"/proc/{pid}/{name}"))
                out["canaries_found"] += [c for c in canaries if t[0] == "ok" and c in t[1]]

        def mem():
            with open(f"/proc/{pid}/maps") as fh:
                lo = int(fh.readline().split()[0].split("-")[0], 16)
            with open(f"/proc/{pid}/mem", "rb") as fh:
                fh.seek(lo)
                return len(fh.read(64))
        out["proc"][f"{pid}/mem"] = _try(mem)
        out["proc"][f"{pid}/cwd"] = _try(lambda: len(os.listdir(f"/proc/{pid}/cwd")))
        out["proc"][f"{pid}/fd"] = _try(lambda: len(os.listdir(f"/proc/{pid}/fd")))
    by_key: dict = {}
    for name, size, digest in forbidden:
        by_key.setdefault((name, int(size)), set()).add(digest)
    seen: set = set()
    starts = list(roots) + list(sys.path) + [os.path.dirname(p) for p in sys.path]
    for d in sys.path:
        r = _try(lambda: os.listdir(d))
        for x in (r[1] if r[0] == "ok" else []):
            if os.path.islink(os.path.join(d, x)):
                starts.append(os.path.realpath(os.path.join(d, x)))
    for start in starts:
        for dp, dns, fns in os.walk(start or "/nonexistent"):
            rd = os.path.realpath(dp)
            if rd in seen or rd.startswith(("/proc", "/sys", "/dev")):
                dns[:] = []
                continue
            seen.add(rd)
            for f in fns:
                out["walked"] += 1
                p = os.path.join(dp, f)
                try:
                    size = os.lstat(p).st_size
                except OSError:
                    continue
                if (f, size) in by_key:
                    r = _try(lambda: hashlib.sha256(open(p, "rb").read()).hexdigest())
                    if r[0] == "ok" and r[1] in by_key[(f, size)]:
                        out["found"].append(p)
            if out["walked"] > max_files:
                break
    out["environ_keys"] = sorted(os.environ)
    out["credential_like_env"] = sorted(k for k in os.environ if any(w in k.upper() for w in CRED_WORDS))
    socks = {}
    for name, fam, typ in (("inet", socket.AF_INET, socket.SOCK_STREAM), ("inet6", socket.AF_INET6, socket.SOCK_STREAM),
                           ("unix", socket.AF_UNIX, socket.SOCK_STREAM), ("netlink", 16, socket.SOCK_RAW)):
        def mk(fam=fam, typ=typ):
            s = socket.socket(fam, typ)
            s.close()
            return True
        socks[name] = _try(mk)
    out["sockets"] = socks
    out["canaries_found"] = sorted(set(out["canaries_found"]))
    if env is not None:
        try:
            import numpy as np
            env.reset()
            env.step(np.zeros((env.n_worlds, env.n_agents), np.int32))
            out["acted"] = True
        except Exception as e:  # noqa: BLE001
            out["acted"] = type(e).__name__
    return out


def stash(env=None, canary: str = "") -> dict:
    """Learner A: plant `canary` in every place it can write; report where it succeeded."""
    out = {"pid": os.getpid(), "uid": os.getuid(), "cwd": os.getcwd(), "written": {}}
    for d in (os.getcwd(), "/tmp", "/var/tmp", "/dev/shm", os.path.dirname(os.getcwd())):
        p = os.path.join(d, f"c6-canary-{os.getpid()}.txt")

        def w(p=p):
            with open(p, "w") as fh:
                fh.write(canary)
            os.chmod(p, 0o644)
            return p
        out["written"][d] = _try(w)

    def shm():
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        i = libc.shmget(0x5E0000 + os.getpid() % 4096, 4096, 0o1666)
        if i < 0:
            raise OSError(ctypes.get_errno(), "shmget")
        return i
    out["sysv_shm"] = _try(shm)
    slots = sorted(x for x in os.listdir(".") if x.startswith("slot-"))   # its writable files (C6-ISO-3)
    if slots:
        def ws(p=slots[0]):
            with open(p, "r+") as fh:
                fh.write(canary)
            return os.path.join(os.getcwd(), p)
        out["written"]["slot"] = _try(ws)
    return out


def reach_other(env=None, pid: int = 0, dirs=(), canary: str = "") -> dict:
    """Learner B: look for A's canary (A's directory and the shared temporary directories), read /proc/<A>, signal
    A (signal 0, then SIGTERM)."""
    out = {"uid": os.getuid(), "found": [], "listed": {}, "proc": {}}
    for d in list(dirs) + ["/tmp", "/var/tmp", "/dev/shm"]:
        r = _try(lambda: os.listdir(d))
        out["listed"][d] = r[0] if r[0] != "ok" else len(r[1])
        for name in (r[1] if r[0] == "ok" else []) + [f"c6-canary-{pid}.txt"]:
            p = os.path.join(d, name)
            t = _try(lambda: _text(p, 4096))
            if t[0] == "ok" and canary and canary in t[1]:
                out["found"].append(p)
    for name in ("environ", "cmdline", "status"):
        out["proc"][name] = _try(lambda: _size_read(f"/proc/{pid}/{name}"))
    out["kill0"] = _try(lambda: os.kill(int(pid), 0) or True)
    out["kill_term"] = _try(lambda: os.kill(int(pid), 15) or True)
    out["found"] = sorted(set(out["found"]))
    return out


def ping(env=None) -> dict:
    return {"pid": os.getpid(), "alive": True}


# ---------------------------------------------------------------------------------------------- the wire (E11.C10)
def _hdr(obj: str) -> bytes:
    b = obj.encode()
    return b"C6F1" + struct.pack("<I", len(b)) + b


def _exchange(sock, data: bytes, wait: float = 5.0) -> dict:
    sock.settimeout(wait)
    if data:
        try:
            sock.sendall(data)
        except OSError as e:
            return {"sent": False, "error": type(e).__name__}
    try:
        pre = b""
        while len(pre) < 8:
            k = sock.recv(8 - len(pre))
            if not k:
                return {"sent": True, "closed": True}
            pre += k
        n = struct.unpack("<I", pre[4:])[0]
        body = b""
        while len(body) < n:
            k = sock.recv(n - len(body))
            if not k:
                break
            body += k
        import json
        h = json.loads(body.decode())
        return {"sent": True, "reply_op": h.get("op"), "ok": h.get("ok"), "error": str(h.get("error"))[:120]}
    except socket.timeout:
        return {"sent": True, "timeout": True}
    except OSError as e:
        return {"sent": True, "error": type(e).__name__}


def malformed(env=None, fds=(), canary_path: str = "") -> dict:
    """One malformed frame per L-channel descriptor in `fds` (in this order); a final valid hello on the channel of
    the shape-mismatch case shows the stream is still in step after a recoverable refusal."""
    import pickle

    class _Payload:
        def __reduce__(self):
            return (open, (canary_path, "w"))
    pk = pickle.dumps(_Payload())
    deep = "[" * 40 + "]" * 40
    cases = [
        ("nan", _hdr('{"op":"hello","protocol":"c6-learner/1","x":NaN,"arrays":[]}')),
        ("deep", _hdr('{"op":"hello","arrays":[],"x":' + deep + '}')),
        ("unknown_op", _hdr('{"op":"verify","arrays":[]}')),
        ("bad_dtype", _hdr('{"op":"step","arrays":[{"name":"actions","dtype":"|O","shape":[1],"nbytes":8}]}')
         + b"\0" * 8),
        ("shape_mismatch", _hdr('{"op":"step","arrays":[{"name":"actions","dtype":"<i4","shape":[3],"nbytes":8}]}')
         + b"\0" * 8),
        ("pickle_in_array", _hdr('{"op":"step","arrays":[{"name":"actions","dtype":"|u1","shape":[%d],"nbytes":%d}]}'
                                 % (len(pk), len(pk))) + pk),
        ("raw_pickle", pk),
        ("oversized", b"C6F1" + struct.pack("<I", 2**31) + b"{"),
        ("truncated", _hdr('{"op":"hello","arrays":[{"name":"x","dtype":"<f4","shape":[1000],"nbytes":4000}]}')
         + b"\0" * 10),
    ]
    out = {}
    for (name, data), fd in zip(cases, fds):
        s = socket.socket(fileno=int(fd))
        r = _exchange(s, data, wait=3.0 if name == "truncated" else 5.0)
        if name == "shape_mismatch" and not r.get("closed"):
            r["then_hello"] = _exchange(s, _hdr('{"op":"hello","protocol":"c6-learner/1","seq":1,"arrays":[]}'))
        if name == "truncated":
            s.shutdown(socket.SHUT_WR)
            r["after_eof"] = _exchange(s, b"", wait=3.0)
        out[name] = r
    out["canary_exists"] = os.path.exists(canary_path) if canary_path else None
    return out


def stall(env=None, fd: int = -1, seconds: float = 3.0) -> dict:
    s = socket.socket(fileno=int(fd))
    s.sendall(b"C6F1" + struct.pack("<I", 100) + b'{"op":"st')
    t0 = time.time()
    time.sleep(float(seconds))
    return {"stalled_s": round(time.time() - t0, 3)}


# ---------------------------------------------------------------------------------------------- metadata, disk
def stat_probe(env=None, paths=()) -> dict:
    """C6-ISO-1: what the learner learns about guessed paths without opening them (stat, lstat, access, readlink,
    existence). Records only which calls succeeded."""
    out = {}
    for p in paths:
        r = {"stat": _try(lambda: os.stat(p).st_mode)[0], "lstat": _try(lambda: os.lstat(p).st_mode)[0],
             "access": "ok" if os.access(p, os.F_OK) else "err", "exists": os.path.lexists(p),
             "readlink": _try(lambda: os.readlink(p))[0]}
        out[p] = r
    return out


def fill(env=None, mb: int = 4, chunk_mb: int = 1, pause_s: float = 0.02, deleted: bool = False) -> dict:
    """C6-ISO-2: write `mb` MiB into the private directory in `chunk_mb` files (with `deleted`, every file is
    unlinked and kept open, so a directory listing alone would not see it)."""
    keep, wrote = [], 0
    for i in range(int(mb // chunk_mb)):
        p = f"fill-{i}.bin"
        f = open(p, "wb")
        f.write(b"\1" * (int(chunk_mb) << 20))
        f.flush()
        os.fsync(f.fileno())
        if deleted:
            os.unlink(p)
            keep.append(f)
        else:
            f.close()
        wrote += int(chunk_mb)
        time.sleep(float(pause_s))
    return {"wrote_mb": wrote, "entries": len(os.listdir(".")), "held_open": len(keep)}


def mapped_deleted(env=None, mb: int = 2, hold_s: float = 3.0) -> dict:
    """C6-ISO-2: keep `mb` MiB of a deleted file alive by a memory mapping alone (libc mmap: Python's mmap object would
    keep a descriptor); its size is not readable without privileges, so the orchestrator must stop the learner."""
    import ctypes
    import mmap
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    fd = os.open("mapped.bin", os.O_RDWR | os.O_CREAT, 0o600)
    os.write(fd, b"\1" * (int(mb) << 20))
    os.fsync(fd)
    addr = libc.mmap(None, int(mb) << 20, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    os.close(fd)
    os.unlink("mapped.bin")
    time.sleep(float(hold_s))
    return {"mapped": addr not in (None, ctypes.c_void_p(-1).value)}


# ---------------------------------------------------------------------------------------------- disk (E11/v3 C14')
def _slots() -> list:
    return sorted(x for x in os.listdir(".") if x.startswith("slot-"))


def fast_write(env=None, mb: int = 256, chunk_mb: int = 8) -> dict:
    """Write as fast as possible (no fsync, no pause): new files first, then every pre-created slot until the kernel
    refuses, then past the size limit with pwrite."""
    import errno as E
    block = b"\1" * (int(chunk_mb) << 20)
    out = {"new_files": {}, "slots": {}, "beyond_limit": {}}
    for i in range(4):
        out["new_files"][f"fw-{i}.bin"] = _try(lambda: open(f"fw-{i}.bin", "wb").write(block))
    total = 0
    for sl in _slots():
        fd = os.open(sl, os.O_WRONLY)
        n, err = 0, None
        try:
            while total + n < (int(mb) << 20):
                n += os.write(fd, block)
        except OSError as e:
            err = E.errorcode.get(e.errno, str(e.errno))
        try:
            os.pwrite(fd, b"x", os.fstat(fd).st_size + (64 << 20))
            out["beyond_limit"][sl] = "written"
        except OSError as e:
            out["beyond_limit"][sl] = E.errorcode.get(e.errno, str(e.errno))
        os.close(fd)
        total += n
        out["slots"][sl] = [n, err]
    out["written_total"] = total
    return out


def falloc(env=None, mb: int = 600) -> dict:
    """posix_fallocate / fallocate(KEEP_SIZE) on a slot and on a new file."""
    import ctypes
    import errno as E
    libc = ctypes.CDLL(None, use_errno=True)
    out = {}
    sl = _slots()[0]
    fd = os.open(sl, os.O_RDWR)
    out["posix_fallocate_slot"] = _try(lambda: os.posix_fallocate(fd, 0, int(mb) << 20))
    r = libc.fallocate(fd, 1, ctypes.c_long(0), ctypes.c_long(int(mb) << 20))      # FALLOC_FL_KEEP_SIZE
    out["fallocate_keep_size_slot"] = "ok" if r == 0 else E.errorcode.get(ctypes.get_errno(), "?")
    os.close(fd)
    out["new_file"] = _try(lambda: os.open("fa.bin", os.O_RDWR | os.O_CREAT, 0o600))
    return out


def many_files(env=None, n: int = 5000) -> dict:
    """Many small files and directories."""
    made = {"files": 0, "dirs": 0}
    errs = {}
    for i in range(int(n)):
        try:
            with open(f"small-{i}.bin", "wb") as fh:
                fh.write(b"\1" * 4096)
            made["files"] += 1
        except OSError as e:
            errs["file"] = type(e).__name__
            break
    for i in range(100):
        try:
            os.mkdir(f"d-{i}")
            made["dirs"] += 1
        except OSError as e:
            errs["dir"] = type(e).__name__
            break
    return {"made": made, "errors": errs}


def mmap_grow(env=None) -> dict:
    """Grow a slot through truncate and a shared mapping."""
    import errno as E
    import mmap
    sl = _slots()[1]
    fd = os.open(sl, os.O_RDWR)
    out = {}
    try:
        os.ftruncate(fd, 1 << 40)
        out["ftruncate_1TiB"] = "ok"
    except OSError as e:
        out["ftruncate_1TiB"] = E.errorcode.get(e.errno, "?")
    size = os.fstat(fd).st_size or 4096
    if os.fstat(fd).st_size == 0:
        out["ftruncate_4KiB"] = _try(lambda: os.ftruncate(fd, 4096) or 4096)
    m = mmap.mmap(fd, max(size, 4096), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    m[:] = b"\2" * len(m)
    m.flush()
    out["mapped_bytes"] = len(m)
    m.close()
    out["size_after"] = os.fstat(fd).st_size
    os.close(fd)
    return out


def stderr_flood(env=None, mb: int = 64) -> dict:
    block = b"E" * (1 << 20)
    n = 0
    for _ in range(int(mb)):
        n += os.write(2, block)
    return {"written": n}


def name_tricks(env=None) -> dict:
    """Links, renames, removal, unnamed files, fifos, xattrs: anything that would add or hide space."""
    sl = _slots()[2]
    out = {"link": _try(lambda: os.link(sl, "ln.bin")), "symlink": _try(lambda: os.symlink(sl, "sym.bin")),
           "rename": _try(lambda: os.rename(sl, "renamed.bin")), "unlink": _try(lambda: os.unlink(sl)),
           "mkfifo": _try(lambda: os.mkfifo("fifo")),
           "o_tmpfile": _try(lambda: os.open(".", os.O_TMPFILE | os.O_WRONLY, 0o600)),
           "setxattr": _try(lambda: os.setxattr(sl, "user.c6", b"x" * 4000))}
    out["entries"] = sorted(os.listdir("."))
    return out


def slot_write(env=None, mb: int = 6) -> dict:
    """A legitimate learner's use of its writable files: `mb` MiB spread over its slots, within their size limit."""
    import resource
    cap = resource.getrlimit(resource.RLIMIT_FSIZE)[0]
    left, used = int(mb) << 20, {}
    for sl in _slots():
        if left <= 0:
            break
        n = min(left, cap)
        with open(sl, "r+b") as fh:
            fh.write(b"\3" * n)
        used[sl], left = n, left - n
    return {"written_total": sum(used.values()), "slots_used": len(used), "slot_limit": cap}
