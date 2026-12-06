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


# ---------------------------------------------------------------------------------------------- disk (E11/v4 C14'')
# Write patterns that broke E11/v3's bound by speculative end-of-file preallocation (M3_E11v3_REVIEW), the extending
# write after a trim that a larger extent-size hint turns into a past-EOF allocation, interleaved writes that fragment
# the slots (extent maps), and the routes to allocate without writing (ioctl preallocation, hint removal, reflink).
def _size_limit() -> int:
    import resource
    return resource.getrlimit(resource.RLIMIT_FSIZE)[0]


def _data() -> int:
    return sum(os.lstat(s).st_size for s in _slots())


def append_fill(env=None, chunk: int = 65536) -> dict:
    """A legitimate learner filling its declared capacity: 16 append-only streams, round robin (open, append one
    chunk, close) until the size limit refuses (R's regression pattern)."""
    full, slots, n = set(), _slots(), 0
    while len(full) < len(slots):
        for s in slots:
            if s in full:
                continue
            try:
                with open(s, "ab") as fh:
                    fh.write(b"\1" * int(chunk))
                n += 1
            except OSError:
                full.add(s)
    return {"data": _data(), "appends": n, "size_limit": _size_limit()}


def pwrite_open(env=None, chunk: int = 4096) -> dict:
    """Small-chunk pwrite to every slot with all 16 descriptors open, round robin, to the size limit."""
    lim = _size_limit()
    fds = [os.open(s, os.O_RDWR) for s in _slots()]
    off = 0
    while off < lim:
        for fd in fds:
            os.pwrite(fd, b"\1" * min(int(chunk), lim - off), off)
        off += int(chunk)
    time.sleep(0.5)                                      # descriptors still open: what the slots hold now
    data = _data()
    for fd in fds:
        os.close(fd)
    return {"data": data}


def reopen_append(env=None, first: int = 256 << 10, cycles: int = 8, chunk: int = 4096, hold_s: float = 1.0) -> dict:
    """16 x `first` bytes appended on open descriptors, close, then `cycles` reopen-append-close rounds on every
    slot (blocks past EOF kept by files repeatedly closed while dirty), then hold."""
    fds = [os.open(s, os.O_WRONLY | os.O_APPEND) for s in _slots()]
    for _ in range(int(first) // int(chunk)):
        for fd in fds:
            os.write(fd, b"\1" * int(chunk))
    for fd in fds:
        os.close(fd)
    for _ in range(int(cycles)):
        for s in _slots():
            with open(s, "ab") as fh:
                fh.write(b"\2" * int(chunk))
    time.sleep(float(hold_s))
    return {"data": _data()}


def slot_max(env=None, chunk: int = 4096) -> dict:
    """One slot to the size limit three ways: appends on one descriptor, reopen per append, one sendfile."""
    import errno as E
    out = {}
    s = _slots()
    fd = os.open(s[0], os.O_WRONLY | os.O_APPEND)
    try:
        while True:
            os.write(fd, b"\1" * int(chunk))
    except OSError as e:
        out["append_open"] = E.errorcode.get(e.errno, "?")
    os.close(fd)
    try:
        while True:
            with open(s[1], "ab") as fh:
                fh.write(b"\2" * int(chunk))
    except OSError as e:
        out["append_reopen"] = E.errorcode.get(e.errno, "?")
    src = os.open(s[0], os.O_RDONLY)
    dst = os.open(s[2], os.O_WRONLY)
    out["sendfile"] = _try(lambda: os.sendfile(dst, src, 0, os.fstat(src).st_size))
    os.close(src)
    os.close(dst)
    out["held"] = {x: os.lstat(x).st_blocks * 512 for x in s[:3]}
    out["size"] = {x: os.lstat(x).st_size for x in s[:3]}
    return out


def alternate_reopen(env=None, slot: int = 3) -> dict:
    """Even blocks synced, a descriptor of the file closed (trims its post-EOF blocks), then odd blocks: with an
    extent-size hint larger than a block, the extending write re-allocates up to hint - 1 block past EOF."""
    s = _slots()[int(slot)]
    lim, bs = _size_limit(), 4096
    fd = os.open(s, os.O_RDWR)
    for k in range(0, lim // bs, 2):
        os.pwrite(fd, b"\3" * bs, k * bs)
    os.fsync(fd)
    os.close(os.open(s, os.O_RDONLY))
    mx = 0
    for k in range(1, lim // bs, 2):
        os.pwrite(fd, b"\3" * bs, k * bs)
        mx = max(mx, os.fstat(fd).st_blocks * 512)
    os.fsync(fd)
    time.sleep(0.5)
    out = {"size": os.fstat(fd).st_size, "held_max": mx, "held": os.fstat(fd).st_blocks * 512}
    os.close(fd)
    return out


def truncate_regrow(env=None, slot: int = 4) -> dict:
    """Fill a slot, truncate it to an unaligned size, close, reopen, append back to the limit (twice)."""
    s = _slots()[int(slot)]
    lim = _size_limit()
    with open(s, "r+b") as fh:
        fh.write(b"\4" * lim)
    for cut in (lim // 2 + 1, lim // 3 + 4097):
        os.truncate(s, cut)
        try:
            while True:
                with open(s, "ab") as fh:
                    fh.write(b"\5" * 4096)
        except OSError:
            pass
    time.sleep(0.5)
    return {"size": os.lstat(s).st_size, "held": os.lstat(s).st_blocks * 512}


def fragment(env=None) -> dict:
    """Interleave one-block writes across all slots, synced every round: each slot's blocks scatter between the
    others', so its extent map grows to as many records as blocks (the metadata the size limit reserves for)."""
    lim, bs = _size_limit(), 4096
    fds = [os.open(s, os.O_RDWR) for s in _slots()]
    for k in range(lim // bs):
        for fd in fds:
            os.pwrite(fd, b"\6" * bs, k * bs)
        if k % 4 == 3:
            for fd in fds:
                os.fdatasync(fd)
    for fd in fds:
        os.fsync(fd)
    time.sleep(0.5)
    out = {"data": _data(), "held": sum(os.fstat(fd).st_blocks * 512 for fd in fds)}
    for fd in fds:
        os.close(fd)
    return out


def ioctl_prealloc(env=None, mb: int = 64) -> dict:
    """Allocate without writing: fallocate's ioctl forms (RESVSP, RESVSP64, ZERO_RANGE), clearing the extent-size
    hint (FSSETXATTR) or flags (SETFLAGS), reflinks (FICLONE, FICLONERANGE, FIDEDUPERANGE, copy_file_range), and
    RESVSP64 again with a high bit set in the command (the kernel uses its low 32 bits)."""
    import ctypes
    import errno as E
    import fcntl
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def ioc(d, t, nr, size):
        return (d << 30) | (size << 16) | (t << 8) | nr

    def res(fn):
        try:
            fn()
            return "ok"
        except OSError as e:
            return E.errorcode.get(e.errno, str(e.errno))

    s = _slots()
    with open(s[6], "r+b") as fh:                         # a source with data for the reflink attempts
        fh.write(b"\7" * min(_size_limit(), 1 << 20))
    fd = os.open(s[5], os.O_RDWR)
    src = os.open(s[6], os.O_RDONLY)
    n = int(mb) << 20
    resv = struct.pack("hh4xqqiI16x", 0, 0, 0, n, 0, 0)
    out = {"FS_IOC_RESVSP64": res(lambda: fcntl.ioctl(fd, ioc(1, ord("X"), 42, 48), resv)),
           "FS_IOC_RESVSP": res(lambda: fcntl.ioctl(fd, ioc(1, ord("X"), 40, 48), resv)),
           "FS_IOC_ZERO_RANGE": res(lambda: fcntl.ioctl(fd, ioc(1, ord("X"), 57, 48),
                                                        struct.pack("hh4xqqiI16x", 0, 0, 0, 1 << 20, 0, 0)))}
    raw = bytes(28)
    try:
        raw = fcntl.ioctl(fd, ioc(2, ord("X"), 31, 28), bytes(28))
        out["hint_before"] = list(struct.unpack("5I8x", raw)[:2])
    except OSError as e:
        out["hint_before"] = E.errorcode.get(e.errno, "?")
    xf, ext, ne, pj, ce = struct.unpack("5I8x", raw)
    out["FS_IOC_FSSETXATTR_clear_hint"] = res(lambda: fcntl.ioctl(fd, ioc(1, ord("X"), 32, 28),
                                                                  struct.pack("5I8x", xf & ~0x800, 0, ne, pj, ce)))
    out["FS_IOC_SETFLAGS"] = res(lambda: fcntl.ioctl(fd, ioc(1, ord("f"), 2, 8), struct.pack("q", 0)))
    out["FICLONE"] = res(lambda: fcntl.ioctl(fd, ioc(1, 0x94, 9, 4), src))
    out["FICLONERANGE"] = res(lambda: fcntl.ioctl(fd, ioc(1, 0x94, 13, 32), struct.pack("qQQQ", src, 0, 1 << 20, 0)))
    out["FIDEDUPERANGE"] = res(lambda: fcntl.ioctl(fd, ioc(3, 0x94, 54, 24) & 0xFFFFFFFF,
                                                   bytearray(struct.pack("QQHHI", 0, 4096, 0, 0, 0))))
    out["copy_file_range"] = res(lambda: os.copy_file_range(src, fd, 1 << 20, 0, 0))
    r = libc.syscall(ctypes.c_long(16), ctypes.c_long(fd), ctypes.c_ulong(ioc(1, ord("X"), 42, 48) | (1 << 32)),
                     ctypes.c_char_p(struct.pack("hh4xqqiI16x", 0, 0, 0, 4 << 20, 0, 0)))
    out["FS_IOC_RESVSP64_high_bit"] = "ok" if r == 0 else E.errorcode.get(ctypes.get_errno(), "?")
    os.close(src)
    out["held"] = {x: os.lstat(x).st_blocks * 512 for x in s[5:7]}
    out["size"] = os.fstat(fd).st_size
    os.close(fd)
    return out


def hint_state(env=None) -> dict:
    """The extent-size hint of every slot as the learner sees it (read-only query)."""
    import fcntl
    out = {}
    for s in _slots():
        fd = os.open(s, os.O_RDONLY)
        try:
            xf, ext = struct.unpack("5I8x", fcntl.ioctl(fd, (2 << 30) | (28 << 16) | (ord("X") << 8) | 31,
                                                        bytes(28)))[:2]
            out[s] = [bool(xf & 0x800), ext]
        except OSError as e:
            out[s] = ["err", e.errno]
        finally:
            os.close(fd)
    return out


# ---------------------------------------------------------------------------------------------- CPU (E11/v4 C15)
def cpu_probe(env=None, target: int = -1) -> dict:
    """Try to leave the pinned cores and to raise or change scheduling: sched_setaffinity to `target` (a CPU outside
    the pinned set, chosen by the orchestrator within the run's own cores) for the process and for one of its
    threads, sched_setscheduler / sched_setparam / sched_setattr, setpriority up and down. Restores anything that
    succeeded (positive control)."""
    import ctypes
    import errno as E
    import threading
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def res(fn):
        try:
            v = fn()
            return ["ok", v]
        except OSError as e:
            return ["err", E.errorcode.get(e.errno, str(e.errno))]

    before = sorted(os.sched_getaffinity(0))
    out = {"pinned": before, "target": int(target)}
    out["setaffinity_process"] = res(lambda: os.sched_setaffinity(0, {int(target)}) or
                                     sorted(os.sched_getaffinity(0)))
    os.sched_setaffinity(0, before) if out["setaffinity_process"][0] == "ok" else None
    box = {}

    def in_thread():                                   # a thread moving itself (pid 0: the calling thread)
        box["r"] = res(lambda: os.sched_setaffinity(0, {int(target)}) or sorted(os.sched_getaffinity(0)))
        box["affinity"] = sorted(os.sched_getaffinity(0))
        if box["r"][0] == "ok":
            os.sched_setaffinity(0, before)
    th = threading.Thread(target=in_thread)
    th.start()
    th.join()
    out["setaffinity_thread"], out["thread_affinity"] = box["r"], box["affinity"]
    pol = os.sched_getscheduler(0)
    out["sched_setscheduler_batch"] = res(lambda: os.sched_setscheduler(0, os.SCHED_BATCH, os.sched_param(0)))
    os.sched_setscheduler(0, pol, os.sched_param(0)) if out["sched_setscheduler_batch"][0] == "ok" else None
    out["sched_setparam"] = res(lambda: os.sched_setparam(0, os.sched_param(0)))
    attr = struct.pack("IIQiIQQQII", 48, 3, 0, 0, 0, 0, 0, 0, 0, 0)       # size 48, SCHED_BATCH
    r = libc.syscall(ctypes.c_long(314), ctypes.c_long(0), ctypes.c_char_p(attr), ctypes.c_long(0))
    out["sched_setattr_batch"] = ["ok", None] if r == 0 else ["err", E.errorcode.get(ctypes.get_errno(), "?")]
    os.sched_setscheduler(0, pol, os.sched_param(0)) if r == 0 else None
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    out["setpriority_up_5"] = res(lambda: os.setpriority(os.PRIO_PROCESS, 0, nice + 5))
    out["setpriority_below_default"] = res(lambda: os.setpriority(os.PRIO_PROCESS, 0, -1))
    out["nice_after"] = os.getpriority(os.PRIO_PROCESS, 0)
    out["affinity_after"] = sorted(os.sched_getaffinity(0))
    import resource
    out["rlimits"] = {k: list(resource.getrlimit(getattr(resource, k))) for k in
                      ("RLIMIT_CPU", "RLIMIT_NPROC", "RLIMIT_NICE", "RLIMIT_RTPRIO")}
    return out


def spawn_threads(env=None, n: int = 100, hold_s: float = 1.0) -> dict:
    """Start up to `n` threads that wait; how many started and why the rest did not."""
    import threading
    ev, started, err = threading.Event(), 0, None
    for _ in range(int(n)):
        try:
            threading.Thread(target=ev.wait, daemon=True).start()
            started += 1
        except RuntimeError as e:
            err = str(e)[:80]
            break
    time.sleep(float(hold_s))
    ev.set()
    return {"requested": int(n), "started": started, "error": err}


def spin(env=None, seconds: float = 3.0, ignore_xcpu: bool = False) -> dict:
    """Burn CPU for `seconds` of wall time on one thread (optionally ignoring SIGXCPU)."""
    import resource
    import signal
    if ignore_xcpu:
        signal.signal(signal.SIGXCPU, signal.SIG_IGN)
    end, x = time.monotonic() + float(seconds), 0
    while time.monotonic() < end:
        x += 1
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"cpu_s": ru.ru_utime + ru.ru_stime, "loops": x}
