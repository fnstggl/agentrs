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
