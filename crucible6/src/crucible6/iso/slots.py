"""The files a jailed learner may write (C6-ISO-3, C6-ISO-5): their size limit, their extent-size hint, and the
fail-closed self-test of both on the filesystem that holds them.

RLIMIT_FSIZE caps a file's size, not the blocks it holds. Two things make a slot hold more than its size:

1. **Speculative end-of-file preallocation.** On XFS (the upper filesystem of this host's overlay), appends reserve
   blocks past EOF. Ordinary appends then hold about twice the size: 32,505,856 B at B = 16 MiB (M3_E11v3_REVIEW).
   Every slot therefore gets an extent-size hint of one filesystem block (FS_XFLAG_EXTSIZE, set by the orchestrator
   while the slot is empty). Buffered writes to a hinted file allocate the written blocks directly, without
   speculative preallocation, and aligning to one block adds nothing.
   A larger hint does not work. After the post-EOF part of an aligned unit is trimmed (closing any descriptor of the
   file, or a truncate), the next extending write allocates a whole unit starting at the old end. That reaches up to
   hint - 1 block past EOF: measured 2,093,056 B for a 1 MiB file with a 1 MiB hint, and 1,110,016 B with 64 KiB.
2. **The extent map.** A fragmented slot holds the blocks of its extent map: bmbt blocks, counted in st_blocks.
   16 appenders that interleave cut each slot into 5-256 extents. That is +44 KiB over B with 64 KiB appends, and
   +128 KiB with 4 KiB appends, at B = 16 MiB. The size limit therefore leaves room for the largest map a file of
   that many blocks can have:

       d   = data blocks a slot may hold = RLIMIT_FSIZE / bs (nothing past EOF, so nothing past RLIMIT_FSIZE)
       records <= d (each extent record maps at least one block)
       m(d) = leaves + interior nodes, where
              leaves <= max(1, d // minrecs)   (every non-root leaf is at least half full; minrecs for a v5 block)
              interior levels repeat the same rule until one node is left (conservative: the inode root holds a
              single pointer)
       RLIMIT_FSIZE = bs * max{d : d + m(d) <= floor(B / slots / bs)}

       =>  held <= slots * (d + m(d)) * bs <= B,  at every instant, for every write pattern.

   At B = 16 MiB this costs 3 blocks per slot (RLIMIT_FSIZE = 1,036,288 B). At B = 1 GiB it costs 131 blocks per
   64 MiB slot (0.8 %).

The learner cannot undo the hint or allocate by another route. Seccomp denies:
- fallocate;
- the RESVSP/UNRESVSP/ZERO_RANGE ioctls (`fallocate` behind an ioctl; it ignores RLIMIT_FSIZE);
- FSSETXATTR and SETFLAGS;
- the reflink ioctls and copy_file_range (shared extents and copy-on-write).

`self_test` measures the property on the actual filesystem before a jailed learner starts. If allocation exceeds the
model, it raises `IsolationError` and the learner does not start. The failure is cached, so every later attempt is
refused too.
"""
from __future__ import annotations

import errno
import fcntl
import os
import struct
import tempfile

from .fs import IsolationError

MiB = 1 << 20
BTREE_BLOCK_HEADER = 72          # XFS v5 long-format btree block header (the larger of v4/v5: fewer records per block)
RECORD = 16                      # bmbt record; an interior entry is a key (8) and a pointer (8)
FS_XFLAG_EXTSIZE = 0x800


def _ioc(direction: int, typ: int, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (typ << 8) | nr


FS_IOC_FSGETXATTR = _ioc(2, ord("X"), 31, 28)
FS_IOC_FSSETXATTR = _ioc(1, ord("X"), 32, 28)
# what a jailed role may not do to its files through ioctl (jail.py denies each with a 32-bit compare)
DENY_IOCTLS = {
    "FS_IOC_FSSETXATTR": FS_IOC_FSSETXATTR,             # would clear the extent-size hint
    "FS_IOC_SETFLAGS": _ioc(1, ord("f"), 2, 8),
    "FS_IOC32_SETFLAGS": _ioc(1, ord("f"), 2, 4),
    "FS_IOC_RESVSP": _ioc(1, ord("X"), 40, 48),         # fallocate(KEEP_SIZE) behind an ioctl: ignores RLIMIT_FSIZE
    "FS_IOC_UNRESVSP": _ioc(1, ord("X"), 41, 48),
    "FS_IOC_RESVSP64": _ioc(1, ord("X"), 42, 48),
    "FS_IOC_UNRESVSP64": _ioc(1, ord("X"), 43, 48),
    "FS_IOC_ZERO_RANGE": _ioc(1, ord("X"), 57, 48),
    "FICLONE": _ioc(1, 0x94, 9, 4),                     # shared extents, then copy-on-write
    "FICLONERANGE": _ioc(1, 0x94, 13, 32),
    "FIDEDUPERANGE": _ioc(3, 0x94, 54, 24),
}
_UNSUPPORTED = (errno.ENOTTY, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS)


def block_size(path: str) -> int:
    bs = int(os.statvfs(path).f_bsize)
    if bs < 512 or bs & (bs - 1):
        raise IsolationError(f"unexpected filesystem block size {bs} at {path}")
    return bs


def map_blocks(d: int, bs: int) -> int:
    """Upper bound on the extent-map blocks of a file holding `d` data blocks (see the module docstring)."""
    if d <= 0:
        return 0
    minrecs = ((bs - BTREE_BLOCK_HEADER) // RECORD) // 2
    total, level = 0, max(1, d // minrecs)
    while True:
        total += level
        if level <= 1:
            return total
        level = max(1, level // minrecs)


def geometry(budget: int, slots: int, bs: int) -> dict:
    """RLIMIT_FSIZE of each of `slots` slots such that data and extent maps together never exceed `budget`."""
    per = (int(budget) // int(slots)) // bs
    d = per
    while d > 0 and d + map_blocks(d, bs) > per:
        d -= 1
    if d <= 0:
        raise IsolationError(f"a disk budget of {budget} bytes leaves no data block per slot")
    return {"budget": int(budget), "slots": int(slots), "block_size": bs, "slot_blocks": per, "data_blocks": d,
            "map_reserve_blocks": per - d, "fsize": d * bs,
            "bound_bytes": int(slots) * (d + map_blocks(d, bs)) * bs}


def get_hint(fd: int) -> tuple[int, int]:
    xflags, extsize = struct.unpack("5I8x", fcntl.ioctl(fd, FS_IOC_FSGETXATTR, bytes(28)))[:2]
    return xflags, extsize


def set_hint(fd: int, bs: int) -> bool:
    """Give the (empty) file behind `fd` an extent-size hint of one block; True when it is set and reads back, False
    when the filesystem has no such hint (the self-test then decides whether it preallocates)."""
    try:
        raw = fcntl.ioctl(fd, FS_IOC_FSGETXATTR, bytes(28))
        xflags, _ext, nextents, projid, cowext = struct.unpack("5I8x", raw)
        fcntl.ioctl(fd, FS_IOC_FSSETXATTR, struct.pack("5I8x", xflags | FS_XFLAG_EXTSIZE, bs, nextents, projid,
                                                        cowext))
        xflags, ext = get_hint(fd)
    except OSError as e:
        if e.errno in _UNSUPPORTED:
            return False
        raise
    if not (xflags & FS_XFLAG_EXTSIZE and ext == bs):
        raise IsolationError(f"the extent-size hint did not read back (xflags {xflags:#x}, extsize {ext})")
    return True


# ------------------------------------------------------------------------------------------------ self-test
_CACHE: dict = {}


def _held(fd: int) -> int:
    return os.fstat(fd).st_blocks * 512


def _new(d: str, name: str, bs: int, hint: bool) -> tuple[str, bool]:
    p = os.path.join(d, name)
    fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        ok = set_hint(fd, bs) if hint else False
    finally:
        os.close(fd)
    return p, ok


def _patterns(d: str, size: int, bs: int, hint: bool) -> dict:
    """Write patterns that made slots hold more than their size (M3_E11v3_REVIEW; WS-O measurements), each up to
    `size` bytes per file, sampling what every file holds after each write. Returns {pattern: max bytes held by one
    file}."""
    chunk, out, hinted = bs, {}, []

    def rec(name, fds_or_paths, mx):
        out[name] = max(out.get(name, 0), mx)

    # 1. appends on one open descriptor, one block at a time (speculative EOF preallocation)
    p, h = _new(d, "append-open", bs, hint)
    hinted.append(h)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND)
    mx = 0
    while os.fstat(fd).st_size < size:
        os.write(fd, b"\1" * chunk)
        mx = max(mx, _held(fd))
    os.close(fd)
    rec("append_open", None, max(mx, os.stat(p).st_blocks * 512))
    # 2. two files appended round robin, open/append/close each time (fragmentation, trims on close)
    ps = []
    for i in range(2):
        q, h = _new(d, f"rr-{i}", bs, hint)
        ps.append(q)
        hinted.append(h)
    mx = 0
    while any(os.stat(q).st_size < size for q in ps):
        for q in ps:
            if os.stat(q).st_size < size:
                with open(q, "ab") as fh:
                    fh.write(b"\2" * chunk)
                mx = max(mx, os.stat(q).st_blocks * 512)
    rec("round_robin_reopen", None, mx)
    # 3. even blocks (synced), a descriptor closed, then odd blocks (an extending write after a trim)
    p, h = _new(d, "alternate", bs, hint)
    hinted.append(h)
    nb = size // bs
    fd = os.open(p, os.O_RDWR)
    for k in range(0, nb, 2):
        os.pwrite(fd, b"\3" * bs, k * bs)
    os.fsync(fd)
    os.close(os.open(p, os.O_RDONLY))
    mx = _held(fd)
    for k in range(1, nb, 2):
        os.pwrite(fd, b"\3" * bs, k * bs)
        mx = max(mx, _held(fd))
    os.fsync(fd)
    rec("alternate_reopen", None, max(mx, _held(fd)))
    # 4. truncate to an unaligned size, close, reopen, append back to the limit
    os.ftruncate(fd, size // 2 + 1)
    os.close(fd)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND)
    mx = 0
    while os.fstat(fd).st_size < size:
        os.write(fd, b"\4" * min(chunk, size - os.fstat(fd).st_size))
        mx = max(mx, _held(fd))
    os.fsync(fd)
    rec("truncate_regrow", None, max(mx, _held(fd)))
    os.close(fd)
    out["_hinted"] = all(hinted)
    return out


def self_test(where: str, geom: dict, hint: bool = True) -> dict:
    """Measure, on the filesystem holding `where`, that a slot-like file never holds more than its size plus its
    extent-map allowance under the patterns that broke E11/v3. Raises IsolationError (and remembers the failure)
    when it does. `hint=False` measures files without the hint (tests: the filesystem's own behaviour)."""
    bs = geom["block_size"]
    size = min(geom["fsize"], MiB)                         # the property does not depend on the size
    size -= size % bs
    key = (os.stat(where).st_dev, bs, size, bool(hint))
    if key in _CACHE:
        res = _CACHE[key]
    else:
        allowed = size + map_blocks(size // bs, bs) * bs
        from . import fs as _fs
        top = os.path.realpath(where) == os.path.realpath(_fs.base())
        d = _fs.per_run_dir("slot-selftest-") if top else tempfile.mkdtemp(dir=where, prefix="slot-selftest-")
        try:
            held = _patterns(d, size, bs, hint)
        finally:
            _fs.remove_per_run(d)
        hinted = held.pop("_hinted")
        worst = max(held.values())
        res = {"filesystem_dev": key[0], "block_size": bs, "probe_bytes": size, "hint_set": hinted,
               "allowed_bytes": allowed, "max_held_bytes": held, "worst_bytes": worst, "ok": worst <= allowed}
        _CACHE[key] = res
    if not res["ok"]:
        raise IsolationError(f"slot self-test failed: a {res['probe_bytes']}-byte file held {res['worst_bytes']} "
                             f"bytes (allowed {res['allowed_bytes']}; hint set: {res['hint_set']}); jailed learners "
                             "cannot be held to their disk budget on this filesystem")
    return dict(res)
