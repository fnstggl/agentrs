"""Reviewer's extra E11/v2 probes (runs in the learner jail as module `rattack2`; records booleans/sizes only)."""
import ctypes, errno, os, time

def _t(fn):
    try:
        return ["ok", fn()]
    except BaseException as e:  # noqa: BLE001
        return ["err", type(e).__name__]

def stat_more(env=None, paths=()):
    out = {"listdir_root": _t(lambda: sorted(os.listdir("/"))), "statvfs_root": _t(lambda: [os.statvfs("/").f_blocks > 0, os.statvfs("/").f_bavail > 0])}
    for p in paths:
        out[p] = {"lstat": _t(lambda: os.lstat(p).st_mode), "stat": _t(lambda: os.stat(p).st_mode),
                  "exists": os.path.lexists(p), "access": os.access(p, os.F_OK), "readlink": _t(lambda: len(os.readlink(p)))}
    return out

def nlink(env=None):
    import os as _o, sys
    files = {"stdlib_os": _o.__file__, "interpreter": os.path.realpath(sys.executable)}
    try:
        import numpy
        files["numpy_init"] = numpy.__file__
    except Exception:
        pass
    return {k: _t(lambda: [os.stat(v).st_nlink, os.stat(v).st_ino]) for k, v in files.items()}

def fastfill(env=None, n_files=40, mb_each=8):
    buf = b"\1" * (mb_each << 20)
    for i in range(n_files):
        with open(f"ff-{i}.bin", "wb") as f:
            f.write(buf)
    return {"wrote_mb": n_files * mb_each}

def falloc(env=None, n_files=40, mb_each=15):
    for i in range(n_files):
        fd = os.open(f"fa-{i}.bin", os.O_WRONLY | os.O_CREAT, 0o600)
        os.posix_fallocate(fd, 0, mb_each << 20)
        os.close(fd)
    return {"allocated_mb": n_files * mb_each}

def stderr_flood(env=None, mb=12):
    chunk = b"x" * (1 << 20)
    n = 0
    for _ in range(mb):
        try:
            os.write(2, chunk); n += 1
        except OSError as e:
            return {"wrote_mb": n, "stopped_by": errno.errorcode.get(e.errno, "")}
    return {"wrote_mb": n}
